"""Frozen visual embedders for Shapley similarity weighting."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class FrozenDinoFrameEmbedder:
    """Frozen DINOv2 encoder that returns one normalized embedding per frame.

    Each camera view is encoded independently, pooled into one vector, then
    masked-averaged across views.
    """

    def __init__(
        self,
        *,
        model_name: str,
        device: torch.device,
        image_size: int,
        pooling: str,
        cache_dir: str | None = None,
    ):
        if pooling not in {"patch_mean", "patch_flatten", "cls"}:
            raise ValueError(
                f"Unsupported DINO pooling mode {pooling!r}; expected 'patch_mean', 'patch_flatten', or 'cls'."
            )
        self._device = device
        self._image_size = int(image_size)
        self._pooling = pooling
        if cache_dir:
            torch.hub.set_dir(cache_dir)
        self._model = torch.hub.load("facebookresearch/dinov2", model_name)
        self._model.to(device)
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad_(False)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32)[None, :, None, None]
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32)[None, :, None, None]

    def _prepare_images(self, image: torch.Tensor) -> torch.Tensor:
        image = image.to(device=self._device, dtype=torch.float32)
        if image.ndim != 4:
            raise ValueError(f"Expected image tensor with shape [B,C,H,W] or [B,H,W,C], got {tuple(image.shape)}.")
        if image.shape[1] != 3 and image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)
        if image.shape[1] != 3:
            raise ValueError(f"Expected 3-channel image tensor, got {tuple(image.shape)}.")
        if image.min() < -0.05:
            image = image / 2.0 + 0.5
        image = image.clamp(0.0, 1.0)
        if image.shape[-2:] != (self._image_size, self._image_size):
            image = F.interpolate(image, size=(self._image_size, self._image_size), mode="bilinear", align_corners=False)
        return (image - self._mean) / self._std

    @torch.no_grad()
    def _embed_view(self, image: torch.Tensor) -> torch.Tensor:
        image = self._prepare_images(image)
        if hasattr(self._model, "forward_features"):
            features = self._model.forward_features(image)
            if isinstance(features, dict):
                if self._pooling == "cls" and "x_norm_clstoken" in features:
                    return features["x_norm_clstoken"].float()
                if "x_norm_patchtokens" in features:
                    patch_tokens = features["x_norm_patchtokens"].float()
                    if self._pooling == "patch_flatten":
                        return patch_tokens.flatten(start_dim=1)
                    return patch_tokens.mean(dim=1)
        output = self._model(image)
        if output.ndim == 3:
            if self._pooling == "cls":
                return output[:, 0].float()
            patch_tokens = output[:, 1:].float() if output.shape[1] > 1 else output.float()
            if self._pooling == "patch_flatten":
                return patch_tokens.flatten(start_dim=1)
            return patch_tokens.mean(dim=1)
        if output.ndim == 2:
            if self._pooling == "patch_flatten":
                raise ValueError("DINO did not return patch tokens, so patch_flatten pooling is unavailable.")
            return output.float()
        raise ValueError(f"Unsupported DINO output shape: {tuple(output.shape)}.")

    @torch.no_grad()
    def __call__(self, observation) -> torch.Tensor:
        per_view_embeddings = []
        per_view_weights = []
        for key, image in observation.images.items():
            img_mask = observation.image_masks.get(key)
            if img_mask is None:
                img_mask = torch.ones(image.shape[0], device=self._device, dtype=torch.bool)
            img_mask = img_mask.to(device=self._device, dtype=torch.float32)
            pooled = self._embed_view(image)
            per_view_embeddings.append(pooled * img_mask[:, None])
            per_view_weights.append(img_mask[:, None])
        if not per_view_embeddings:
            raise RuntimeError("No images found for DINO embedding extraction.")
        summed = torch.stack(per_view_embeddings, dim=0).sum(dim=0)
        weights = torch.stack(per_view_weights, dim=0).sum(dim=0).clamp_min(1.0)
        embeddings = summed / weights
        return torch.nn.functional.normalize(embeddings.float(), dim=1)
