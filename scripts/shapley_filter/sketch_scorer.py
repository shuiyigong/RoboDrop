"""Gradient sketching utilities for in-run Shapley scoring."""

from __future__ import annotations

import re
from typing import NamedTuple

import torch


class SketchValCache(NamedTuple):
    """Cached validation-frame sketches and optional visual embeddings for one refresh."""

    sketches: torch.Tensor
    embeddings: torch.Tensor | None
    data_indices: torch.Tensor
    episode_indices: torch.Tensor
    task_indices: torch.Tensor | None = None


class LinearGhostSketchScorer:
    """CountSketch scorer built from Linear-layer gradients.

    Validation refreshes use hook-based ghost gradients to cache one sketch per
    validation sample. During training, scores also use hook-based per-sample
    ghost gradients, so each frame is scored against its own gradient sketch.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        module_regex: str,
        *,
        sketch_dim: int,
        seed: int,
        device: torch.device,
    ):
        if sketch_dim <= 0:
            raise ValueError(f"sketch_dim must be positive, got {sketch_dim}.")
        self._pattern = re.compile(module_regex)
        self._sketch_dim = int(sketch_dim)
        self._seed = int(seed)
        self._device = device
        self._modules: list[tuple[str, torch.nn.Linear]] = []
        self._forward_inputs: dict[str, torch.Tensor] = {}
        self._backward_grads: dict[str, torch.Tensor] = {}
        self._hash_cache: dict[tuple[str, str, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles = []

        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if not self._pattern.search(name):
                continue
            self._modules.append((name, module))
            self._handles.append(module.register_forward_hook(self._make_forward_hook(name)))
            self._handles.append(module.register_full_backward_hook(self._make_backward_hook(name)))

        if not self._modules:
            raise ValueError(
                f"No nn.Linear modules matched regex {module_regex!r}. Pass --shapley_module_regex with a broader pattern."
            )

    @property
    def module_names(self) -> list[str]:
        return [name for name, _ in self._modules]

    @property
    def sketch_dim(self) -> int:
        return self._sketch_dim

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear_runtime_cache(self):
        self._forward_inputs.clear()
        self._backward_grads.clear()

    def _make_forward_hook(self, name: str):
        def hook(_module, inputs, _output):
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"Expected tensor input for module {name}, got {type(x)!r}")
            self._forward_inputs[name] = x.detach()

        return hook

    def _make_backward_hook(self, name: str):
        def hook(_module, _grad_input, grad_output):
            go = grad_output[0]
            if not isinstance(go, torch.Tensor):
                raise TypeError(f"Expected tensor grad_output for module {name}, got {type(go)!r}")
            self._backward_grads[name] = go.detach()

        return hook

    def _stable_int(self, text: str) -> int:
        value = self._seed & 0x7FFFFFFF
        for byte in text.encode("utf-8"):
            value = (value * 131 + byte) & 0x7FFFFFFF
        return value

    def _hash_sign(self, name: str, kind: str, dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (name, kind, int(dim), device)
        cached = self._hash_cache.get(key)
        if cached is not None:
            return cached
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self._stable_int(f"{name}:{kind}:{dim}"))
        hashes = torch.randint(self._sketch_dim, (dim,), generator=generator, dtype=torch.long)
        signs = torch.randint(2, (dim,), generator=generator, dtype=torch.int8).to(torch.float32).mul_(2.0).sub_(1.0)
        hashes = hashes.to(device=device, non_blocking=True)
        signs = signs.to(device=device, non_blocking=True)
        self._hash_cache[key] = (hashes, signs)
        return hashes, signs

    def _flatten_linear_ghost_terms(self, name: str, batch_size: int, device: torch.device):
        if name not in self._forward_inputs or name not in self._backward_grads:
            return None

        x = self._forward_inputs[name].to(device=device, dtype=torch.float32)
        go = self._backward_grads[name].to(device=device, dtype=torch.float32)
        if x.shape[0] != batch_size or go.shape[0] != batch_size:
            return None
        x_flat = x[:, None, :] if x.ndim == 2 else x.reshape(batch_size, -1, x.shape[-1])
        go_flat = go[:, None, :] if go.ndim == 2 else go.reshape(batch_size, -1, go.shape[-1])
        token_count = min(x_flat.shape[1], go_flat.shape[1])
        if token_count <= 0:
            return None
        return x_flat[:, :token_count], go_flat[:, :token_count]

    def compute_current_batch_sketches(self, batch_size: int, device: torch.device, *, loss_reduction: str = "mean") -> torch.Tensor:
        sketches = torch.zeros(batch_size, self._sketch_dim, device=device, dtype=torch.float32)
        if loss_reduction == "mean":
            batch_scale = float(batch_size)
        elif loss_reduction == "sum":
            batch_scale = 1.0
        else:
            raise ValueError(f"Unsupported loss_reduction={loss_reduction!r}; expected 'mean' or 'sum'.")

        for name, module in self._modules:
            terms = self._flatten_linear_ghost_terms(name, batch_size, device)
            if terms is None:
                continue
            x_flat, go_flat = terms
            x_dim = x_flat.shape[-1]
            o_dim = go_flat.shape[-1]
            x_hash, x_sign = self._hash_sign(name, "input", x_dim, device)
            o_hash, o_sign = self._hash_sign(name, "output", o_dim, device)

            pair_hash = ((o_hash[:, None] + x_hash[None, :]) % self._sketch_dim).reshape(-1)
            pair_sign = (o_sign[:, None] * x_sign[None, :]).reshape(-1)
            layer_grad = (batch_scale * torch.einsum("bto,bti->boi", go_flat, x_flat)).reshape(batch_size, -1)
            sketches.scatter_add_(1, pair_hash[None, :].expand(batch_size, -1), layer_grad * pair_sign[None, :])

            if module.bias is not None:
                bias_hash, bias_sign = self._hash_sign(name, "bias", o_dim, device)
                bias_grad = batch_scale * go_flat.sum(dim=1)
                sketches.scatter_add_(1, bias_hash[None, :].expand(batch_size, -1), bias_grad * bias_sign[None, :])

        return sketches

    def compute_current_update_sketch(self, device: torch.device) -> torch.Tensor:
        sketch = torch.zeros(self._sketch_dim, device=device, dtype=torch.float32)

        for name, module in self._modules:
            if module.weight.grad is not None:
                grad = module.weight.grad.detach().to(device=device, dtype=torch.float32)
                if grad.ndim != 2:
                    grad = grad.reshape(grad.shape[0], -1)
                o_dim, x_dim = grad.shape
                x_hash, x_sign = self._hash_sign(name, "input", x_dim, device)
                o_hash, o_sign = self._hash_sign(name, "output", o_dim, device)
                pair_hash = ((o_hash[:, None] + x_hash[None, :]) % self._sketch_dim).reshape(-1)
                pair_sign = (o_sign[:, None] * x_sign[None, :]).reshape(-1)
                sketch.scatter_add_(0, pair_hash, grad.reshape(-1) * pair_sign)

            if module.bias is not None and module.bias.grad is not None:
                grad = module.bias.grad.detach().to(device=device, dtype=torch.float32).reshape(-1)
                bias_hash, bias_sign = self._hash_sign(name, "bias", grad.numel(), device)
                sketch.scatter_add_(0, bias_hash, grad * bias_sign)

        return sketch

    def score_current_batch(
        self,
        batch_size: int,
        device: torch.device,
        *,
        val_cache: SketchValCache,
        train_embeddings: torch.Tensor,
        temperature: float,
        top_k: int = 0,
        train_task_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        train_sketches = self.compute_current_batch_sketches(batch_size, device, loss_reduction="mean")
        val_sketches = val_cache.sketches.to(device=device, dtype=torch.float32)
        val_embeddings = val_cache.embeddings.to(device=device, dtype=torch.float32)
        train_embeddings = torch.nn.functional.normalize(train_embeddings.to(device=device, dtype=torch.float32), dim=1)
        val_embeddings = torch.nn.functional.normalize(val_embeddings, dim=1)

        grad_dots = train_sketches @ val_sketches.T
        train_norms = train_sketches.norm(dim=1, keepdim=True)
        val_norms = val_sketches.norm(dim=1, keepdim=True).T
        grad_cosines = grad_dots / (train_norms * val_norms).clamp_min(1e-12)

        similarities = train_embeddings @ val_embeddings.T
        task_match_mask = None
        if train_task_indices is not None or val_cache.task_indices is not None:
            if train_task_indices is None or val_cache.task_indices is None:
                raise ValueError("Train and validation task indices must be provided together for task-aware matching.")
            train_task_indices = train_task_indices.to(device=device, dtype=torch.long).reshape(-1)
            val_task_indices = val_cache.task_indices.to(device=device, dtype=torch.long).reshape(-1)
            if train_task_indices.numel() != batch_size:
                raise ValueError(f"Expected {batch_size} train task indices, got {train_task_indices.numel()}.")
            if val_task_indices.numel() != similarities.shape[1]:
                raise ValueError(
                    f"Expected {similarities.shape[1]} validation task indices, got {val_task_indices.numel()}."
                )
            task_match_mask = train_task_indices[:, None].eq(val_task_indices[None, :])
            similarities = similarities.masked_fill(~task_match_mask, -torch.inf)
        if top_k and 0 < top_k < similarities.shape[1]:
            top_values, top_indices = torch.topk(similarities, k=top_k, dim=1)
            masked = torch.full_like(similarities, -torch.inf)
            similarities = masked.scatter(1, top_indices, top_values)
        if task_match_mask is None:
            weights = torch.softmax(similarities / max(float(temperature), 1e-6), dim=1)
        else:
            # A refresh may omit a task. Keep its score at zero rather than
            # matching that training frame to a different task.
            weights = torch.zeros_like(similarities)
            has_task_match = task_match_mask.any(dim=1)
            weights[has_task_match] = torch.softmax(
                similarities[has_task_match] / max(float(temperature), 1e-6), dim=1
            )
        return (weights * grad_cosines).sum(dim=1)
