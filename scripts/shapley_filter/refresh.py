"""Validation refresh helpers for sketch-based in-run Shapley."""

from __future__ import annotations

import logging

import numpy as np
import torch
import tqdm

from .sketch_scorer import LinearGhostSketchScorer, SketchValCache
from .vision import FrozenDinoFrameEmbedder


def _choose_task_stratified_episode_ids(
    available_episode_ids: np.ndarray,
    episode_task_indices: dict[int, int],
    rng: np.random.Generator,
    *,
    num_episodes: int,
) -> list[int]:
    if num_episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}.")

    task_to_episode_ids: dict[int, list[int]] = {}
    for episode_id in available_episode_ids.tolist():
        task_id = episode_task_indices.get(int(episode_id))
        if task_id is None:
            raise ValueError(f"Missing task index for validation episode {episode_id}.")
        task_to_episode_ids.setdefault(int(task_id), []).append(int(episode_id))

    choose_count = min(int(num_episodes), len(available_episode_ids))
    if choose_count < len(task_to_episode_ids):
        raise ValueError(
            f"num_val_episodes_to_average={num_episodes} is smaller than the {len(task_to_episode_ids)} "
            "validation tasks, so task-aware matching would leave some training tasks without candidates."
        )

    selected_ids = [int(rng.choice(episode_ids)) for _task_id, episode_ids in sorted(task_to_episode_ids.items())]
    remaining_ids = np.asarray(
        [episode_id for episode_id in available_episode_ids.tolist() if int(episode_id) not in set(selected_ids)],
        dtype=np.int64,
    )
    remaining_count = choose_count - len(selected_ids)
    if remaining_count:
        selected_ids.extend(int(x) for x in rng.choice(remaining_ids, size=remaining_count, replace=False).tolist())
    rng.shuffle(selected_ids)
    return selected_ids


def refresh_val_episode_sketches(
    model,
    indexed_dataset,
    scorer: LinearGhostSketchScorer,
    frame_embedder: FrozenDinoFrameEmbedder | None,
    device,
    *,
    val_episode_to_indices: dict[int, np.ndarray],
    val_episode_ids: np.ndarray,
    val_episode_task_indices: dict[int, int] | None = None,
    val_batch_size: int,
    num_workers: int,
    seed: int,
    rng: np.random.Generator,
    num_val_episodes_to_average: int,
    storage_dtype: torch.dtype,
    choose_random_val_episode_ids,
    fixed_index_subset_cls,
    build_val_loader,
    batch_to_model_inputs,
    compute_per_sample_losses,
    sample_task_indices: np.ndarray | None = None,
    fixed_score_noise: torch.Tensor | None = None,
    fixed_score_time: float | None = None,
    val_frame_stride: int = 1,
    show_progress: bool = False,
) -> tuple[list[int], int, SketchValCache]:
    if val_frame_stride <= 0:
        raise ValueError(f"val_frame_stride must be positive, got {val_frame_stride}.")
    available_val_episode_ids = np.asarray(sorted(int(k) for k in val_episode_to_indices.keys()), dtype=np.int64)
    if available_val_episode_ids.size == 0:
        raise ValueError("Validation episode mapping is empty, cannot compute Shapley sketches.")

    provided_val_episode_ids = np.asarray(val_episode_ids, dtype=np.int64)
    if not np.array_equal(provided_val_episode_ids, available_val_episode_ids):
        logging.warning(
            "Validation episode id list does not exactly match validation episode mapping keys. "
            "Sampling from mapping keys to avoid invalid episode ids. "
            "provided_count=%d available_count=%d provided_range=[%d, %d] available_range=[%d, %d]",
            len(provided_val_episode_ids),
            len(available_val_episode_ids),
            int(provided_val_episode_ids[0]) if provided_val_episode_ids.size else -1,
            int(provided_val_episode_ids[-1]) if provided_val_episode_ids.size else -1,
            int(available_val_episode_ids[0]),
            int(available_val_episode_ids[-1]),
        )
    if val_episode_task_indices is None:
        selected_episode_ids = choose_random_val_episode_ids(
            available_val_episode_ids,
            rng,
            device,
            num_episodes=num_val_episodes_to_average,
        )
    else:
        selected_episode_ids = _choose_task_stratified_episode_ids(
            available_val_episode_ids,
            val_episode_task_indices,
            rng,
            num_episodes=num_val_episodes_to_average,
        )

    was_training = model.training
    model.eval()
    scorer.clear_runtime_cache()
    model.zero_grad(set_to_none=True)

    # Keep the first frame of each selected episode, then take every Nth frame.
    selected_episode_indices = {
        int(episode_id): np.asarray(val_episode_to_indices[int(episode_id)])[::val_frame_stride]
        for episode_id in selected_episode_ids
    }
    selected_frame_count = sum(len(indices) for indices in selected_episode_indices.values())
    progress_bar = tqdm.tqdm(
        total=selected_frame_count,
        desc="Validation gradient sketches",
        unit="frame",
        mininterval=10.0,
        disable=not show_progress,
    )

    sketch_chunks = []
    embedding_chunks = []
    data_index_chunks = []
    episode_index_chunks = []
    task_index_chunks = []
    total_sample_count = 0

    for selected_episode_id in selected_episode_ids:
        if int(selected_episode_id) not in val_episode_to_indices:
            available_preview = available_val_episode_ids[: min(10, len(available_val_episode_ids))].tolist()
            raise KeyError(
                f"Selected validation episode id {selected_episode_id} is not present in val_episode_to_indices. "
                f"available_count={len(available_val_episode_ids)} available_preview={available_preview}"
            )
        episode_indices = selected_episode_indices[int(selected_episode_id)]
        episode_dataset = fixed_index_subset_cls(indexed_dataset, episode_indices)
        episode_loader = build_val_loader(
            episode_dataset,
            batch_size=val_batch_size,
            num_workers=min(num_workers, 2),
            seed=seed + int(selected_episode_id),
            shuffle=False,
            persistent_workers=False,
        )

        episode_sample_count = 0
        for batch in episode_loader:
            observation, actions, data_indices, episode_indices = batch_to_model_inputs(batch, device)
            val_embeddings = frame_embedder(observation) if frame_embedder is not None else None
            batch_size = int(actions.shape[0])
            score_noise = None
            score_time = None
            if fixed_score_noise is not None:
                score_noise = fixed_score_noise.expand(batch_size, -1, -1).contiguous()
            if fixed_score_time is not None:
                score_time = torch.full((batch_size,), float(fixed_score_time), device=device, dtype=torch.float32)

            scorer.clear_runtime_cache()
            model.zero_grad(set_to_none=True)
            per_sample_loss = compute_per_sample_losses(model, observation, actions, noise=score_noise, time=score_time)
            loss = per_sample_loss.sum()
            loss.backward()

            sketches = scorer.compute_current_batch_sketches(batch_size=batch_size, device=device, loss_reduction="sum")
            sketch_chunks.append(sketches.detach().to(device="cpu", dtype=storage_dtype))
            if val_embeddings is not None:
                embedding_chunks.append(val_embeddings.detach().to(device="cpu", dtype=storage_dtype))
            data_index_chunks.append(data_indices.detach().to(device="cpu", dtype=torch.long))
            episode_index_chunks.append(episode_indices.detach().to(device="cpu", dtype=torch.long))
            if sample_task_indices is not None:
                sample_indices = data_indices.detach().cpu().numpy()
                task_index_chunks.append(
                    torch.as_tensor(sample_task_indices[sample_indices], dtype=torch.long, device="cpu")
                )
            scorer.clear_runtime_cache()
            model.zero_grad(set_to_none=True)

            episode_sample_count += batch_size
            total_sample_count += batch_size
            progress_bar.update(batch_size)

        if episode_sample_count == 0:
            raise RuntimeError(f"Validation episode {selected_episode_id} is empty, cannot compute Shapley sketches.")

    if total_sample_count == 0:
        raise RuntimeError("Selected validation episodes are empty, cannot compute Shapley sketches.")

    val_cache = SketchValCache(
        sketches=torch.cat(sketch_chunks, dim=0),
        embeddings=torch.cat(embedding_chunks, dim=0) if embedding_chunks else None,
        data_indices=torch.cat(data_index_chunks, dim=0),
        episode_indices=torch.cat(episode_index_chunks, dim=0),
        task_indices=torch.cat(task_index_chunks, dim=0) if task_index_chunks else None,
    )
    model.train(was_training)
    scorer.clear_runtime_cache()
    model.zero_grad(set_to_none=True)
    progress_bar.close()
    return selected_episode_ids, total_sample_count, val_cache
