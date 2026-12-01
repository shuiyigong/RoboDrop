"""Train π0.5 on LIBERO and score episodes online.

Each validation refresh caches a gradient sketch per selected validation frame.
Training frames are scored by cosine similarity to these sketches, weighted by
visual similarity. The saved scores include frame-level and episode-level means.
"""

import argparse
import contextlib
import dataclasses
import gc
import json
import logging
import os
import platform
import shutil
import sys
import time
from collections.abc import Iterable
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import jax
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb

import openpi.models.model as _model
import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data
from shapley_filter import FrozenDinoFrameEmbedder, LinearGhostSketchScorer, refresh_val_episode_sketches


DEFAULT_SHAPLEY_MODULE_REGEX = r"gemma_expert|action_in_proj|action_out_proj|time_mlp"
VALIDATION_EPISODES = {
    "pi05_libero_10": (0, 1, 3, 6, 9, 8, 10, 12, 14, 27, 22, 4, 34, 38, 25, 13, 20, 17, 15, 28),
}


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def get_latest_checkpoint_step(checkpoint_dir):
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]
    return max(checkpoint_steps) if checkpoint_steps else None


def log_memory_usage(device, step, phase="unknown"):
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = (torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)) / 1e9
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


def should_save_checkpoint(global_step, config) -> bool:
    return (global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps - 1


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config, *, force=False):
    if not is_main:
        return

    if force or should_save_checkpoint(global_step, config):
        final_ckpt_dir = config.checkpoint_dir / f"{global_step}"
        tmp_ckpt_dir = config.checkpoint_dir / f"tmp_{global_step}"

        if tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir)
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

        model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "model.safetensors")
        torch.save(optimizer.state_dict(), tmp_ckpt_dir / "optimizer.pt")

        metadata = {
            "global_step": global_step,
            "config": dataclasses.asdict(config),
            "timestamp": time.time(),
        }
        torch.save(metadata, tmp_ckpt_dir / "metadata.pt")

        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(tmp_ckpt_dir / "assets" / data_config.asset_id, norm_stats)

        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)

        logging.info(f"Saved checkpoint at step {global_step} -> {final_ckpt_dir}")
        if config.wandb_enabled:
            wandb.log({"checkpoint_step": global_step}, step=global_step)


def load_checkpoint(model, optimizer, checkpoint_dir, device):
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]

    if not checkpoint_steps:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step = max(checkpoint_steps)
    ckpt_dir = checkpoint_dir / f"{latest_step}"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    safetensors_path = ckpt_dir / "model.safetensors"
    if not safetensors_path.exists():
        raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")
    safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))

    optimizer_path = ckpt_dir / "optimizer.pt"
    if not optimizer_path.exists():
        raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")
    optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
    optimizer.load_state_dict(optimizer_state_dict)

    metadata = torch.load(ckpt_dir / "metadata.pt", map_location=device, weights_only=False)
    global_step = metadata.get("global_step", latest_step)

    logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
    return global_step


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: _data.Dataset, sample_episode_indices: np.ndarray):
        self._dataset = dataset
        self._sample_episode_indices = np.asarray(sample_episode_indices, dtype=np.int64)

    def __getitem__(self, index):
        sample = dict(self._dataset[index])
        sample["data_index"] = np.int64(index)
        sample["episode_index"] = np.int64(self._sample_episode_indices[index])
        return sample

    def __len__(self):
        return len(self._dataset)


class FixedIndexSubset(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, indices: np.ndarray):
        self._dataset = dataset
        self._indices = np.asarray(indices, dtype=np.int64)

    def __getitem__(self, index):
        return self._dataset[int(self._indices[index])]

    def __len__(self):
        return len(self._indices)


def build_indexed_datasets(
    config: _config.TrainConfig,
    *,
    val_episodes: int,
    task_aware_matching: bool = True,
):
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")

    dataset_root = Path(data_config.repo_id)
    episodes_meta_path = dataset_root / "meta" / "episodes.jsonl"
    if not episodes_meta_path.exists():
        raise FileNotFoundError(f"Episode metadata file not found: {episodes_meta_path}")
    tasks_meta_path = dataset_root / "meta" / "tasks.jsonl"
    if not tasks_meta_path.exists():
        raise FileNotFoundError(f"Task metadata file not found: {tasks_meta_path}")

    task_name_to_index: dict[str, int] = {}
    with tasks_meta_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_name = str(row["task"])
            task_index = int(row["task_index"])
            if task_name in task_name_to_index:
                raise ValueError(f"Duplicate task name in task metadata: {task_name!r}")
            task_name_to_index[task_name] = task_index

    episode_rows: list[tuple[int, int]] = []
    episode_task_indices: dict[int, int] = {}
    with episodes_meta_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            episode_index = int(row["episode_index"])
            task_names = row.get("tasks", [])
            if len(task_names) != 1:
                raise ValueError(
                    f"Expected exactly one task for episode {episode_index}, got {task_names!r}."
                )
            task_name = str(task_names[0])
            if task_name not in task_name_to_index:
                raise ValueError(f"Task {task_name!r} from episode {episode_index} is missing from {tasks_meta_path}.")
            episode_rows.append((episode_index, int(row["length"])))
            episode_task_indices[episode_index] = task_name_to_index[task_name]

    if not episode_rows:
        raise ValueError(f"No episode metadata found in {episodes_meta_path}")

    episode_rows.sort(key=lambda item: item[0])
    excluded_episode_ids = []

    all_episode_ids = np.asarray([episode_index for episode_index, _length in episode_rows], dtype=np.int64)
    total_episodes = len(all_episode_ids)

    fixed_val_episode_ids = VALIDATION_EPISODES.get(config.name)
    if fixed_val_episode_ids:
        val_episode_ids = np.asarray(
            sorted(fixed_val_episode_ids),
            dtype=np.int64,
        )
        if len(val_episode_ids) >= total_episodes:
            raise ValueError(
                f"Fixed validation episode count must be smaller than total episodes: {len(val_episode_ids)} >= {total_episodes}."
            )
        available_filtered_episode_set = set(int(ep) for ep in all_episode_ids.tolist())
        missing_val_ids = [int(ep) for ep in val_episode_ids.tolist() if int(ep) not in available_filtered_episode_set]
        if missing_val_ids:
            raise ValueError(
                f"Fixed validation episode ids are missing from dataset metadata: {missing_val_ids}. "
                f"Available range=[{int(all_episode_ids[0])}, {int(all_episode_ids[-1])}]"
            )
        train_episode_ids = np.asarray(
            [int(ep) for ep in all_episode_ids.tolist() if int(ep) not in set(int(x) for x in val_episode_ids.tolist())],
            dtype=np.int64,
        )
    else:
        val_episodes = min(val_episodes, total_episodes)
        if val_episodes <= 0:
            raise ValueError("Validation episode count must be positive.")
        if val_episodes >= total_episodes:
            raise ValueError(f"Validation episode count must be smaller than total episodes: {val_episodes} >= {total_episodes}.")

        if task_aware_matching:
            task_to_episode_ids: dict[int, list[int]] = {}
            for episode_index, _episode_length in episode_rows:
                task_to_episode_ids.setdefault(episode_task_indices[episode_index], []).append(episode_index)
            task_ids = sorted(task_to_episode_ids)
            if val_episodes < len(task_ids):
                raise ValueError(
                    f"shapley_val_episodes={val_episodes} is too small to reserve one validation episode for each "
                    f"of the {len(task_ids)} tasks required by task-aware matching."
                )

            base_count, remainder = divmod(val_episodes, len(task_ids))
            val_episode_list: list[int] = []
            for task_position, task_id in enumerate(task_ids):
                task_episode_ids = task_to_episode_ids[task_id]
                requested_count = base_count + int(task_position < remainder)
                if requested_count >= len(task_episode_ids):
                    raise ValueError(
                        f"Task {task_id} only has {len(task_episode_ids)} episodes; cannot reserve "
                        f"{requested_count} validation episodes while retaining training data for that task."
                    )
                val_episode_list.extend(task_episode_ids[-requested_count:])
            val_episode_ids = np.asarray(sorted(val_episode_list), dtype=np.int64)
        else:
            val_episode_ids = all_episode_ids[-val_episodes:].copy()
        val_episode_set_for_split = set(int(ep) for ep in val_episode_ids.tolist())
        train_episode_ids = np.asarray(
            [int(ep) for ep in all_episode_ids.tolist() if int(ep) not in val_episode_set_for_split],
            dtype=np.int64,
        )
    val_episode_set = set(int(ep) for ep in val_episode_ids.tolist())

    val_task_ids = {episode_task_indices[int(ep)] for ep in val_episode_ids.tolist()}
    train_task_ids = {episode_task_indices[int(ep)] for ep in train_episode_ids.tolist()}
    missing_val_task_ids = sorted(train_task_ids - val_task_ids)
    if task_aware_matching and missing_val_task_ids:
        raise ValueError(
            "Task-aware validation matching has no validation episode for training task ids "
            f"{missing_val_task_ids}. Check the suite configuration and dataset episode order."
        )

    train_index_list: list[int] = []
    val_index_list: list[int] = []
    sample_episode_indices = np.empty(sum(length for _, length in episode_rows), dtype=np.int64)
    sample_task_indices = np.empty(sum(length for _, length in episode_rows), dtype=np.int64)
    train_episode_to_indices: dict[int, np.ndarray] = {}
    val_episode_to_indices: dict[int, np.ndarray] = {}

    offset = 0
    for episode_index, episode_length in episode_rows:
        indices = np.arange(offset, offset + episode_length, dtype=np.int64)
        sample_episode_indices[offset : offset + episode_length] = episode_index
        sample_task_indices[offset : offset + episode_length] = episode_task_indices[episode_index]
        if episode_index in val_episode_set:
            val_index_list.extend(indices.tolist())
            val_episode_to_indices[int(episode_index)] = indices
        else:
            train_index_list.extend(indices.tolist())
            train_episode_to_indices[int(episode_index)] = indices
        offset += episode_length

    train_indices = np.asarray(train_index_list, dtype=np.int64)
    val_indices = np.asarray(val_index_list, dtype=np.int64)

    dataset = _data.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data.transform_dataset(dataset, data_config)
    indexed_dataset = IndexedDataset(dataset, sample_episode_indices)

    if len(indexed_dataset) != offset:
        raise ValueError(f"Dataset length mismatch: metadata implies {offset} samples, but dataset has {len(indexed_dataset)}.")
    if len(val_indices) == 0:
        raise ValueError("Validation split is empty after selecting the last episodes.")
    if len(train_indices) == 0:
        raise ValueError("Training split is empty after excluding validation episodes.")

    train_dataset = FixedIndexSubset(indexed_dataset, train_indices)
    val_dataset = FixedIndexSubset(indexed_dataset, val_indices)
    split_info = {
        "total_episodes": total_episodes,
        "all_episode_ids": all_episode_ids,
        "train_episode_ids": train_episode_ids,
        "val_episode_ids": val_episode_ids,
        "train_task_ids": np.asarray(sorted(train_task_ids), dtype=np.int64),
        "val_task_ids": np.asarray(sorted(val_task_ids), dtype=np.int64),
        "excluded_episode_ids": np.asarray(excluded_episode_ids, dtype=np.int64),
        "train_episode_to_indices": train_episode_to_indices,
        "val_episode_to_indices": val_episode_to_indices,
        "val_episode_task_indices": {
            int(episode_id): episode_task_indices[int(episode_id)] for episode_id in val_episode_ids.tolist()
        },
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "episodes_meta_path": str(episodes_meta_path),
        "tasks_meta_path": str(tasks_meta_path),
        "episode_rows": episode_rows,
        "sample_episode_indices": sample_episode_indices,
        "sample_task_indices": sample_task_indices,
    }
    return indexed_dataset, train_dataset, val_dataset, data_config, val_indices, split_info


def build_train_loader(
    dataset: torch.utils.data.Dataset,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    use_ddp: bool,
):
    sampler = None
    local_batch_size = batch_size
    if use_ddp:
        local_batch_size //= dist.get_world_size()
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=True,
            drop_last=True,
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    mp_context = None
    if num_workers > 0:
        import multiprocessing

        mp_context = multiprocessing.get_context("spawn")

    dataloader_kwargs = {
        "num_workers": num_workers,
        "multiprocessing_context": mp_context,
        "persistent_workers": num_workers > 0,
        "collate_fn": _data._collate_fn,
        "worker_init_fn": _data._worker_init_fn,
        "generator": generator,
    }
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=local_batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        **dataloader_kwargs,
    )
    return loader, sampler, local_batch_size


def build_val_loader(
    dataset: torch.utils.data.Dataset,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle: bool,
    persistent_workers: bool | None = None,
):
    generator = torch.Generator()
    generator.manual_seed(seed)

    mp_context = None
    if num_workers > 0:
        import multiprocessing

        mp_context = multiprocessing.get_context("spawn")

    if persistent_workers is None:
        persistent_workers = num_workers > 0

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        multiprocessing_context=mp_context,
        persistent_workers=persistent_workers,
        collate_fn=_data._collate_fn,
        worker_init_fn=_data._worker_init_fn,
        drop_last=False,
        generator=generator,
    )


def batch_to_model_inputs(batch, device):
    batch = jax.tree.map(torch.as_tensor, batch)
    data_indices = batch.pop("data_index").to(device=device, dtype=torch.long)
    episode_indices = batch.pop("episode_index").to(device=device, dtype=torch.long)
    observation = _model.Observation.from_dict(batch)
    observation = jax.tree.map(lambda x: x.to(device), observation)
    actions = batch["actions"].to(device=device, dtype=torch.float32)
    return observation, actions, data_indices, episode_indices


def compute_per_sample_losses(model, observation, actions, *, noise=None, time=None):
    losses = model(observation, actions, noise=noise, time=time)
    if isinstance(losses, list | tuple):
        losses = torch.stack(losses)
    elif not isinstance(losses, torch.Tensor):
        losses = torch.tensor(losses, device=actions.device, dtype=torch.float32)
    if losses.ndim == 0:
        losses = losses[None]
    return losses.reshape(losses.shape[0], -1).mean(dim=1)


def make_fixed_score_noise(model_cfg, *, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    noise = torch.randn(
        (1, int(model_cfg.action_horizon), int(model_cfg.action_dim)),
        generator=generator,
        dtype=torch.float32,
    )
    return noise.to(device=device, non_blocking=True)


def make_fixed_score_time(batch_size: int, *, device: torch.device) -> torch.Tensor:
    return torch.full((int(batch_size),), 0.6, device=device, dtype=torch.float32)


class EpisodeScoreTracker:
    def __init__(
        self,
        all_episode_ids: np.ndarray,
        train_episode_to_indices: dict[int, np.ndarray],
        sample_episode_indices: np.ndarray,
        device: torch.device,
    ):
        self._episode_ids = np.asarray(all_episode_ids, dtype=np.int64)
        self._train_episode_to_indices = {int(k): np.asarray(v, dtype=np.int64) for k, v in train_episode_to_indices.items()}
        self._sample_episode_indices = np.asarray(sample_episode_indices, dtype=np.int64)
        self._episode_id_to_pos = {int(ep): idx for idx, ep in enumerate(self._episode_ids.tolist())}
        self._device = device
        self._episode_cosine_score_sums = torch.zeros(len(self._episode_ids), device=device, dtype=torch.float32)
        self._episode_seen_samples = torch.zeros(len(self._episode_ids), device=device, dtype=torch.float32)
        self._sample_cosine_score_sums = torch.zeros(len(self._sample_episode_indices), device=device, dtype=torch.float32)
        self._sample_score_counts = torch.zeros(len(self._sample_episode_indices), device=device, dtype=torch.float32)

    def load_state(
        self,
        cosine_score_sums: torch.Tensor,
        seen_samples: torch.Tensor,
        sample_cosine_score_sums: torch.Tensor,
        sample_score_counts: torch.Tensor,
    ):
        for target, source in zip(
            (
                self._episode_cosine_score_sums,
                self._episode_seen_samples,
                self._sample_cosine_score_sums,
                self._sample_score_counts,
            ),
            (cosine_score_sums, seen_samples, sample_cosine_score_sums, sample_score_counts),
            strict=True,
        ):
            if target.shape != source.shape:
                raise ValueError("Loaded cosine score state has incompatible shape.")
            target.copy_(source)

    def update(
        self,
        data_indices: torch.Tensor,
        sample_cosine_scores: torch.Tensor,
    ) -> torch.Tensor:
        data_indices = data_indices.to(device=self._device, dtype=torch.long)
        sample_cosine_scores = sample_cosine_scores.detach().to(device=self._device, dtype=torch.float32)
        if data_indices.numel() == 0:
            empty = torch.empty(0, device=self._device, dtype=torch.float32)
            return empty

        self._sample_cosine_score_sums.index_add_(0, data_indices, sample_cosine_scores)
        self._sample_score_counts.index_add_(0, data_indices, torch.ones_like(sample_cosine_scores, dtype=torch.float32))

        batch_episode_indices = torch.as_tensor(
            self._sample_episode_indices[data_indices.detach().cpu().numpy()],
            device=self._device,
            dtype=torch.long,
        )
        unique_eps, inverse = torch.unique(batch_episode_indices, sorted=False, return_inverse=True)
        grouped_cosine_scores = torch.zeros(unique_eps.shape[0], device=self._device, dtype=torch.float32)
        grouped_counts = torch.zeros(unique_eps.shape[0], device=self._device, dtype=torch.float32)
        grouped_cosine_scores.index_add_(0, inverse, sample_cosine_scores)
        grouped_counts.index_add_(0, inverse, torch.ones_like(sample_cosine_scores, dtype=torch.float32))

        positions = torch.as_tensor(
            [self._episode_id_to_pos[int(ep)] for ep in unique_eps.detach().cpu().tolist()],
            device=self._device,
            dtype=torch.long,
        )
        self._episode_cosine_score_sums.index_add_(0, positions, grouped_cosine_scores)
        self._episode_seen_samples.index_add_(0, positions, grouped_counts)
        return grouped_cosine_scores / grouped_counts.clamp_min(1.0)

    def cloned_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._episode_cosine_score_sums.detach().clone(),
            self._episode_seen_samples.detach().clone(),
            self._sample_cosine_score_sums.detach().clone(),
            self._sample_score_counts.detach().clone(),
        )

    def materialize_sample_backfill(
        self,
        cosine_score_sums: torch.Tensor,
        seen_samples: torch.Tensor,
        sample_cosine_score_sums: torch.Tensor,
        sample_score_counts: torch.Tensor,
    ):
        episode_avg_cosine_scores = torch.where(
            seen_samples > 0,
            cosine_score_sums / seen_samples.clamp_min(1.0),
            torch.zeros_like(cosine_score_sums),
        )
        sample_cosine_scores = torch.where(
            sample_score_counts > 0,
            sample_cosine_score_sums / sample_score_counts.clamp_min(1.0),
            torch.zeros_like(sample_cosine_score_sums),
        ).cpu()
        for episode_id, sample_indices in self._train_episode_to_indices.items():
            pos = self._episode_id_to_pos[int(episode_id)]
            unseen_mask = sample_score_counts[sample_indices] <= 0
            if unseen_mask.any():
                unseen_indices = sample_indices[unseen_mask.cpu().numpy()]
                sample_cosine_scores[unseen_indices] = episode_avg_cosine_scores[pos].cpu()
        return episode_avg_cosine_scores.cpu(), sample_cosine_scores

def choose_random_val_episode_ids(
    val_episode_ids: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    *,
    num_episodes: int,
) -> list[int]:
    if num_episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}.")
    
    choose_count = min(num_episodes, len(val_episode_ids))
    
    # 不再使用 dist.broadcast
    # 只要所有 Rank 的 rng 种子相同，且调用顺序一致，选出的 ID 就会完全一致
    picked = rng.choice(val_episode_ids, size=choose_count, replace=False)
    
    # 转换为 Python list
    selected_list = [int(x) for x in np.asarray(picked).tolist()]
    
    # (可选) 增加一个简单的日志来验证所有 Rank 选的是否一致
    # logging.debug(f"Rank {dist.get_rank() if dist.is_initialized() else 0} selected: {selected_list}")
    
    return selected_list


def reduce_score_state(*tensors: torch.Tensor) -> None:
    if dist.is_initialized():
        for tensor in tensors:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)


def sync_across_ranks(device: torch.device | None = None):
    if not dist.is_initialized():
        return
    if device is not None and device.type == "cuda" and device.index is not None:
        dist.barrier(device_ids=[device.index])
    else:
        dist.barrier()


def save_shapley_scores(
    output_path,
    *,
    episode_tracker: EpisodeScoreTracker,
    episode_cosine_score_sums: torch.Tensor,
    episode_seen_samples: torch.Tensor,
    sample_cosine_score_sums: torch.Tensor,
    sample_score_counts: torch.Tensor,
    val_indices: np.ndarray,
    module_names: Iterable[str],
    global_step: int,
    all_episode_ids: np.ndarray,
    train_episode_ids: np.ndarray,
    val_episode_ids: np.ndarray,
    excluded_episode_ids: np.ndarray,
    selected_val_episode_history: list[list[int]],
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    episode_avg_cosine_scores, sample_cosine_scores = episode_tracker.materialize_sample_backfill(
        episode_cosine_score_sums.cpu(),
        episode_seen_samples.cpu(),
        sample_cosine_score_sums.cpu(),
        sample_score_counts.cpu(),
    )
    payload = {
        "avg_cosine_scores": sample_cosine_scores,
        "cosine_higher_is_better": True,
        "episode_cosine_score_sums": episode_cosine_score_sums.cpu(),
        "episode_seen_samples": episode_seen_samples.cpu(),
        "episode_avg_cosine_scores": episode_avg_cosine_scores,
        "sample_cosine_score_sums": sample_cosine_score_sums.cpu(),
        "sample_score_counts": sample_score_counts.cpu(),
        "all_episode_ids": torch.as_tensor(all_episode_ids, dtype=torch.long),
        "train_episode_ids": torch.as_tensor(train_episode_ids, dtype=torch.long),
        "val_episode_ids": torch.as_tensor(val_episode_ids, dtype=torch.long),
        "excluded_episode_ids": torch.as_tensor(excluded_episode_ids, dtype=torch.long),
        "val_indices": torch.as_tensor(val_indices, dtype=torch.long),
        "selected_val_episode_history": torch.as_tensor(selected_val_episode_history, dtype=torch.long),
        "val_episode_batch_size": len(selected_val_episode_history[-1]) if selected_val_episode_history else 0,
        "scored_modules": list(module_names),
        "global_step": global_step,
        "score_mode": "per_frame_gradient_topk_val_sample",
    }
    step_output_path = output_path.with_name(f"{output_path.stem}_step_{global_step}{output_path.suffix}")
    torch.save(payload, step_output_path)


def maybe_load_episode_score_state(output_path, *, num_episodes: int, device: torch.device):
    if not output_path.exists():
        return None

    payload = torch.load(output_path, map_location="cpu", weights_only=False)
    cosine_score_sums = payload.get("episode_cosine_score_sums")
    seen_samples = payload.get("episode_seen_samples")
    sample_cosine_score_sums = payload.get("sample_cosine_score_sums")
    sample_score_counts = payload.get("sample_score_counts")
    if any(value is None for value in (cosine_score_sums, seen_samples, sample_cosine_score_sums, sample_score_counts)):
        raise ValueError(f"Score file {output_path} is missing cosine accumulators or counts.")
    if len(cosine_score_sums) != num_episodes or len(seen_samples) != num_episodes:
        raise ValueError(f"Episode score file {output_path} size mismatch: expected {num_episodes} episodes.")
    if not payload.get("cosine_higher_is_better", False):
        cosine_score_sums = -cosine_score_sums
        sample_cosine_score_sums = -sample_cosine_score_sums
    state = tuple(
        value.to(device=device, dtype=torch.float32)
        for value in (cosine_score_sums, seen_samples, sample_cosine_score_sums, sample_score_counts)
    )
    history = payload.get("selected_val_episode_history")
    return state, history.tolist() if history is not None else []


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--shapley_val_episodes",
        type=int,
        default=50,
        help="Number of validation episodes to reserve for configs without a fixed validation split.",
    )
    parser.add_argument("--shapley_refresh_interval", type=int, default=200)
    parser.add_argument("--shapley_save_interval", type=int, default=5000)
    parser.add_argument(
        "--shapley_val_episode_batch",
        type=int,
        default=10,
        help="How many validation episodes to use at each refresh; must cover every task when task-aware matching is enabled.",
    )
    parser.add_argument(
        "--no_shapley_task_aware_matching",
        "--no-shapley-task-aware-matching",
        dest="shapley_task_aware_matching",
        action="store_false",
        help="Search DINO top-k across all selected validation episodes, regardless of LIBERO task.",
    )
    parser.add_argument(
        "--shapley_val_frame_stride",
        type=int,
        default=1,
        help="Use every Nth frame of each selected validation episode for gradient sketches; 1 uses all frames.",
    )
    parser.add_argument(
        "--shapley_module_regex",
        type=str,
        default=DEFAULT_SHAPLEY_MODULE_REGEX,
        help="Regex for selecting scored nn.Linear modules. Defaults to action-side modules.",
    )
    parser.add_argument(
        "--shapley_sketch_dim",
        type=int,
        default=4096,
        help="CountSketch dimension used to cache per-validation-frame gradient sketches.",
    )
    parser.add_argument(
        "--shapley_similarity_temperature",
        type=float,
        default=0.1,
        help="Softmax temperature for vision-embedding weights over selected validation frames.",
    )
    parser.add_argument(
        "--shapley_similarity_top_k",
        type=int,
        default=15,
        help="If positive, only the top-k most visually similar validation frames contribute to each train frame.",
    )
    parser.add_argument(
        "--shapley_sketch_storage_dtype",
        type=str,
        choices=("float16", "bfloat16", "float32"),
        default="float16",
        help="CPU storage dtype for cached validation sketches and vision embeddings.",
    )
    parser.add_argument(
        "--shapley_dino_model",
        type=str,
        default="dinov2_vits14",
        help="Frozen DINOv2 model loaded via torch.hub for visual similarity embeddings.",
    )
    parser.add_argument(
        "--shapley_dino_image_size",
        type=int,
        default=224,
        help="Square image size used for frozen DINOv2 embeddings.",
    )
    parser.add_argument(
        "--shapley_dino_pooling",
        type=str,
        choices=("patch_mean", "patch_flatten", "cls"),
        default="patch_mean",
        help="How to pool DINOv2 image tokens into one vector per camera view.",
    )
    parser.add_argument(
        "--shapley_dino_cache_dir",
        type=str,
        default=None,
        help="Optional torch hub cache directory for DINOv2 weights.",
    )
    parser.add_argument("--shapley_output_name", type=str, default="inrun_shapley_scores_episode.pt")
    parser.add_argument(
        "--stop_after_one_epoch",
        action="store_true",
        help="If set, train through one complete training DataLoader epoch, save a checkpoint, then exit.",
    )
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    config = _config.cli()
    return config, args


def train_loop(config: _config.TrainConfig, shapley_args):
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)
    val_episode_rng = np.random.default_rng(config.seed + 97)

    resuming = False
    if config.resume:
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}")
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif config.overwrite and config.checkpoint_dir.exists():
        shutil.rmtree(config.checkpoint_dir)
        logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    if not resuming:
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Created experiment checkpoint directory: {config.checkpoint_dir}")
    else:
        logging.info(f"Using existing experiment checkpoint directory: {config.checkpoint_dir}")

    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    world_size = torch.distributed.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})")

    indexed_dataset, train_dataset, val_dataset, data_config, val_indices, split_info = build_indexed_datasets(
        config,
        val_episodes=shapley_args.shapley_val_episodes,
        task_aware_matching=shapley_args.shapley_task_aware_matching,
    )

    if is_main:
        logging.info(
            f"Episode-based split: train_episodes={len(split_info['train_episode_ids'])} val_episodes={len(split_info['val_episode_ids'])} excluded_episodes={list(int(x) for x in split_info['excluded_episode_ids'].tolist())} train_samples={split_info['train_samples']} val_samples={split_info['val_samples']} val_episode_range=[{int(split_info['val_episode_ids'][0])}, {int(split_info['val_episode_ids'][-1])}] meta={split_info['episodes_meta_path']}"
        )
    train_loader, train_sampler, effective_batch_size = build_train_loader(
        train_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        use_ddp=use_ddp,
    )
    if is_main:
        logging.info(
            f"Using shuffled training batches: each local batch has {effective_batch_size} randomly sampled training frames."
        )
    val_preview_loader = build_val_loader(
        val_dataset,
        batch_size=effective_batch_size,
        num_workers=min(config.num_workers, 2),
        seed=config.seed + local_rank,
        shuffle=True,
    )

    if is_main and config.wandb_enabled and not resuming:
        sample_batch = next(iter(val_preview_loader))
        observation, actions, _data_indices, _episode_indices = batch_to_model_inputs(sample_batch, device)
        sample_batch_dict = observation.to_dict()
        sample_batch_dict["actions"] = actions

        def to_hwc(img: torch.Tensor) -> torch.Tensor:
            if img.ndim != 3:
                raise ValueError(f"Expected a 3D image tensor, got shape {tuple(img.shape)}")
            if img.shape[-1] in (1, 3, 4):
                return img
            if img.shape[0] in (1, 3, 4):
                return img.permute(1, 2, 0)
            raise ValueError(f"Unrecognized image layout for wandb logging: {tuple(img.shape)}")

        images_to_log = []
        batch_size = next(iter(sample_batch_dict["image"].values())).shape[0]
        for i in range(min(5, batch_size)):
            img_concatenated = torch.cat([to_hwc(img[i]) for img in sample_batch_dict["image"].values()], axis=1)
            images_to_log.append(wandb.Image(img_concatenated.cpu().numpy()))
        wandb.log({"camera_views": images_to_log}, step=0)

    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = config.model
        object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    raw_model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    if hasattr(raw_model, "gradient_checkpointing_disable"):
        raw_model.gradient_checkpointing_disable()
        logging.info("Disabled gradient checkpointing to preserve In-Run Shapley hook correctness")
    else:
        logging.info("Gradient checkpointing is not enabled for this model")

    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    scorer = LinearGhostSketchScorer(
        raw_model,
        shapley_args.shapley_module_regex,
        sketch_dim=shapley_args.shapley_sketch_dim,
        seed=config.seed + 31337,
        device=device,
    )
    frame_embedder = FrozenDinoFrameEmbedder(
        model_name=shapley_args.shapley_dino_model,
        device=device,
        image_size=shapley_args.shapley_dino_image_size,
        pooling=shapley_args.shapley_dino_pooling,
        cache_dir=shapley_args.shapley_dino_cache_dir,
    )
    if is_main:
        logging.info(
            "Using frozen DINOv2 visual embedder: model=%s image_size=%d pooling=%s",
            shapley_args.shapley_dino_model,
            shapley_args.shapley_dino_image_size,
            shapley_args.shapley_dino_pooling,
        )

    model = raw_model
    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            raw_model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
            static_graph=world_size >= 8,
        )

    if config.pytorch_weight_path is not None:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")
        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")
        safetensors.torch.load_model((model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model), model_path)
        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr_schedule.peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )

    global_step = 0
    if resuming:
        global_step = load_checkpoint(model, optim, config.checkpoint_dir, device)
        logging.info(f"Resumed training from step {global_step}")

    def lr_schedule(step: int):
        if step < config.lr_schedule.warmup_steps:
            init_lr = config.lr_schedule.peak_lr / (config.lr_schedule.warmup_steps + 1)
            return init_lr + (config.lr_schedule.peak_lr - init_lr) * step / config.lr_schedule.warmup_steps
        progress = min(1.0, (step - config.lr_schedule.warmup_steps) / max(1, config.lr_schedule.decay_steps - config.lr_schedule.warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return config.lr_schedule.decay_lr + (config.lr_schedule.peak_lr - config.lr_schedule.decay_lr) * cos

    sketch_storage_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[shapley_args.shapley_sketch_storage_dtype]
    score_output_path = config.checkpoint_dir / shapley_args.shapley_output_name
    episode_tracker = EpisodeScoreTracker(
        split_info["all_episode_ids"],
        split_info["train_episode_to_indices"],
        split_info["sample_episode_indices"],
        device,
    )
    selected_val_episode_history: list[list[int]] = []
    loaded_state = None
    if resuming:
        resume_score_path = score_output_path.with_name(
            f"{score_output_path.stem}_step_{global_step}{score_output_path.suffix}"
        )
        if not resume_score_path.exists():
            resume_score_path = score_output_path
        loaded_state = maybe_load_episode_score_state(
            resume_score_path, num_episodes=len(split_info["all_episode_ids"]), device=device
        )
    if loaded_state is not None:
        score_state, selected_val_episode_history = loaded_state
        if not use_ddp or is_main:
            episode_tracker.load_state(*score_state)
        if is_main:
            logging.info(f"Loaded existing episode-level Shapley score state from {resume_score_path}")

    model.train()
    fixed_score_noise = make_fixed_score_noise(model_cfg, seed=config.seed, device=device)
    selected_val_episode_ids, val_episode_sample_count, val_cache = refresh_val_episode_sketches(
        model,
        indexed_dataset,
        scorer,
        frame_embedder,
        device,
        val_episode_to_indices=split_info["val_episode_to_indices"],
        val_episode_ids=split_info["val_episode_ids"],
        val_episode_task_indices=(
            split_info["val_episode_task_indices"] if shapley_args.shapley_task_aware_matching else None
        ),
        val_batch_size=effective_batch_size,
        num_workers=config.num_workers,
        seed=config.seed + local_rank,
        rng=val_episode_rng,
        num_val_episodes_to_average=shapley_args.shapley_val_episode_batch,
        storage_dtype=sketch_storage_dtype,
        choose_random_val_episode_ids=choose_random_val_episode_ids,
        fixed_index_subset_cls=FixedIndexSubset,
        build_val_loader=build_val_loader,
        batch_to_model_inputs=batch_to_model_inputs,
        compute_per_sample_losses=compute_per_sample_losses,
        sample_task_indices=(split_info["sample_task_indices"] if shapley_args.shapley_task_aware_matching else None),
        fixed_score_noise=fixed_score_noise,
        fixed_score_time=0.6,
        val_frame_stride=shapley_args.shapley_val_frame_stride,
    )
    selected_val_episode_history.append([int(x) for x in selected_val_episode_ids])

    start_time = time.time()
    infos = []
    if is_main:
        logging.info(f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}")
        logging.info(f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, num_train_steps={config.num_train_steps}")
        logging.info(
            f"Episode-level In-Run Data Shapley with CountSketch + frozen DINOv2 weights: score_train_gradient=per_frame_gradient, task_aware_matching={shapley_args.shapley_task_aware_matching}, val_top_k={shapley_args.shapley_similarity_top_k}, val_frame_stride={shapley_args.shapley_val_frame_stride}, val_episodes={len(split_info['val_episode_ids'])}, refresh_interval={shapley_args.shapley_refresh_interval}, initial_val_episodes={selected_val_episode_ids}, initial_val_episode_samples={val_episode_sample_count}, sketch_dim={scorer.sketch_dim}, dino_model={shapley_args.shapley_dino_model}, similarity_temperature={shapley_args.shapley_similarity_temperature}, modules={scorer.module_names}"
        )
        logging.info(f"Score modules include all matched nn.Linear layers: count={len(scorer.module_names)}")

    pbar = tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main) if is_main else None

    stop_after_epoch = False
    while global_step < config.num_train_steps and not stop_after_epoch:
        if train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(global_step // max(1, len(train_loader)))

        for batch in train_loader:
            if global_step >= config.num_train_steps:
                break

            if global_step > 0 and global_step % shapley_args.shapley_refresh_interval == 0:
                fixed_score_noise = make_fixed_score_noise(model_cfg, seed=config.seed + global_step, device=device)
                selected_val_episode_ids, val_episode_sample_count, val_cache = refresh_val_episode_sketches(
                    model,
                    indexed_dataset,
                    scorer,
                    frame_embedder,
                    device,
                    val_episode_to_indices=split_info["val_episode_to_indices"],
                    val_episode_ids=split_info["val_episode_ids"],
                    val_episode_task_indices=(
                        split_info["val_episode_task_indices"] if shapley_args.shapley_task_aware_matching else None
                    ),
                    val_batch_size=effective_batch_size,
                    num_workers=config.num_workers,
                    seed=config.seed + local_rank + global_step,
                    rng=val_episode_rng,
                    num_val_episodes_to_average=shapley_args.shapley_val_episode_batch,
                    storage_dtype=sketch_storage_dtype,
                    choose_random_val_episode_ids=choose_random_val_episode_ids,
                    fixed_index_subset_cls=FixedIndexSubset,
                    build_val_loader=build_val_loader,
                    batch_to_model_inputs=batch_to_model_inputs,
                    compute_per_sample_losses=compute_per_sample_losses,
                    sample_task_indices=(
                        split_info["sample_task_indices"] if shapley_args.shapley_task_aware_matching else None
                    ),
                    fixed_score_noise=fixed_score_noise,
                    fixed_score_time=0.6,
                    val_frame_stride=shapley_args.shapley_val_frame_stride,
                )
                selected_val_episode_history.append([int(x) for x in selected_val_episode_ids])

            observation, actions, data_indices, _episode_indices = batch_to_model_inputs(batch, device)
            train_embeddings = frame_embedder(observation)

            for pg in optim.param_groups:
                pg["lr"] = lr_schedule(global_step)
            current_lr = optim.param_groups[0]["lr"]

            scorer.clear_runtime_cache()
            optim.zero_grad(set_to_none=True)

            score_noise = fixed_score_noise.expand(int(actions.shape[0]), -1, -1).contiguous()
            score_time = make_fixed_score_time(int(actions.shape[0]), device=device)
            score_sync_context = model.no_sync() if isinstance(model, torch.nn.parallel.DistributedDataParallel) else contextlib.nullcontext()
            with score_sync_context:
                score_per_sample_loss = compute_per_sample_losses(
                    model,
                    observation,
                    actions,
                    noise=score_noise,
                    time=score_time,
                )
                score_per_sample_loss.mean().backward()

            sample_grad_cosine = scorer.score_current_batch(
                batch_size=score_per_sample_loss.shape[0],
                device=device,
                val_cache=val_cache,
                train_embeddings=train_embeddings,
                temperature=shapley_args.shapley_similarity_temperature,
                top_k=shapley_args.shapley_similarity_top_k,
                train_task_indices=(
                    torch.as_tensor(
                        split_info["sample_task_indices"][data_indices.detach().cpu().numpy()],
                        device=device,
                        dtype=torch.long,
                    )
                    if shapley_args.shapley_task_aware_matching
                    else None
                ),
            )
            episode_cosine_scores = episode_tracker.update(
                data_indices,
                sample_grad_cosine,
            )

            optim.zero_grad(set_to_none=True)
            scorer.clear_runtime_cache()

            per_sample_loss = compute_per_sample_losses(model, observation, actions)
            loss = per_sample_loss.mean()
            loss.backward()

            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_backward")

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optimizer.clip_gradient_norm)
            optim.step()
            optim.zero_grad(set_to_none=True)
            scorer.clear_runtime_cache()

            if is_main:
                if episode_cosine_scores.numel() > 0:
                    score_mean = float(episode_cosine_scores.mean().item())
                    score_min = float(episode_cosine_scores.min().item())
                    score_max = float(episode_cosine_scores.max().item())
                else:
                    score_mean = 0.0
                    score_min = 0.0
                    score_max = 0.0
                infos.append(
                    {
                        "loss": loss.item(),
                        "learning_rate": current_lr,
                        "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                        "score_mean": score_mean,
                        "score_min": score_min,
                        "score_max": score_max,
                        "current_val_episode_ids": [int(x) for x in selected_val_episode_ids],
                    }
                )

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)
                avg_score_mean = sum(info["score_mean"] for info in infos) / len(infos)
                avg_score_min = min(info["score_min"] for info in infos)
                avg_score_max = max(info["score_max"] for info in infos)
                current_val_episodes = infos[-1]["current_val_episode_ids"] if infos else [int(x) for x in selected_val_episode_ids]
                grad_values = [info["grad_norm"] for info in infos if info["grad_norm"] is not None]
                avg_grad_norm = sum(grad_values) / len(grad_values) if grad_values else None

                logging.info(
                    f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} episode_cosine_score_mean={avg_score_mean:.4e} episode_cosine_score_min={avg_score_min:.4e} episode_cosine_score_max={avg_score_max:.4e} val_episodes={current_val_episodes} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"
                    if avg_grad_norm is not None
                    else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} episode_cosine_score_mean={avg_score_mean:.4e} episode_cosine_score_min={avg_score_min:.4e} episode_cosine_score_max={avg_score_max:.4e} val_episodes={current_val_episodes} time={elapsed:.1f}s"
                )

                if config.wandb_enabled and infos:
                    log_payload = {
                        "loss": avg_loss,
                        "learning_rate": avg_lr,
                        "step": global_step,
                        "time_per_step": elapsed / max(1, config.log_interval),
                        "shapley/episode_cosine_score_mean": avg_score_mean,
                        "shapley/episode_cosine_score_min": avg_score_min,
                        "shapley/episode_cosine_score_max": avg_score_max,
                        "shapley/current_val_episode_ids": current_val_episodes,
                    }
                    if avg_grad_norm is not None:
                        log_payload["grad_norm"] = avg_grad_norm
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []

            global_step += 1
            if should_save_checkpoint(global_step, config):
                sync_across_ranks(device)
                save_checkpoint(model, optim, global_step, config, is_main, data_config)
                sync_across_ranks(device)

            if global_step % shapley_args.shapley_save_interval == 0 or global_step == config.num_train_steps:
                sync_across_ranks(device)
                (
                    synced_episode_cosine_score_sums,
                    synced_episode_seen_samples,
                    synced_sample_cosine_score_sums,
                    synced_sample_score_counts,
                ) = episode_tracker.cloned_state()
                reduce_score_state(
                    synced_episode_cosine_score_sums, synced_episode_seen_samples,
                    synced_sample_cosine_score_sums, synced_sample_score_counts,
                )
                if is_main:
                    save_shapley_scores(
                        score_output_path,
                        episode_tracker=episode_tracker,
                        episode_cosine_score_sums=synced_episode_cosine_score_sums,
                        episode_seen_samples=synced_episode_seen_samples,
                        sample_cosine_score_sums=synced_sample_cosine_score_sums,
                        sample_score_counts=synced_sample_score_counts,
                        val_indices=val_indices,
                        module_names=scorer.module_names,
                        global_step=global_step,
                        all_episode_ids=split_info["all_episode_ids"],
                        train_episode_ids=split_info["train_episode_ids"],
                        val_episode_ids=split_info["val_episode_ids"],
                        excluded_episode_ids=split_info["excluded_episode_ids"],
                        selected_val_episode_history=selected_val_episode_history,
                    )
                sync_across_ranks(device)

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "lr": f"{current_lr:.2e}",
                        "episode_cosine_score": f"{(episode_cosine_scores.mean().item() if episode_cosine_scores.numel() > 0 else 0.0):.2e}",
                        "val_episodes": selected_val_episode_ids,
                        "step": global_step,
                    }
                )

        if shapley_args.stop_after_one_epoch:
            # Save even when this epoch boundary does not align with save_interval.
            sync_across_ranks(device)
            save_checkpoint(model, optim, global_step, config, is_main, data_config, force=True)
            sync_across_ranks(device)
            if is_main:
                logging.info("Stopping after one complete training epoch at step %d", global_step)
            stop_after_epoch = True

    if pbar is not None:
        pbar.close()

    (
        synced_episode_cosine_score_sums,
        synced_episode_seen_samples,
        synced_sample_cosine_score_sums,
        synced_sample_score_counts,
    ) = episode_tracker.cloned_state()
    reduce_score_state(
        synced_episode_cosine_score_sums, synced_episode_seen_samples,
        synced_sample_cosine_score_sums, synced_sample_score_counts,
    )
    sync_across_ranks(device)
    if is_main:
        save_shapley_scores(
            score_output_path,
            episode_tracker=episode_tracker,
            episode_cosine_score_sums=synced_episode_cosine_score_sums,
            episode_seen_samples=synced_episode_seen_samples,
            sample_cosine_score_sums=synced_sample_cosine_score_sums,
            sample_score_counts=synced_sample_score_counts,
            val_indices=val_indices,
            module_names=scorer.module_names,
            global_step=global_step,
            all_episode_ids=split_info["all_episode_ids"],
            train_episode_ids=split_info["train_episode_ids"],
            val_episode_ids=split_info["val_episode_ids"],
            excluded_episode_ids=split_info["excluded_episode_ids"],
            selected_val_episode_history=selected_val_episode_history,
        )
    sync_across_ranks(device)

    scorer.close()
    if is_main and config.wandb_enabled:
        wandb.finish()
    cleanup_ddp()


def main():
    init_logging()
    config, shapley_args = parse_args()
    train_loop(config, shapley_args)


if __name__ == "__main__":
    main()
