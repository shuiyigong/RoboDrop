"""Normal PyTorch training with cosine, random, or explicit episode filters."""

import argparse
import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

import openpi.training.config as _config
import openpi.training.data_loader as _data


def _parse_episode_id_argument(value: str) -> tuple[int, ...]:
    """Parse one comma- or whitespace-separated CLI episode-ID value."""
    try:
        episode_ids = tuple(int(episode_id) for episode_id in value.replace(",", " ").split())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Invalid episode ID list: {value!r}") from error
    if not episode_ids:
        raise argparse.ArgumentTypeError("Episode ID list must not be empty.")
    return episode_ids


def _load_base_script() -> ModuleType:
    base_script_path = Path(__file__).with_name("train_pytorch.py")
    spec = importlib.util.spec_from_file_location("train_pytorch_base", base_script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load base training script from {base_script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_base = _load_base_script()


def _load_episode_cosine_scores(
    score_path: Path,
    dataset_episode_ids: np.ndarray,
) -> tuple[dict[int, float], np.ndarray, np.ndarray | None]:
    if not score_path.exists():
        raise FileNotFoundError(f"Episode score file not found: {score_path}")

    payload = torch.load(score_path, map_location="cpu", weights_only=False)
    cosine_scores = payload.get("episode_avg_cosine_scores")
    score_episode_ids = payload.get("all_episode_ids")
    val_episode_ids = payload.get("val_episode_ids")
    if cosine_scores is None or score_episode_ids is None or val_episode_ids is None:
        raise ValueError(
            f"Score file {score_path} must contain 'episode_avg_cosine_scores', "
            "'all_episode_ids', and 'val_episode_ids'."
        )

    cosine_scores = torch.as_tensor(cosine_scores, dtype=torch.float32).cpu().numpy()
    if not payload.get("cosine_higher_is_better", False):
        cosine_scores = -cosine_scores
    score_episode_ids = torch.as_tensor(score_episode_ids, dtype=torch.int64).cpu().numpy()
    val_episode_ids = torch.as_tensor(val_episode_ids, dtype=torch.int64).cpu().numpy()
    if cosine_scores.ndim != 1 or score_episode_ids.ndim != 1 or val_episode_ids.ndim != 1:
        raise ValueError("Saved episode cosine scores and episode IDs must be one-dimensional.")
    if cosine_scores.shape[0] != score_episode_ids.shape[0]:
        raise ValueError(
            f"Episode cosine score size mismatch: {cosine_scores.shape[0]} scores for "
            f"{score_episode_ids.shape[0]} episode IDs."
        )
    if set(score_episode_ids.tolist()) != set(dataset_episode_ids.tolist()):
        raise ValueError("Episode IDs in the score file do not match the current dataset metadata.")
    if not set(val_episode_ids.tolist()).issubset(set(score_episode_ids.tolist())):
        raise ValueError("Saved validation episode IDs are not present in the score file.")

    train_episode_ids = payload.get("train_episode_ids")
    if train_episode_ids is not None:
        train_episode_ids = torch.as_tensor(train_episode_ids, dtype=torch.int64).cpu().numpy()
        if train_episode_ids.ndim != 1:
            raise ValueError("Saved training episode IDs must be one-dimensional.")
        if not set(train_episode_ids.tolist()).issubset(set(score_episode_ids.tolist())):
            raise ValueError("Saved training episode IDs are not present in the score file.")

    return {
        int(episode_id): float(score)
        for episode_id, score in zip(score_episode_ids.tolist(), cosine_scores.tolist(), strict=True)
    }, val_episode_ids, train_episode_ids


def _lowest_cosine_episode_ids(
    all_episode_ids: np.ndarray,
    cosine_by_id: dict[int, float],
    val_episode_ids: np.ndarray,
    *,
    top_percent: float,
) -> np.ndarray:
    if not 0.0 <= top_percent <= 100.0:
        raise ValueError(f"top_cosine_percent must be in [0, 100], got {top_percent}.")

    val_episode_set = {int(episode_id) for episode_id in val_episode_ids.tolist()}
    non_val_episode_ids = np.asarray(
        [episode_id for episode_id in all_episode_ids if int(episode_id) not in val_episode_set], dtype=np.int64
    )
    remove_count = int(np.ceil(len(non_val_episode_ids) * top_percent / 100.0))
    if remove_count == 0:
        return np.asarray([], dtype=np.int64)

    scores = np.asarray([cosine_by_id[int(episode_id)] for episode_id in non_val_episode_ids], dtype=np.float32)
    # Stable sorting makes the selected set deterministic if scores are tied.
    return non_val_episode_ids[np.argsort(scores, kind="stable")[:remove_count]]


def _random_episode_ids(
    all_episode_ids: np.ndarray,
    val_episode_ids: np.ndarray,
    *,
    drop_percent: float,
    seed: int,
) -> np.ndarray:
    if not 0.0 <= drop_percent <= 100.0:
        raise ValueError(f"random_drop_percent must be in [0, 100], got {drop_percent}.")

    val_episode_set = {int(episode_id) for episode_id in val_episode_ids.tolist()}
    non_val_episode_ids = np.asarray(
        [episode_id for episode_id in all_episode_ids if int(episode_id) not in val_episode_set], dtype=np.int64
    )
    remove_count = int(np.ceil(len(non_val_episode_ids) * drop_percent / 100.0))
    if remove_count == 0:
        return np.asarray([], dtype=np.int64)

    rng = np.random.default_rng(seed)
    shuffled_episode_ids = non_val_episode_ids.copy()
    rng.shuffle(shuffled_episode_ids)
    return shuffled_episode_ids[:remove_count]


def _specified_episode_ids(
    episode_ids: tuple[int, ...],
    all_episode_ids: np.ndarray,
) -> np.ndarray:
    """Validate and return an explicitly requested set of episodes to remove."""
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("filter_episode_ids must not contain duplicate episode IDs.")

    dataset_episode_set = {int(episode_id) for episode_id in all_episode_ids.tolist()}
    unknown_episode_ids = [episode_id for episode_id in episode_ids if episode_id not in dataset_episode_set]
    if unknown_episode_ids:
        raise ValueError(
            "filter_episode_ids contains episode IDs absent from the dataset metadata: "
            f"{unknown_episode_ids}"
        )
    return np.asarray(episode_ids, dtype=np.int64)


def _write_filter_report(
    checkpoint_dir: Path,
    *,
    filter_method: str,
    filter_percent: float | None,
    score_path: Path | None,
    val_episode_ids: np.ndarray,
    removed_episode_ids: np.ndarray,
    cosine_by_id: dict[int, float] | None = None,
) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_path = checkpoint_dir / "filtered_train_episodes.txt"
    lines = [
        f"filter_method: {filter_method}",
        f"saved_val_episode_count: {len(val_episode_ids)}",
        f"removed_episode_count: {len(removed_episode_ids)}",
    ]
    if filter_percent is not None:
        lines.insert(1, f"filter_percent: {filter_percent}")
    if score_path is not None:
        lines.append(f"episode_score_path: {score_path}")
    lines.append("removed_episodes:")
    if cosine_by_id is None:
        lines.extend(f"episode={int(episode_id)}" for episode_id in removed_episode_ids)
    else:
        lines.extend(
            f"episode={int(episode_id)} avg_cosine_score={cosine_by_id[int(episode_id)]:.6e}"
            for episode_id in removed_episode_ids
        )
    report_path.write_text("\n".join(lines) + "\n")
    logging.info("Saved episode-filter report to %s", report_path)


def build_filtered_datasets(
    config: _config.TrainConfig,
    *,
    filter_mode: str,
    score_path: Path | None,
    top_percent: float,
    random_drop_percent: float,
    specified_episode_ids: tuple[int, ...],
    min_episodes_after_filter: int,
):
    """Build train_pytorch.py's loader with only the requested episodes removed."""
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")

    episodes_meta_path = Path(data_config.repo_id) / "meta" / "episodes.jsonl"
    if not episodes_meta_path.exists():
        raise FileNotFoundError(f"Episode metadata file not found: {episodes_meta_path}")
    episode_rows = []
    with episodes_meta_path.open() as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                episode_rows.append((int(row["episode_index"]), int(row["length"])))
    episode_rows.sort(key=lambda row: row[0])
    if not episode_rows:
        raise ValueError(f"No episode metadata found in {episodes_meta_path}")

    all_episode_ids = np.asarray([episode_id for episode_id, _ in episode_rows], dtype=np.int64)
    cosine_by_id = None
    if filter_mode == "cosine":
        if score_path is None:
            raise ValueError("--episode_score_path is required for cosine filtering.")
        cosine_by_id, val_episode_ids, _ = _load_episode_cosine_scores(score_path, all_episode_ids)
        removed_episode_ids = _lowest_cosine_episode_ids(
            all_episode_ids, cosine_by_id, val_episode_ids, top_percent=top_percent
        )
    elif filter_mode == "random":
        val_episode_ids = np.asarray([], dtype=np.int64)
        if score_path is not None:
            _, val_episode_ids, _ = _load_episode_cosine_scores(score_path, all_episode_ids)
        removed_episode_ids = _random_episode_ids(
            all_episode_ids,
            val_episode_ids,
            drop_percent=random_drop_percent,
            seed=config.seed,
        )
    elif filter_mode == "specified":
        if not specified_episode_ids:
            raise ValueError("--filter_episode_ids is required for specified filtering.")
        val_episode_ids = np.asarray([], dtype=np.int64)
        removed_episode_ids = _specified_episode_ids(specified_episode_ids, all_episode_ids)
    else:
        raise ValueError(f"Unknown filter_mode: {filter_mode}")

    if len(all_episode_ids) - len(removed_episode_ids) < min_episodes_after_filter:
        raise ValueError(
            f"Only {len(all_episode_ids) - len(removed_episode_ids)} episodes remain after filtering, "
            f"below min_episodes_after_filter={min_episodes_after_filter}."
        )

    removed_episode_set = {int(episode_id) for episode_id in removed_episode_ids.tolist()}
    kept_indices = []
    offset = 0
    for episode_id, episode_length in episode_rows:
        if episode_id not in removed_episode_set:
            kept_indices.extend(range(offset, offset + episode_length))
        offset += episode_length

    dataset = _data.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data.transform_dataset(dataset, data_config)
    if len(dataset) != offset:
        raise ValueError(f"Dataset length mismatch: metadata implies {offset} samples, but dataset has {len(dataset)}.")
    filtered_dataset = torch.utils.data.Subset(dataset, kept_indices)

    if torch.distributed.is_initialized():
        sampler = torch.utils.data.distributed.DistributedSampler(
            filtered_dataset,
            num_replicas=torch.distributed.get_world_size(),
            rank=torch.distributed.get_rank(),
            shuffle=True,
            drop_last=True,
        )
        local_batch_size = config.batch_size // torch.distributed.get_world_size()
    else:
        sampler = None
        local_batch_size = config.batch_size

    data_loader = _data.TorchDataLoader(
        filtered_dataset,
        local_batch_size=local_batch_size,
        sharding=None,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=config.num_workers,
        seed=config.seed,
        framework="pytorch",
    )
    _write_filter_report(
        config.checkpoint_dir,
        filter_method=filter_mode,
        filter_percent=(
            top_percent if filter_mode == "cosine" else random_drop_percent if filter_mode == "random" else None
        ),
        score_path=score_path,
        val_episode_ids=val_episode_ids,
        removed_episode_ids=removed_episode_ids,
        cosine_by_id=cosine_by_id,
    )
    if filter_mode == "cosine":
        print("Excluded lowest-cosine non-validation episode indices:", removed_episode_ids.tolist())
        logging.info(
            "Cosine episode filter: total=%d saved_val=%d removed=%d kept=%d samples=%d",
            len(all_episode_ids),
            len(val_episode_ids),
            len(removed_episode_ids),
            len(all_episode_ids) - len(removed_episode_ids),
            len(filtered_dataset),
        )
    elif filter_mode == "random":
        print("Randomly excluded non-validation episode indices:", removed_episode_ids.tolist())
        logging.info(
            "Random episode filter: total=%d removed=%d kept=%d samples=%d",
            len(all_episode_ids),
            len(removed_episode_ids),
            len(all_episode_ids) - len(removed_episode_ids),
            len(filtered_dataset),
        )
    else:
        print("Explicitly excluded episode indices:", removed_episode_ids.tolist())
        logging.info(
            "Explicit episode filter: total=%d removed=%d kept=%d samples=%d",
            len(all_episode_ids),
            len(removed_episode_ids),
            len(all_episode_ids) - len(removed_episode_ids),
            len(filtered_dataset),
        )
    return _data.DataLoaderImpl(data_config, data_loader), data_config


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--filter_mode",
        type=str,
        default="cosine",
        choices=("cosine", "random", "specified"),
    )
    parser.add_argument(
        "--episode_score_path",
        type=Path,
        default=None,
        help="Saved In-Run Shapley file containing episode cosine scores and validation IDs.",
    )
    parser.add_argument(
        "--top_cosine_percent",
        type=float,
        default=20.0,
        help="Remove this percentage of non-validation episodes, starting with the lowest average cosine score.",
    )
    parser.add_argument(
        "--random_drop_percent",
        type=float,
        default=10.0,
        help="Randomly remove this percentage of non-validation episodes when filter_mode=random.",
    )
    parser.add_argument(
        "--filter_episode_ids",
        type=_parse_episode_id_argument,
        action="append",
        default=[],
        metavar="EPISODE_IDS",
        help="Comma-separated episode IDs to remove in specified mode. May be repeated.",
    )
    parser.add_argument(
        "--min_episodes_after_filter",
        type=int,
        default=1,
        help="Fail if fewer than this many total episodes remain after filtering.",
    )
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return _config.cli(), args


def main():
    _base.init_logging()
    config, args = parse_args()
    specified_episode_ids = tuple(episode_id for group in args.filter_episode_ids for episode_id in group)

    def _patched_build_datasets(inner_config: _config.TrainConfig):
        return build_filtered_datasets(
            inner_config,
            filter_mode=args.filter_mode,
            score_path=args.episode_score_path,
            top_percent=args.top_cosine_percent,
            random_drop_percent=args.random_drop_percent,
            specified_episode_ids=specified_episode_ids,
            min_episodes_after_filter=args.min_episodes_after_filter,
        )

    _base.build_datasets = _patched_build_datasets
    _base.train_loop(config)


if __name__ == "__main__":
    main()
