"""Convert raw LIBERO TFDS data to LeRobot with action or temporal corruption."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow_datasets as tfds
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


NOISE_TYPES = {"action", "temporal"}


@dataclass(frozen=True)
class NoiseConfig:
    dataset_name: str
    output_repo_id: str
    noise_type: str
    episode_fraction_per_task: float
    seed: int
    action_std_multiplier: float = 0.25
    temporal_offset: int = 3
    temporal_segment_fraction: float = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="TFDS parent directory or the dataset directory itself.",
    )
    parser.add_argument("--output-root", type=Path, required=True, help="Directory that will contain output LeRobot datasets.")
    parser.add_argument("--config", type=Path, action="append", required=True, help="Noise JSON config; pass once per output dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Delete an existing output dataset before writing it.")
    parser.add_argument("--dry-run", action="store_true", help="Only write selection manifests; do not convert data.")
    return parser.parse_args()


def load_config(path: Path) -> NoiseConfig:
    with path.open() as f:
        raw = json.load(f)

    config = NoiseConfig(
        dataset_name=str(raw["dataset_name"]),
        output_repo_id=str(raw["output_repo_id"]),
        noise_type=str(raw["noise_type"]),
        episode_fraction_per_task=float(raw.get("episode_fraction_per_task", 0.1)),
        seed=int(raw.get("seed", 0)),
        action_std_multiplier=float(raw.get("action_std_multiplier", 0.25)),
        temporal_offset=int(raw.get("temporal_offset", 3)),
        temporal_segment_fraction=float(raw.get("temporal_segment_fraction", 1.0)),
    )
    if config.noise_type not in NOISE_TYPES:
        raise ValueError(f"{path}: noise_type must be one of {sorted(NOISE_TYPES)}, got {config.noise_type!r}.")
    if not 0.0 < config.episode_fraction_per_task <= 1.0:
        raise ValueError(f"{path}: episode_fraction_per_task must be in (0, 1].")
    if config.action_std_multiplier < 0.0:
        raise ValueError(f"{path}: action_std_multiplier must be non-negative.")
    if config.temporal_offset <= 0:
        raise ValueError(f"{path}: temporal_offset must be positive.")
    if not 0.0 < config.temporal_segment_fraction <= 1.0:
        raise ValueError(f"{path}: temporal_segment_fraction must be in (0, 1].")
    return config


def resolve_tfds_data_dir(data_dir: Path, dataset_name: str) -> Path:
    """Accept either the TFDS parent or the dataset directory supplied by the user."""
    data_dir = data_dir.expanduser().resolve()
    if (data_dir / dataset_name / "1.0.0").exists():
        return data_dir
    if data_dir.name == dataset_name and (data_dir / "1.0.0").exists():
        return data_dir.parent
    raise FileNotFoundError(
        f"Cannot find TFDS data for {dataset_name!r} under {data_dir}. Expected either "
        f"{data_dir / dataset_name / '1.0.0'} or {data_dir / '1.0.0'}."
    )


def load_raw_dataset(dataset_name: str, data_dir: Path):
    builder = tfds.builder_from_directory(str(data_dir / dataset_name / "1.0.0"))
    return builder.as_dataset(split="train", shuffle_files=False)


def iter_raw_episodes(raw_dataset):
    """Yield TFDS episodes with their nested step dataset converted to NumPy."""
    for episode in raw_dataset:
        yield {**episode, "steps": list(episode["steps"].as_numpy_iterator())}


def decode_task(step: dict[str, Any]) -> str:
    task = step["language_instruction"]
    return task.decode("utf-8") if isinstance(task, bytes) else str(task)


def read_episodes(raw_dataset) -> list[dict[str, Any]]:
    """Read small episode metadata only; frames remain in TFDS until conversion."""
    episodes = []
    for episode_index, episode in enumerate(iter_raw_episodes(raw_dataset)):
        steps = episode["steps"]
        if not steps:
            raise ValueError(f"Encountered empty episode {episode_index}.")
        task = decode_task(steps[0])
        if any(decode_task(step) != task for step in steps[1:]):
            raise ValueError(f"Episode {episode_index} contains more than one task instruction.")
        episodes.append({"episode_index": episode_index, "task": task, "length": len(steps)})
    return episodes


def select_corrupted_episodes(episodes: list[dict[str, Any]], config: NoiseConfig) -> set[int]:
    episodes_by_task: dict[str, list[int]] = defaultdict(list)
    for episode in episodes:
        episodes_by_task[str(episode["task"])].append(int(episode["episode_index"]))

    selected: set[int] = set()
    for task_position, task in enumerate(sorted(episodes_by_task)):
        episode_ids = episodes_by_task[task]
        count = max(1, int(math.floor(len(episode_ids) * config.episode_fraction_per_task + 0.5)))
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, task_position]))
        selected.update(int(index) for index in rng.choice(episode_ids, size=count, replace=False).tolist())
    return selected


def episode_rng(config: NoiseConfig, episode_index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([config.seed, int(episode_index), 20260720]))


def choose_segment(length: int, fraction: float, rng: np.random.Generator) -> tuple[int, int]:
    segment_length = min(length, max(1, int(math.floor(length * fraction + 0.5))))
    start = int(rng.integers(0, length - segment_length + 1))
    return start, start + segment_length


def action_statistics_by_task(raw_dataset) -> dict[str, np.ndarray]:
    sums: dict[str, np.ndarray] = {}
    squared_sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)
    for episode in iter_raw_episodes(raw_dataset):
        steps = episode["steps"]
        if not steps:
            continue
        task = decode_task(steps[0])
        actions = np.stack([np.asarray(step["action"], dtype=np.float64) for step in steps])
        sums[task] = sums.get(task, np.zeros(actions.shape[1], dtype=np.float64)) + actions.sum(axis=0)
        squared_sums[task] = squared_sums.get(task, np.zeros(actions.shape[1], dtype=np.float64)) + np.square(actions).sum(axis=0)
        counts[task] += len(actions)
    return {
        task: np.sqrt(np.maximum(squared_sums[task] / counts[task] - np.square(sums[task] / counts[task]), 0.0)).astype(np.float32)
        for task in sums
    }


def corrupt_actions(actions: np.ndarray, std: np.ndarray, config: NoiseConfig, rng: np.random.Generator) -> np.ndarray:
    noisy_actions = actions.copy()
    # LIBERO's last action dimension is the gripper. Perturb only continuous dimensions,
    # then corrupt gripper labels by permuting values within this episode.
    noisy_actions[:, :-1] += rng.normal(
        loc=0.0,
        scale=config.action_std_multiplier * std[:-1],
        size=noisy_actions[:, :-1].shape,
    ).astype(np.float32)
    noisy_actions[:, -1] = noisy_actions[rng.permutation(len(noisy_actions)), -1]
    return noisy_actions


def corrupt_temporal_actions(actions: np.ndarray, config: NoiseConfig, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, int]]:
    corrupted_actions = actions.copy()
    start, end = choose_segment(len(actions), config.temporal_segment_fraction, rng)
    offset = config.temporal_offset if rng.integers(0, 2) else -config.temporal_offset
    source_indices = np.clip(np.arange(start, end) + offset, 0, len(actions) - 1)
    corrupted_actions[start:end] = actions[source_indices]
    return corrupted_actions, {"segment_start": start, "segment_end": end, "offset": int(offset)}


def make_manifest(
    episodes: list[dict[str, Any]],
    selected_episode_ids: set[int],
    config: NoiseConfig,
) -> list[dict[str, Any]]:
    manifest = []
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        if episode_index not in selected_episode_ids:
            continue
        rng = episode_rng(config, episode_index)
        record = {**episode, "noise_type": config.noise_type}
        if config.noise_type == "temporal":
            _, metadata = corrupt_temporal_actions(np.empty((int(episode["length"]), 1), dtype=np.float32), config, rng)
            record.update(metadata)
        manifest.append(record)
    return manifest


def save_manifest(output_path: Path, config: NoiseConfig, manifest: list[dict[str, Any]]) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "noise_config.json").write_text(json.dumps(config.__dict__, indent=2) + "\n")
    with (output_path / "noise_manifest.jsonl").open("w") as f:
        for record in manifest:
            f.write(json.dumps(record) + "\n")


def convert(config: NoiseConfig, *, data_dir: Path, output_root: Path, overwrite: bool, dry_run: bool) -> None:
    tfds_data_dir = resolve_tfds_data_dir(data_dir, config.dataset_name)
    raw_dataset = load_raw_dataset(config.dataset_name, tfds_data_dir)
    episodes = read_episodes(raw_dataset)
    selected_episode_ids = select_corrupted_episodes(episodes, config)
    manifest = make_manifest(episodes, selected_episode_ids, config)
    output_path = output_root.expanduser().resolve() / config.output_repo_id

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output dataset already exists: {output_path}. Pass --overwrite to replace it.")
        shutil.rmtree(output_path)
    if dry_run:
        save_manifest(output_path, config, manifest)
        print(f"Dry run selected {len(manifest)}/{len(episodes)} episodes: {output_path / 'noise_manifest.jsonl'}")
        return

    action_stds = action_statistics_by_task(load_raw_dataset(config.dataset_name, tfds_data_dir)) if config.noise_type == "action" else {}
    manifest_by_episode = {int(record["episode_index"]): record for record in manifest}
    dataset = LeRobotDataset.create(
        repo_id=config.output_repo_id,
        root=output_path,
        robot_type="panda",
        fps=10,
        features={
            "image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=10,
        image_writer_processes=5,
        use_videos=False,
    )

    for episode_index, episode in enumerate(iter_raw_episodes(load_raw_dataset(config.dataset_name, tfds_data_dir))):
        steps = episode["steps"]
        task = decode_task(steps[0])
        actions = np.stack([np.asarray(step["action"], dtype=np.float32) for step in steps])
        corruption = manifest_by_episode.get(episode_index)
        if corruption is not None:
            rng = episode_rng(config, episode_index)
            if config.noise_type == "action":
                actions = corrupt_actions(actions, action_stds[task], config, rng)
            elif config.noise_type == "temporal":
                actions, metadata = corrupt_temporal_actions(actions, config, rng)
                if metadata != {key: corruption[key] for key in metadata}:
                    raise RuntimeError(f"Temporal corruption is not reproducible for episode {episode_index}.")

        for frame_index, step in enumerate(steps):
            image = np.asarray(step["observation"]["image"])
            wrist_image = np.asarray(step["observation"]["wrist_image"])
            dataset.add_frame(
                {
                    "image": image,
                    "wrist_image": wrist_image,
                    "state": np.asarray(step["observation"]["state"], dtype=np.float32),
                    "actions": actions[frame_index],
                    "task": task,
                }
            )
        dataset.save_episode()
        print(f"Converted episode {episode_index + 1}/{len(episodes)}", end="\r", flush=True)
    print()
    save_manifest(output_path, config, manifest)
    print(f"Wrote {config.output_repo_id}: {len(manifest)}/{len(episodes)} corrupted episodes at {output_path}")


def main() -> None:
    args = parse_args()
    for config_path in args.config:
        convert(load_config(config_path), data_dir=args.data_dir, output_root=args.output_root, overwrite=args.overwrite, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
