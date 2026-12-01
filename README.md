# RoboDrop

RoboDrop scores robot demonstrations by how well their training gradients align
with those of task-matched validation examples. It uses a short training run to
rank whole episodes, then fine-tunes a fresh policy on the retained data. This
repository contains the PyTorch implementation for the controlled LIBERO
experiments. [Paper][paper] · [openpi][openpi]

## Downloads

| Release | What you get |
| --- | --- |
| [LIBERO-10 corrupted dataset on ModelScope][dataset] | The noisy demonstrations used as input to RoboDrop. |
| [LIBERO-10 RoboDrop checkpoint on ModelScope][checkpoint] | A π0.5 policy fine-tuned on the data retained by RoboDrop. |

## Setup

RoboDrop uses π0.5 as the base model for data curation on LIBERO. Follow the
[openpi setup instructions][openpi] to install the environment, download the
base checkpoint, and convert it from JAX to PyTorch.

## Generate corrupted data

If you use the released LIBERO-10 dataset, download and extract it, then
continue to the next section. [ModelScope dataset][dataset]

To generate the corrupted data yourself, start with the
[original LIBERO RLDS dataset][rlds].

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --group libero-data

suite=libero_10
noise=temporal
raw_data=/path/to/modified_libero_rlds
uv run --no-sync examples/libero/convert_libero_noise_dataset.py \
  --data-dir "$raw_data" --output-root data \
  --config "examples/libero/noise_configs/${suite}_${noise}.json"
```

The supplied JSON configs corrupt about **10%** of the episodes in each task.
For a **20%** corruption rate, copy the relevant config, set
`episode_fraction_per_task` to `0.2`, give it a distinct `output_repo_id`, and pass
the new file to `--config`. The converter records the corrupted episode IDs in
`noise_manifest.jsonl` in the output directory.

## Score episodes

The example below uses LIBERO-10 with temporal corruption. Set `dataset` to
the root of your downloaded or generated LeRobot dataset, which should contain
the `meta/` and `data/` directories.

```bash
noise=temporal
config=pi05_libero_10
dataset="$PWD/data/libero_10_${noise}"
assets="$PWD/assets/$noise"

uv run --no-sync scripts/compute_norm_stats.py --config-name "$config" \
  --dataset-root "$dataset" --assets-base-dir "$assets"

common=(--data.repo-id "$dataset" --assets-base-dir "$assets" --no-wandb-enabled)
```

LIBERO-10 holds out 20 validation episodes by default. For a custom dataset,
set `VALIDATION_EPISODES` in the scoring script to the IDs of clean episodes.

Run one warm-up epoch. RoboDrop refreshes the validation gradients every 200
steps and compresses gradients into 4096-dimensional CountSketch vectors. It
compares each training frame with the 10 most visually similar validation
frames from the same task. This command uses four GPUs with a global batch
size of 32. [Online scoring script](scripts/train_pytorch_inrun_shapley_episode_sketch_libero.py)

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 \
  scripts/train_pytorch_inrun_shapley_episode_sketch_libero.py \
  --stop_after_one_epoch --shapley_similarity_top_k 10 \
  "$config" --exp-name "${noise}_warmup" "${common[@]}"

score_dir="checkpoints/$config/${noise}_warmup"
scores=$(find "$score_dir" -maxdepth 1 -name 'inrun_shapley_scores_episode_step_*.pt' \
  | sort -V | tail -n 1)
```

The `episode_avg_cosine_scores` field in the final score file contains the mean
gradient cosine similarity for each episode. Higher scores indicate better
alignment with the validation data.

## Filter and fine-tune

Drop the lowest-scoring 10% of candidate episodes, then fine-tune a fresh
π0.5-Base policy for 30,000 steps on the retained data and the validation
episodes. The run records the removed episode IDs in
`filtered_train_episodes.txt` in the experiment directory.

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 \
  scripts/train_pytorch_filter.py \
  --filter_mode cosine --episode_score_path "$scores" --top_cosine_percent 10 \
  "$config" --exp-name "${noise}_robodrop" "${common[@]}"
```

<details>
<summary>Unfiltered and random-removal controls</summary>

Use the same dataset, normalization statistics, and base weights for both
controls. The random control drops 10% of episodes from the same candidate pool.

```bash
# Unfiltered
uv run --no-sync torchrun --standalone --nproc-per-node=4 scripts/train_pytorch.py \
  "$config" --exp-name "${noise}_unfiltered" "${common[@]}"

# Random removal
uv run --no-sync torchrun --standalone --nproc-per-node=4 scripts/train_pytorch_filter.py \
  --filter_mode random --episode_score_path "$scores" --random_drop_percent 10 \
  "$config" --exp-name "${noise}_random" "${common[@]}"
```

</details>

## Evaluate the policy

You can evaluate the released policy or the final checkpoint from your own
run. Follow the evaluation instructions to start the policy server and MuJoCo
client. Use `pi05_libero_10` as the policy config and `libero_10` as the task
suite. [ModelScope checkpoint][checkpoint] · [LIBERO evaluation instructions](examples/libero/README.md)

[paper]: https://arxiv.org/abs/2609.10021
[openpi]: https://github.com/Physical-Intelligence/openpi
[dataset]: https://www.modelscope.cn/datasets/xrz121/libero_corruption_robodrop
[checkpoint]: https://www.modelscope.cn/models/xrz121/libero_corruption_robodrop_train_after_filter
[rlds]: https://huggingface.co/datasets/openvla/modified_libero_rlds
