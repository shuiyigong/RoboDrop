# LIBERO rollouts

The evaluation client runs MuJoCo in a separate environment and connects to
the openpi policy server. Use the released checkpoint or a checkpoint from
your own run, and initialize the LIBERO submodule from the repository root.
[Download and training instructions](../../README.md)

## Docker

Set the experiment variables and use a checkpoint path relative to the
repository root. The example evaluates the final LIBERO-10 temporal
RoboDrop checkpoint.

```bash
suite=libero_10
noise=temporal
method=robodrop
config="pi05_${suite}"
checkpoint="checkpoints/$config/${noise}_${method}/30000"

SERVER_ARGS="policy:checkpoint --policy.config $config --policy.dir $checkpoint" \
CLIENT_ARGS="--args.task-suite-name $suite --args.noise $noise --args.filter $method --args.video-out-path data/eval/${suite}_${noise}_${method}" \
  docker compose -f examples/libero/compose.yml up --build
```

## Local environments

Start the policy server in the training environment.

```bash
uv run --no-sync scripts/serve_policy.py policy:checkpoint \
  --policy.config "$config" --policy.dir "$checkpoint"
```

In a second terminal at the repository root, set the same `suite`, `noise`,
and `method` variables. Create the client environment and run the rollout.

```bash
uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate
uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
uv pip install -e packages/openpi-client -e third_party/libero
MUJOCO_GL=egl python examples/libero/main.py \
  --args.task-suite-name "$suite" --args.noise "$noise" --args.filter "$method" \
  --args.video-out-path "data/eval/${suite}_${noise}_${method}"
```

The output directory contains rollout videos, per-task success rates, and the
suite's overall success rate. The `noise` and `filter` flags label the output.
