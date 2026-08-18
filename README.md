# Joint Node–Branch TD-JEPA for MILP Branch-and-Bound

This repository contains research code for jointly learning node selection and
branching-variable selection in MILP branch-and-bound using SCIP, PySCIPOpt,
and PyTorch. The research notes and current design plan are in [`idea.md`](idea.md).

## Environment

The project uses Python 3.10+ and requires PyTorch, NumPy, SciPy, PySCIPOpt,
Ecole, and the packages listed in [`requirements.txt`](requirements.txt).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with the local CUDA
runtime before running the training commands. Use `--device cpu` when CUDA is
not available.

## Data and generated artifacts

The benchmark instances under `data/instances/` are part of the project data
and are tracked by Git. The following directories are test-only and generated
at runtime, so they are intentionally ignored:

- `data/instances/plugin_test/`
- `data/instances/setcover_test/`

Trajectory datasets, model checkpoints, benchmark outputs, Python caches, and
other generated files are also ignored. In particular, generated trajectories
belong under `data/trajectories*/`, checkpoints under `trained_models/`, and
benchmark outputs under `benchmark_results/`.

## Tests

Run the test suite from the repository root:

```bash
python -m pytest -q
```

Some integration tests require a working PySCIPOpt/SCIP installation and may
create the ignored test-instance directories listed above.

## Trajectory collection

The scripts read instances from `data/instances/<problem>/<split>` where
`<problem>` is `setcover`, `facilities`, or `indset`, and `<split>` is usually
`train`, `valid`, or `test`.

Example lightweight trajectory collection:

```bash
python scripts/collect_lightweight_trajectories.py \
  --problem setcover \
  --split train \
  --out-dir data/trajectories_lightweight/setcover_train
```

Example IL-labeled trajectory collection:

```bash
python scripts/collect_trajectories_il.py \
  --problem setcover \
  --split train \
  --out-dir data/trajectories_il/setcover \
  --time-limit 120 \
  --max-instances 15 \
  --max-transitions 300
```

## Training

Train an imitation-learning warm-start checkpoint from IL trajectories:

```bash
python scripts/train_il_warmstart.py \
  --trajectory-dir data/trajectories_il/setcover \
  --output trained_models/il_warmstart.pt \
  --device cuda:0
```

Train the joint TD-JEPA model from lightweight trajectories:

```bash
python scripts/train_joint_td_jepa.py \
  --trajectory-dir data/trajectories_lightweight/setcover_train \
  --output-dir trained_models/joint \
  --device cuda:0
```

Continue from an IL warm-start checkpoint:

```bash
python scripts/train_joint_il_tdjepa.py \
  --il-checkpoint trained_models/il_warmstart.pt \
  --trajectory-dir data/trajectories_il/setcover \
  --output trained_models/joint_il_tdjepa.pt \
  --device cuda:0
```

## Evaluation

Run a benchmark on a selected problem and split. Omit `--model` for the
default SCIP baseline; provide it to evaluate a learned checkpoint.

```bash
python scripts/benchmark_clean.py \
  --problem setcover \
  --split valid \
  --device cpu \
  --output benchmark_results/setcover_valid.json
```

All commands should be run from the repository root so that the `src` and
`scripts` packages resolve correctly.
