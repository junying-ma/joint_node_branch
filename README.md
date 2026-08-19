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
benchmark outputs under `benchmark_results/`. The selected Set Cover and
Independent Set checkpoints and the audited validation/final JSON files are
explicitly tracked as release artifacts even though their parent directories
remain ignored.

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

Collect native full-strong labels under the same default SCIP separation
configuration used at evaluation time:

```bash
python scripts/collect_trajectories_strong.py \
  --problem setcover \
  --split train \
  --out-dir data/trajectories_strong/train/setcover \
  --time-limit 120 \
  --max-instances 15 \
  --max-transitions 50
```

Use `--disable-separation` only for a deliberate no-cuts ablation.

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

Run a benchmark on a selected problem and split. Omit `--model` for a native
SCIP candidate; provide it to evaluate a learned checkpoint. The script always
executes paired default/candidate solves.

```bash
python scripts/benchmark_clean.py \
  --problem facilities \
  --split valid \
  --candidate-node-selection bfs \
  --output benchmark_results/facilities_valid.json
```

The audited Set Cover configuration uses branch-only inference, alternates the
execution order within each pair, warms up the model outside timed solves, and
defers low-confidence decisions to SCIP:

```bash
python scripts/benchmark_clean.py \
  --problem setcover \
  --split test \
  --instance-offset 10 \
  --max-instances 10 \
  --n-seeds 2 \
  --time-limit 25 \
  --model trained_models/mixed/joint_il_tdjepa_strong_v2_cuda.pt \
  --learned-component branch \
  --branch-confidence-threshold 0.08 \
  --run-order alternate \
  --device cuda:0 \
  --output benchmark_results/final_v3_setcover_branch_conf008_offset10_10x2.json
```

The Independent Set release uses
`trained_models/indset/joint_strong_v3_nocuts_cuda.pt` with
`--learned-component branch`; Facilities uses `--candidate-node-selection bfs`
without a model. See [`RESULTS.md`](RESULTS.md) for all frozen configurations,
paired confidence intervals, raw output paths, and limitations.

All commands should be run from the repository root so that the `src` and
`scripts` packages resolve correctly.
