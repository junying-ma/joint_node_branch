# Audited solver result

This document records the first project configuration that outperformed the
standard SCIP configuration under a counterbalanced, held-out evaluation. The
raw JSON outputs and evaluated checkpoint are tracked alongside the code.

## Selected configuration

- Problem family: Set Cover, 500 rows, 1000 columns, density 0.05.
- Checkpoint: `trained_models/mixed/joint_il_tdjepa_strong_v2_cuda.pt`.
- Deployment: learned branching only; standard SCIP node selection.
- Confidence policy: use the learned branch choice at softmax confidence
  greater than or equal to 0.08; otherwise defer to SCIP.
- Threshold selection: ten validation instances, one solver seed each.
- Final holdout: test instances 10--19, which were not used for training,
  checkpoint selection, or confidence-threshold selection; two solver seeds.
- Pairing: identical instance and permutation seed, with alternating
  default-first and learned-first execution order.
- Time limit: 25 seconds for each solve. Model warm-up is outside timed solves.

The original direct checkpoint was first inspected on test instances 0--9.
Those instances are therefore excluded from the final holdout reported below.

## Results

| Split | Pairs | Solved (SCIP / learned) | SCIP shifted gmean | Learned shifted gmean | Learned wins |
|---|---:|---:|---:|---:|---:|
| Validation | 10 | 10 / 10 | 6.83 s | 6.24 s | 10 / 10 |
| Final holdout | 20 | 16 / 16 | 7.98 s | 7.54 s | 15 / 20 |

For the 16 final-holdout pairs solved by both methods, the geometric mean of
the learned/default wall-time ratio is **0.929**, with a 95% paired bootstrap
confidence interval of **[0.890, 0.971]**. This corresponds to an estimated
7.1% time reduction on solved pairs. Across all holdout pairs, mean final gap
improved from 0.0166 to 0.0154. Learned inference used about 3.7% of total wall
time.

Raw outputs:

- `benchmark_results/valid_v2_setcover_direct_conf008_10x1.json`
- `benchmark_results/final_holdout_v2_setcover_direct_conf008_10x2.json`

## Ablation and limitations

An experimental successor-feature policy trained from the same 373 training
transitions did not transfer to the solver: on two Set Cover validation
instances it timed out in both cases, while standard SCIP solved both in about
5.6 seconds on average. Its checkpoint is not released as the selected model.

The selected direct policy increases the average number of processed nodes
(138 to 175 on the final holdout) while reducing wall time and average final
gap. It should therefore be described as a Set Cover runtime improvement, not
as a universal tree-size improvement. Facilities and Independent Set do not
yet have equally strong held-out evidence, so no cross-family superiority is
claimed.

The next model iteration should collect more native full-strong trajectories
with cuts enabled, train per-family as well as mixed checkpoints, and repeat
this protocol without consulting the final holdout during model selection.
