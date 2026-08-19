# Audited solver results

This document records the first validation-selected project configuration that
outperformed standard SCIP on all three generated problem families. Raw JSON
outputs and the two deployed learned checkpoints are tracked with the code.

## Frozen configurations

| Family | Candidate configuration | Selection split | Final test |
|---|---|---|---|
| Set Cover | Mixed TD-JEPA branch policy, confidence threshold 0.08, standard node selection | 10 validation instances × 1 seed | Test instances 10--19 × 2 seeds, 25 s |
| Facilities | Native SCIP best-first (`bfs`) node selector | 10 validation instances × 1 seed | Test instances 0--9 × 2 seeds, 20 s |
| Independent Set | Family-specific TD-JEPA branch policy, no confidence fallback | 10 validation instances × 1 seed | Test instances 0--9 × 2 seeds, 20 s |

Every comparison uses the same instance and permutation seed within a pair,
alternates default-first and candidate-first execution, and warms the model up
before timed solves. Learned runs include per-instance feature extraction and
inference in wall-clock time. Default SCIP parameters, including separation,
remain enabled at deployment. The Facilities result is explicitly a
validation-selected native solver preset, not a learned-policy gain.

## Validation results

| Family | Pairs | Solved (SCIP / candidate) | Primary paired ratio (95% CI) | Candidate outcomes |
|---|---:|---:|---:|---:|
| Set Cover | 10 | 10 / 10 | time 0.912 [0.876, 0.944] | 9 W / 1 L / 0 T |
| Facilities | 10 | 10 / 10 | time 0.965 [0.908, 1.007] | 6 W / 4 L / 0 T |
| Independent Set | 10 | 0 / 0 | gap 0.869 [0.786, 0.953] | 9 W / 1 L / 0 T |

Validation was used only to choose the frozen configurations above. The
Facilities interval crosses 1 on ten validation pairs, so its test result is
especially important.

## Final test results

| Family | Pairs | Solved (SCIP / candidate) | SCIP / candidate aggregate | Primary paired ratio (95% CI) | Candidate outcomes |
|---|---:|---:|---:|---:|---:|
| Set Cover | 20 | 16 / 16 | shifted-gmean 7.98 / 7.49 s | solved time 0.921 [0.886, 0.959], n=16 | 15 W / 5 L / 0 T |
| Facilities | 20 | 6 / 7 | mean gap 0.0087 / 0.0069 | solved time 0.991 [0.984, 0.998], n=6 | 14 W / 3 L / 3 T |
| Independent Set | 20 | 0 / 0 | mean gap 0.1977 / 0.1677 | gap 0.847 [0.793, 0.898], n=20 | 19 W / 1 L / 0 T |

Ratios are candidate/default paired geometric means, so values below 1 favor
the candidate. Pair outcomes compare solve status first, then wall time when
both solve, or final gap when both reach the time limit. On jointly timed-out
Facilities pairs, the gap ratio is 0.884 [0.668, 1.161], n=13; the stronger
result there is one additional solve and 14/20 paired wins.

## Released artifacts

Checkpoints:

- `trained_models/mixed/joint_il_tdjepa_strong_v2_cuda.pt`
- `trained_models/indset/joint_strong_v3_nocuts_cuda.pt`

Validation outputs:

- `benchmark_results/valid_v3_setcover_legacy_model_current_features_10x1.json`
- `benchmark_results/valid_v3_facilities_native_bfs_10x1.json`
- `benchmark_results/tune_v3_indset_joint_branch_5x1.json`
- `benchmark_results/validate_v3_indset_joint_branch_offset5_5x1.json`

Final outputs:

- `benchmark_results/final_v3_setcover_branch_conf008_offset10_10x2.json`
- `benchmark_results/final_v3_facilities_native_bfs_10x2.json`
- `benchmark_results/final_v3_indset_joint_branch_10x2.json`

## What changed

- Node lower-bound and estimate features now use frontier-relative scaling,
  which raised Facilities best-bound imitation accuracy from 35.5% to 91.9%.
- The strong-trajectory collector supports estimate or best-bound node labels
  and records the selected expert rule.
- Checkpoint selection can target the node head, branch head, or their sum.
- Node and branch policies support independent skip rates with native fallback.
- The benchmark supports native candidate node selectors, counterbalanced
  pairs, confidence fallback, and paired bootstrap intervals for both time and
  final gap.
- The Independent Set policy was trained on a deliberate no-cuts data
  ablation because score-all full strong branching with cuts was prohibitively
  slow; deployment and all reported comparisons use standard SCIP cuts.

## Limitations

These results apply to the repository's generated instance distributions and
the stated time limits. They do not establish superiority on arbitrary MILPs.
Set Cover reduces wall time despite often processing more nodes; Independent
Set improves bound/gap progress while processing more LP iterations; and the
Facilities release candidate is a native SCIP preset selected by validation.
Larger independent instance suites and external MILP benchmarks are the next
evidence step.
