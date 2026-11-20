# Matched policy comparison

## Primary Push-T contrast

R+C and F+C receive the same saved predicted histories and optimized target chunks. Their matched-budget success difference measures the additional benefit of revising the generated cache. F, R and the matched-input DDIM policy use the same original episodes. The deployed policy uses no learned dynamics or solver. [Backbone, objective and sampling protocol](docs/POLICIES.md)

## Development experiments

Matched training and inference used H=16, K=4, M=8. Each entry is nominal successes over 12 paired resets per task at pipeline seed 17.

| condition | F | R | F+C | R+C | DP |
| --- | --- | --- | --- | --- | --- |
| single_route | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| pusht | 1/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| two_routes | 0/12 | 2/12 | 1/12 | 6/12 | 3/12 |

Only the two-route toy showed a sizable nominal R+C advantage in this pilot. No method switched committed side in these nominal runs. The success difference therefore offers limited evidence about route switching. Single-route R+C entered the goal disk on 12/12 runs, yet never met the speed limit inside it. No eligible original supervised decision lay within 0.20 m of the goal. Each anchor requires 16 future commands, so the final 15 observations cannot start a supervised chunk. [Stopping-speed and coverage audit](docs/TOY_STOPPING.md) · [Two-route policies and paired outcomes](artifacts/reports/pilot-63fcf6f1f574/two_routes/s17/report/figures/policy.png) · [Full development policy tables](artifacts/reports/pilot-63fcf6f1f574/POLICY_COMPARISON_REPORT.md)

On Push-T, all 12 disturbed episodes at M=8 were exposed for each method. F solved one nominal episode and DP solved one disturbed episode. Movement toward the goal was more common than reaching the native success criterion. Full indexed records include peak and terminal overlap, post-pulse progress, actual clipped commands, time to success, terminal reason and remaining observation budget. [Rollout records](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/evaluate/index.json)

## Was the teacher distilled?

The pilot accepted 79 distinct training corrections across 74 episodes. Each augmented student presented 19,200 synthetic targets in 76,800 post-warm decisions. On the 19 accepted validation audit cases, R+C missed the first four corrective commands by 55.18 native units RMS with a fixed sampled noise draw, weighting source episodes equally. Better teacher rejoining did not guarantee accurate student commands. [Commands and physical student branches](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/evaluate/student_audit/R+C.json)

The unchanged-expert-target R+E control used the same warm start, synthetic histories, cache, sampled training IDs and draw multiplicities. R+E and R+C both scored 0/12 nominal and 0/12 disturbed on the development resets. Their mean nominal final overlaps were 0.223 and 0.107 respectively. This pilot supplies no task-success advantage specific to optimizing the labels. [Fixed-cohort control and videos](artifacts/reports/policy-axis-unchanged-target-a44338f5df89/pusht/s17/report/index.html)

## Bounded horizon and inference experiments

| development arm | H | K | trained M | F | R | F+C | R+C | DP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short-H | 8 | 4 | 8 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| long-H | 32 | 4 | 8 | pending | pending | pending | pending | pending |
| short-K | 16 | 2 | 8 | pending | pending | pending | pending | pending |
| long-K | 16 | 8 | 8 | pending | pending | pending | pending | pending |
| two-evaluations | 16 | 4 | 2 | 0/12 | 0/12 | 0/12 | 0/12 | 1/12 |
| four-evaluations | 16 | 4 | 4 | pending | pending | pending | pending | pending |
| unchanged-target | 16 | 4 | 8 | 1/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| mixture | 16 | 4 | 8 | pending | pending | pending | pending | pending |

Changing H/K/M regenerates the relevant cache chains and teacher proposals. The primary pilot also contains inference-only comparisons at M=2 and 4 using the M=8-trained checkpoints. Training and rollout resources, per-seed numbers, error bars conditional on each trained pipeline, and all saved label IDs are linked in the detailed records. [Resolved pilot-axis manifests](artifacts/manifests/policy-axes-92cc9aec3c26/suite.json) · [Full development policy tables](artifacts/reports/pilot-63fcf6f1f574/POLICY_COMPARISON_REPORT.md) · [Machine-readable job inventory](artifacts/reports/run-ledger.json)

[Deferred confirmation conditions, reasons, seeds and job configurations](artifacts/reports/deferred.json)
