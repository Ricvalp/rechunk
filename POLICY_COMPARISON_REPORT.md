# Matched policy comparison

## Primary Push-T contrast

R+C and F+C receive the same saved predicted histories and optimized target chunks. Their matched-budget success difference measures the additional benefit of revising the generated cache. F, R and the matched-input DDIM policy use the same original episodes. The deployed policy uses no learned dynamics or solver. [Backbone, objective and sampling protocol](docs/POLICIES.md)

| pipeline seed | pulse | F | R | F+C | R+C | DP | R+C − F+C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 17 | 0 | 13/50 | 4/50 | 17/50 | 10/50 | 20/50 | -0.14 |
| 17 | 10 | 10/50 | 5/50 | 15/50 | 5/50 | 13/50 | -0.2 |
| 43 | 0 | 16/50 | 4/50 | 14/50 | 2/50 | 13/50 | -0.24 |
| 43 | 10 | 21/50 | 3/50 | 13/50 | 5/50 | 18/50 | -0.16 |
| 89 | 0 | 15/50 | 9/50 | 13/50 | 7/50 | 16/50 | -0.12 |
| 89 | 10 | 19/50 | 8/50 | 10/50 | 7/50 | 15/50 | -0.06 |

The mean nominal R+C minus F+C success difference over 3 trained pipelines was -16.7 percentage points, spanning -24.0 to -12.0 points across seeds. Each fitted method was evaluated on the same 50 final initializations at each seed. The table preserves between-seed variability. [All per-seed contrasts, paired intervals, exposure and recovery](artifacts/reports/confirmation-cbc1f1218048/POLICY_COMPARISON_REPORT.md)

The table isolates the effect of adding corrective examples to each policy and the effect of revising with demonstration-only supervision. Entries are differences in nominal success, in percentage points.

| contrast | seed 17 | seed 43 | seed 89 | seed mean |
| --- | --- | --- | --- | --- |
| R+C minus R | +12.0 | -4.0 | -4.0 | +1.3 |
| F+C minus F | +8.0 | -4.0 | -4.0 | +0.0 |
| R minus F | -18.0 | -24.0 | -12.0 | -18.0 |

[Paired differences and per-seed uncertainty](artifacts/reports/confirmation-cbc1f1218048/paired-seed-effects.png) · [Exported contrasts and disturbance recovery measurements](artifacts/reports/confirmation-cbc1f1218048/paired-seed-effects.json)

The first listed final reset (97000, training seed 17) is shown on a shared physical clock for all five policies. The clips overlay planned and issued actions and retain each terminal frame. [Nominal rollout](artifacts/reports/confirmation-cbc1f1218048/pusht/s17/report/policies-s97000-pulse0.mp4) · [Four-command disturbance](artifacts/reports/confirmation-cbc1f1218048/pusht/s17/report/policies-s97000-pulse10.mp4)

## Four-command disturbance and observed recovery

| seed | method | exposed / N | full pulse | recovered | post-pulse failures | median seconds to success among recovered |
| --- | --- | --- | --- | --- | --- | --- |
| 17 | F+C | 50/50 | 50 | 15 | 35 timeout | 20.2 |
| 17 | R+C | 50/50 | 50 | 5 | 45 timeout | 18.3 |
| 43 | F+C | 50/50 | 50 | 13 | 37 timeout | 14.5 |
| 43 | R+C | 50/50 | 50 | 5 | 45 timeout | 18.1 |
| 89 | F+C | 50/50 | 50 | 10 | 40 timeout | 23.65 |
| 89 | R+C | 50/50 | 50 | 7 | 43 timeout | 19.6 |

Recovery time runs from the end of the four-command pulse to native success. Timeouts remain in the failure column. The per-rollout index records the remaining command budget and progress for each exposed episode.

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

On the frozen model-accepted physical cases, each student received the teacher's predicted decision history. The first four commands of one fixed policy sample were compared with the teacher and then physically executed. Command RMSE uses native Push-T units. Negative physical gain means the student rejoined the reference less closely than the unchanged expert continuation. Means weight the contributing source episodes equally.

| seed | student records | cases | episodes | teacher command RMSE | student physical ΔG |
| --- | --- | --- | --- | --- | --- |
| 17 | [F+C](artifacts/final_policy_tests/confirmation-cbc1f1218048/pusht/s17/evaluate/student_audit/F+C.json) | 32 | 11 | 60.81 | -0.1328 |
| 17 | [R+C](artifacts/final_policy_tests/confirmation-cbc1f1218048/pusht/s17/evaluate/student_audit/R+C.json) | 32 | 11 | 60.71 | -0.1292 |
| 43 | [F+C](artifacts/final_policy_tests/confirmation-cbc1f1218048/pusht/s43/evaluate/student_audit/F+C.json) | 29 | 11 | 47.72 | -0.08357 |
| 43 | [R+C](artifacts/final_policy_tests/confirmation-cbc1f1218048/pusht/s43/evaluate/student_audit/R+C.json) | 29 | 11 | 50.34 | -0.0889 |
| 89 | [F+C](artifacts/final_policy_tests/confirmation-cbc1f1218048/pusht/s89/evaluate/student_audit/F+C.json) | 26 | 10 | 62.39 | -0.1345 |
| 89 | [R+C](artifacts/final_policy_tests/confirmation-cbc1f1218048/pusht/s89/evaluate/student_audit/R+C.json) | 26 | 10 | 66.01 | -0.149 |

## Bounded horizon and inference experiments

| development arm | H | K | trained M | F | R | F+C | R+C | DP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short-H | 8 | 4 | 8 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| long-H | 32 | 4 | 8 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| short-K | 16 | 2 | 8 | 0/12 | 0/12 | 0/12 | 0/12 | 2/12 |
| long-K | 16 | 8 | 8 | 0/12 | 0/12 | 0/12 | 0/12 | 1/12 |
| two-evaluations | 16 | 4 | 2 | 0/12 | 0/12 | 0/12 | 0/12 | 1/12 |
| four-evaluations | 16 | 4 | 4 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |

Changing H/K/M regenerates the relevant cache chains and teacher proposals. The primary pilot also contains inference-only comparisons at M=2 and 4 using the M=8-trained checkpoints. Training and rollout resources, per-seed numbers, error bars conditional on each trained pipeline, and all saved label IDs are linked in the detailed records. [Resolved pilot-axis manifests](artifacts/manifests/policy-axes-92cc9aec3c26/suite.json) · [H, K and M curves with all paired comparisons](artifacts/reports/policy-axes-92cc9aec3c26/index.html) · [Full development policy tables](artifacts/reports/pilot-63fcf6f1f574/POLICY_COMPARISON_REPORT.md) · [Machine-readable job inventory](artifacts/reports/run-ledger.json)

## Synthetic sampling fraction

The mixture study reused the primary pilot's 79 accepted labels and the same total number of post-warm targets. The table gives actual synthetic presentations and paired Push-T outcomes at M=8 for seed 17. [Mixture curves, checkpoints and label provenance](artifacts/reports/policy-axes-92cc9aec3c26/index.html)

| synthetic fraction | student | synthetic presentations | pulse | successes / resets | mean terminal overlap |
| --- | --- | --- | --- | --- | --- |
| 10% | F+C | 7680 | 0 | 2/12 | 0.4947 |
| 10% | F+C | 7680 | 10 | 1/12 | 0.4613 |
| 10% | R+C | 7680 | 0 | 0/12 | 0.1812 |
| 10% | R+C | 7680 | 10 | 0/12 | 0.1097 |
| 25% | F+C | 19200 | 0 | 0/12 | 0.3114 |
| 25% | F+C | 19200 | 10 | 0/12 | 0.4347 |
| 25% | R+C | 19200 | 0 | 0/12 | 0.1069 |
| 25% | R+C | 19200 | 10 | 0/12 | 0.1931 |
| 50% | F+C | 38400 | 0 | 1/12 | 0.3821 |
| 50% | F+C | 38400 | 10 | 1/12 | 0.4162 |
| 50% | R+C | 38400 | 0 | 0/12 | 0.06688 |
| 50% | R+C | 38400 | 10 | 0/12 | 0.1785 |

[Deferred confirmation conditions, reasons, seeds and job configurations](artifacts/reports/deferred.json)
