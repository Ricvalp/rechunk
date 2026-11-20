# Compute and information budget

Receipt snapshot at 2026-11-20T16:31:52+00:00. The three-task primary development pilot used **0.0459 GPU-designated hours**, **4.68 CPU-stage minutes** and **360,571 simulator steps**. The frozen Push-T confirmation has 51 of 51 stage receipts marked complete. [Exact per-stage times, native counters and manifests](../artifacts/reports/compute/index.html) · [Machine-readable accounting](../artifacts/reports/compute/ledger.json)

## Work recorded by the released experiments

Stage times are elapsed seconds. GPU stages follow the one-device reservation used by the Slurm submission script. This includes host-side preparation and the reference forecast stage. The local host did not record scheduler billing, accelerator kernel occupancy, energy or process CPU time for these stages. CPU time in this table means elapsed time for CPU-assigned stages. Work can overlap across plans.

| plan | done/skipped/running/planned/failed | GPU s | CPU s | native steps | WM window draws | original policy draws | synthetic policy draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [smoke](../artifacts/manifests/smoke-29c9c4c0b02d/plan.json) | 13/2/0/0/0 | 0.00 | 14.34 | partial (1 stages metered) | 4,480 | 6,240 | 0 |
| [first_pilot](../artifacts/manifests/local_pilot-e7f3147b1e03/plan.json) | 53/0/0/0/0 | 58.65 | 79.56 | partial (3 stages metered) | 792,000 | 345,600 | 28,800 |
| [pilot](../artifacts/manifests/pilot-63fcf6f1f574/plan.json) | 53/0/0/0/0 | 165.15 | 280.71 | 360,571 | 3,504,000 | 1,344,000 | 115,200 |
| [confirmation](../artifacts/manifests/confirmation-cbc1f1218048/plan.json) | 51/0/0/0/0 | 884.36 | 1,071.63 | 719,045 | 11,520,000 | 5,280,000 | 480,000 |
| [axis short-H](../artifacts/manifests/policy-axis-short-H-2f024f093c23/plan.json) | 19/0/0/0/0 | 58.54 | 167.75 | 138,932 | 0 | 448,000 | 38,400 |
| [axis long-H](../artifacts/manifests/policy-axis-long-H-0b9ac1dd8217/plan.json) | 19/0/0/0/0 | 51.43 | 159.37 | 117,505 | 0 | 448,000 | 38,400 |
| [axis short-K](../artifacts/manifests/policy-axis-short-K-2efb3c4d003b/plan.json) | 19/0/0/0/0 | 59.45 | 195.11 | 132,757 | 0 | 448,000 | 38,400 |
| [axis long-K](../artifacts/manifests/policy-axis-long-K-2c66596ef8a2/plan.json) | 19/0/0/0/0 | 48.34 | 144.74 | 135,791 | 0 | 448,000 | 38,400 |
| [axis two-evaluations](../artifacts/manifests/policy-axis-two-evaluations-cc6710eb04bb/plan.json) | 19/0/0/0/0 | 67.10 | 130.43 | 135,418 | 0 | 396,800 | 38,400 |
| [axis four-evaluations](../artifacts/manifests/policy-axis-four-evaluations-d97aecdec193/plan.json) | 19/0/0/0/0 | 44.63 | 139.54 | 136,032 | 0 | 396,800 | 38,400 |
| [axis unchanged-target](../artifacts/manifests/policy-axis-unchanged-target-a44338f5df89/plan.json) | 20/0/0/0/0 | 7.09 | 22.94 | 15,264 | 0 | 57,600 | 19,200 |
| [axis mixture](../artifacts/manifests/policy-axis-mixture-4619ae4f917e/plan.json) | 23/0/0/0/0 | 28.48 | 89.96 | 60,734 | 0 | 215,040 | 92,160 |
| [Matched-budget M=2 Push-T confirmation](../artifacts/manifests/confirmation-10104ca47ed2/plan.json) | 0/0/0/51/0 | 0.00 | 0.00 | — | 0 | 0 | 0 |
| [Longer-execution Push-T confirmation](../artifacts/manifests/confirmation-93d858d3ce0a/plan.json) | 0/0/0/51/0 | 0.00 | 0.00 | — | 0 | 0 | 0 |
| [Three-seed toy confirmation](../artifacts/manifests/confirmation-6c64a2c99027/plan.json) | 0/0/0/102/0 | 0.00 | 0.00 | — | 0 | 0 | 0 |

Only stages with a closed timer contribute elapsed time or draws. A skipped stage can incur setup time. Axis receipts that link cached parent outputs contribute their own overhead and zero new training draws. The early smoke and first local pilot predate the stage-level native counter. A zero on a later report receipt cannot recover their simulator use. Rollout-only step counts can still be recovered from individual evaluation indexes. Re-rendered receipts record the most recent render. Initial renders, retries, interactive checks and missing standalone analysis timers have incomplete accounting.

The early evaluation indexes alone recover smoke 766, first_pilot 27,282 native rollout steps. These lower bounds exclude branch replay and additional student audits inside the evaluation stage.

## Where time and simulator interactions went

| stage | pilot receipts | GPU s | CPU s | native steps | confirmation receipts | GPU s | CPU s | native steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| integrity | 3 | 0.00 | 0.24 | 96 | 3 | 0.00 | 0.70 | 96 |
| wm | 7 | 50.67 | 0.00 | 0 | 6 | 313.53 | 0.00 | 0 |
| recorded | 10 | 7.67 | 0.00 | 0 | 9 | 16.82 | 0.00 | 0 |
| proposals | 3 | 1.87 | 0.00 | 0 | 3 | 4.34 | 0.00 | 0 |
| labels | 3 | 0.00 | 37.76 | 0 | 3 | 0.00 | 380.38 | 0 |
| audit | 3 | 0.00 | 47.56 | 124,992 | 3 | 0.00 | 106.21 | 203,328 |
| policy | 18 | 104.93 | 0.00 | 0 | 18 | 549.67 | 0.00 | 0 |
| evaluate | 3 | 0.00 | 154.48 | 235,483 | 3 | 0.00 | 542.71 | 515,621 |
| report | 3 | 0.00 | 40.68 | 0 | 3 | 0.00 | 41.64 | 0 |

The labels stage covers offline model optimization and filtering. The audit stage covers paired physical verification. Evaluation also includes student audits, and reporting includes milestone rendering. Cache refresh time is a subset of the policy stage. Stage receipts expose payload hashes, native counters and unchanged configuration settings.

## Original trajectories and eligible training decisions

Each native row contains a state and an issued command. Adjacent recorded states provide the native transition targets. A policy may use the final recorded command in a chunk. Each method uses the same frozen episode splits within a plan. Totals across seeds or model families reuse the same physical data.

| dataset | train/validation/test episodes | training rows | observed train transitions | all-clock H windows | K-spaced policy decisions | eligible teacher anchors | WM R-step windows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [single_route](../artifacts/original_data/single_route/dataset.json) | 180/10/10 | 9,323 | 9,143 | 6,623 | 1,724 | 1,364 | 8,963 |
| [pusht](../artifacts/original_data/pusht/dataset.json) | 185/10/11 | 22,978 | 22,793 | 20,203 | 5,116 | 4,746 | 22,608 |
| [two_routes](../artifacts/original_data/two_routes/dataset.json) | 180/10/10 | 9,370 | 9,190 | 6,670 | 1,739 | 1,379 | 9,010 |

Original source payloads contain 25,650 rows from 206 Push-T demonstrations, 10,342 rows from 200 single-route demonstrations and 10,438 rows from 200 two-route demonstrations. Toy collection issued one action for every stored row. Its 20,780 collection steps are separate from all subsequent simulator audits and policy evaluations.

The table uses the primary H=16, K=B=4, L=2, follow-through=2 and R=2. The ledger recomputes counts for each experiment. Candidate anchors require complete real history, an H-command target at the next decision, and follow-through successors. Fields for original rows, adjacent transitions and eligible windows are reported separately.

## Offline construction and supervision

| plan/task/seed | production attempts | accepted | distinct accepted source episodes | policy original draws | policy synthetic draws |
| --- | --- | --- | --- | --- | --- |
| smoke/single_route/s17 | 16 | 0 | 0 | 6,240 | 0 |
| first_pilot/single_route/s17 | 48 | 25 | 25 | 115,200 | 9,600 |
| first_pilot/pusht/s17 | 48 | 16 | 16 | 115,200 | 9,600 |
| first_pilot/two_routes/s17 | 48 | 26 | 26 | 115,200 | 9,600 |
| pilot/single_route/s17 | 256 | 139 | 116 | 448,000 | 38,400 |
| pilot/pusht/s17 | 256 | 79 | 74 | 448,000 | 38,400 |
| pilot/two_routes/s17 | 256 | 221 | 159 | 448,000 | 38,400 |
| confirmation/pusht/s17 | 1024 | 410 | 176 | 1,760,000 | 160,000 |
| confirmation/pusht/s43 | 1024 | 325 | 155 | 1,760,000 | 160,000 |
| confirmation/pusht/s89 | 1024 | 429 | 177 | 1,760,000 | 160,000 |
| axis short-H/pusht/s17 | 256 | 88 | 77 | 448,000 | 38,400 |
| axis long-H/pusht/s17 | 256 | 94 | 83 | 448,000 | 38,400 |
| axis short-K/pusht/s17 | 256 | 177 | 141 | 448,000 | 38,400 |
| axis long-K/pusht/s17 | 256 | 92 | 83 | 448,000 | 38,400 |
| axis two-evaluations/pusht/s17 | 256 | 67 | 64 | 396,800 | 38,400 |
| axis four-evaluations/pusht/s17 | 256 | 75 | 71 | 396,800 | 38,400 |

The primary pilot accepted 439 labels from 768 proposals across 349 task-qualified source episodes. Completed frozen label stages currently supply 1164 labels from 3072 attempts across 185 unique Push-T source episodes, using an episode union across seeds.

A draw means one sampled H-command policy target. World-model draws sample a measured training window per batch item, independently of policy draws. Per-member bootstrap repetition, supervised native-target presentations, cache rebuilds, per-checkpoint warm-start budgets and distinct synthetic examples actually drawn are in the ledger. A shared W0 stage counts once in plan totals. A method’s complete training history includes its inherited W0 draws. Accepted-source episode IDs give the across-seed union for each dataset. Proposal generation, offline acceptance and supervised resampling add no independently observed physical transitions.

## Offline cost of producing one deployable checkpoint

Push-T seed 17 is shared across these five development methods. The columns charge every distinct prerequisite of the final checkpoint exactly once within a row. For corrective students this includes trained dynamics, the R proposal policy, production labels and W0. Other evaluation and model-selection costs appear in the stage totals above. Methods share prerequisite products, so summing this table would double-count work.

| method | checkpoint target draws | all pipeline policy draws | own policy stage s | pipeline GPU s | pipeline CPU s |
| --- | --- | --- | --- | --- | --- |
| F | 128,000 | 128,000 | 4.42 | 7.39 | 0.23 |
| R | 128,000 | 128,000 | 6.05 | 9.02 | 0.23 |
| DP | 128,000 | 128,000 | 7.51 | 7.51 | 0.23 |
| F+C | 128,000 | 204,800 | 4.99 | 32.17 | 15.92 |
| R+C | 128,000 | 204,800 | 5.95 | 33.14 | 15.92 |

## Deployment timing

The runner times one call that returns an H-command chunk and executes up to K commands. Median call times below first take the median per completed trajectory, then the median over nominal and disturbed trajectories. The batch-one timer covers native decoding and projection. Each trajectory makes one independent warm-up call before timing. History assembly, noise generation and physical stepping happen outside the call timer. Calls occur every K commands at the 0.1 s native control interval. Pooled medians depend on the host load and have no real-time guarantee.

| primary Push-T method | M | K | evaluated trajectories | median per-call ms |
| --- | --- | --- | --- | --- |
| DP | 2 | 4 | 24 | 1.00 |
| DP | 4 | 4 | 24 | 1.76 |
| DP | 8 | 4 | 24 | 3.26 |
| F | 2 | 4 | 24 | 0.93 |
| F | 4 | 4 | 24 | 1.62 |
| F | 8 | 4 | 24 | 3.03 |
| F+C | 2 | 4 | 24 | 0.93 |
| F+C | 4 | 4 | 24 | 1.65 |
| F+C | 8 | 4 | 24 | 3.06 |
| R | 2 | 4 | 24 | 0.94 |
| R | 4 | 4 | 24 | 1.65 |
| R | 8 | 4 | 24 | 3.06 |
| R+C | 2 | 4 | 24 | 0.93 |
| R+C | 4 | 4 | 24 | 1.63 |
| R+C | 8 | 4 | 24 | 3.03 |

## Resources, concurrent work and supplemental analyses

The primary and confirmation configure CUDA float32 training, CPU evaluation and 3 PyTorch CPU threads per process on an NVIDIA RTX 5000 Ada Generation. The registered DAG receipts show a peak of 3 live stages, with up to 3 CPU stages or 2 GPU-designated stages concurrently. Co-running stages covered 658.3 elapsed seconds, including 174.0 s with a GPU- and a CPU-assigned stage and 484.3 s with multiple CPU stages. GPU-designated stages overlapped for 0.001 s, including 0.000 s after excluding inherited stages and CPU reference forecasts. One recorded overlap involved axis short-H pusht/s17/evaluate and confirmation pusht/s43/evaluate and smoke single_route/s17/report. These are lower bounds for host contention. Independent diagnostics, report renderers, other users and active stages with unclosed timers can share the host. Every receipt carries its environment revision, dirty flag, library versions and precision.

| supplement | GPU stage s | CPU stage s | native steps | timing scope |
| --- | --- | --- | --- | --- |
| [Original trajectories and replay verification](../artifacts/reports/data-review/index.html) | — | 0.20 | 4,567 | Capture timer covers gallery replay and encoding its numeric arrays. Interaction count also includes the separate ten-episode branch check per task. |
| [State history, rollout loss and demonstration-count screen](../artifacts/reports/pusht-state-local-screen-v1-3d359bb44858/index.html) | 27.76 | 0.00 | 0 | Seven declared state screens. Fit timers exclude report generation. Shared means the common baseline inside the screen. |
| [Scratch visual readout and recursive forecasts](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/visual_review/index.html) | — | — | 0 | Visual readout and forecast rendering on saved observations. Component timers unavailable. |
| [Generic image pretraining comparator](../artifacts/reports/generic_image_pretraining/generic-dinov2-feature-pusht-v1-456589df22a1/index.html) | 9.49 | — | 0 | Generic-image encoder prior. Fit and forecast timers exclude fetching weights and gallery rendering. |
| [Model families under identical physical commands](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/physical_model_comparison/index.html) | — | 18.11 | 0 | Fits no new parameters. Evaluates models on stored branch commands and states, with report rendering. |
| [Validation disagreement and physical forecast error](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/reliability/index.html) | — | — | 0 | Reanalysis of saved observations and predictions. |
| [Teacher screen including original CEM result](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-1111c9b8b8f7/index.html) | — | 11.79 | 19,616 | CPU solver/filter and paired branches on validation. Baseline reuses saved branches. |
| [Corrected CEM comparison](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-c54be2ef9677/index.html) | — | 1.23 | 3,296 | CPU solver/filter and paired branches on validation. Baseline reuses saved branches. |
| [Replayed versus recorded contact timing](../artifacts/development_diagnostics/contact_timing/agreement.json) | — | — | 1,140 | Validation episode replay to compare reported contact clocks. No model fitting. |
| [Predicted-history control using unchanged expert targets](../artifacts/reports/policy-axis-unchanged-target-a44338f5df89/pusht/s17/report/index.html) | — | — | — | Stage costs already appear in the policy-axis rows. |
| [Cache ablations and high-budget DDIM](../artifacts/reports/policy-inference-controls-892a9b2cfcc2/index.html) | — | 55.56 | 36,000 | One shared CPU lane with three PyTorch threads. Case timers sum to 55.56 wall s and 165.90 process CPU s. Peak one-minute host load 4.38. Gallery rendering is outside the timer. |
| [Toy stopping and decision-history coverage](../artifacts/development_diagnostics/pilot-63fcf6f1f574/toy-stopping/stopping.json) | — | — | 0 | Reanalysis of saved observations and predictions. |
| [Matched horizon, execution and inference comparisons](../artifacts/reports/policy-axes-92cc9aec3c26/index.html) | — | — | — | Stage costs already appear in the policy-axis rows. |
| [Measured contact phases on frozen Push-T test anchors](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/summary.json) | — | 0.41 | 1,511 | Exactly one replay for each of eleven frozen test episodes. Replay timer excludes subsequent joins to each pipeline seed. |
| [Frozen forecast reliability, seed 17](../artifacts/reports/confirmation-cbc1f1218048/pusht/s17/reliability/index.html) | — | — | 0 | Reanalysis of saved observations and predictions. |
| [Frozen forecast reliability, seed 43](../artifacts/reports/confirmation-cbc1f1218048/pusht/s43/reliability/index.html) | — | — | 0 | Reanalysis of saved observations and predictions. |
| [Frozen forecast reliability, seed 89](../artifacts/reports/confirmation-cbc1f1218048/pusht/s89/reliability/index.html) | — | — | 0 | Reanalysis of saved observations and predictions. |

## Resource forecast for the alternate frozen conditions

| condition | H/K/B/M | stage receipts present | GPU h (3 seeds) | CPU h (3 seeds) | serial wall h | plan GPU cap h | native-step forecast cap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [confirmation_low_budget.yaml](../artifacts/manifests/confirmation-10104ca47ed2/plan.json) | 16/4/4/2 | 0 | 0.22 | 0.30 | 0.52 | 1.20 | 1,906,680 |
| [confirmation_long_execution.yaml](../artifacts/manifests/confirmation-93d858d3ce0a/plan.json) | 16/8/8/4 | 0 | 0.22 | 0.39 | 0.61 | 1.20 | 1,958,904 |

Estimates use the per-stage median from available nominal confirmation seeds, with the primary Push-T pilot as fallback. Each projection links its measured receipts in the JSON. Training scales by optimizer updates, evaluation by rollout conditions and reset count, and the teacher by candidate count, optimizer iterations, restarts and B+follow-through. Proposal generation conservatively scales only upward with cases. Cached inference, simulation and report overhead can remain substantial at lower M. The estimates assign no speedup for lower M or fewer K-spaced policy calls. Actual termination, CPU load and file I/O can move timings in either direction.

The Slurm template requests four CPUs, 16 GiB, a four-hour wall limit per array task and one GPU for GPU-designated stages. Each plan serializes its arrays at %1. Queue delays, setup preceding the stage timer and concurrent independent plans fall outside the serial wall forecast. For scheduling headroom, compare twice the point estimate against the declared GPU cap before launch. The proposed training configurations each cap total evaluation interactions at 3.2 million native steps. The table shows the tighter plan-specific prelaunch estimate.

## Refresh

From the repository root, run `uv run python -m rechunk.reporting.compute` after stage receipts close. The command reads the named release plans and writes this document plus the linked stage browser and JSON. It fits no model and launches no simulation.
