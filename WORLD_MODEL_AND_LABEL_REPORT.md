# World-model and corrective-label report

## What happened on original Push-T

The state model followed the pusher much more accurately than the block. Some optimized commands improved real rejoining even when the model rejected them. The student experiments measure whether that gain carried through to task completion. [Development gallery](artifacts/reports/pilot-63fcf6f1f574/index.html) · [Full development forecast and teacher tables](artifacts/reports/pilot-63fcf6f1f574/WORLD_MODEL_AND_LABEL_REPORT.md)

All strict Push-T fitting used the same 185 original training episodes and train-only normalization. Ten other complete episodes supplied validation diagnostics and a final eleven were reserved for frozen evaluation. Both toy datasets contain 180/10/10 episodes. The number of windows, generated labels and repeated supervised presentations are separate from these physical data counts. [Dataset card](DATASET_CARD.md) · [Actual split IDs](artifacts/splits/pusht.json)

## Recorded and counterfactual forecasts

The table gives episode-balanced mean error ten native commands ahead on development demonstrations. The state ensemble row uses its validation-selected member. Position errors are native coordinate units and angular error uses the wrapped difference in degrees.

| Push-T predictor | pusher position | block position | block angle (°) |
| --- | --- | --- | --- |
| state | 0.8498 | 15.75 | 8.888 |
| ensemble | 1.455 | 15.86 | 9.104 |
| lewm | 60.03 | 34.01 | 36.34 |
| persistence | 91.53 | 13.03 | 10.29 |
| velocity | 89.75 | 12 | 8.278 |

Increasing a fixed-direction command perturbation from 0 to 20 units raised median block endpoint error from 11.30 to 12.71 on the physical cohort. Median maximum reached-history kNN distances were 0.161 and 0.173. Fresh and revision proposals reached 0.168 and 0.182 respectively. The optimizer reached 0.179 and had median block error 12.32, compared with 14.79 on natural R chunks. These distributions overlap. A small pusher error or support distance alone gave limited information about block error. [Support and error by command distribution](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/report/figures/local.png) · [Identical-commands comparison including DINO](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/physical_model_comparison/index.html)

At ten steps the learned state predictor had 15.75 units of average block error on recorded commands. Constant-velocity extrapolation had 12.00. The scratch visual model had 34.01. The separately adapted generic DINO model received 160 task-specific updates with frozen externally pretrained features. It had 44.81 units of block error on its smaller 24-case recorded-command evaluation; compare the models on identical commands in the counterfactual supplement. [Real-frame reconstruction versus recursive prediction](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/visual_review/index.html) · [Model families, reliability and data-efficiency screen](docs/WORLD_MODELS.md)

## Acceptance and physical execution

Development cohorts were fixed before filtering. ΔG is the normalized full-history and fixed follow-through cost of unchanged expert commands minus that of the alternative, both from the same physical branch. The table gives actual improvements over comparable measured endpoints. All three development cohorts contained 64 cases.

| condition | labels accepted | source train episodes | accepted improved | median ΔG | rejected improved | median ΔG |
| --- | --- | --- | --- | --- | --- | --- |
| single_route | 139/256 | 116 | 37/37 | 0.0007745 | 26/27 | 0.006065 |
| pusht | 79/256 | 74 | 16/19 | 0.000475 | 28/45 | 0.000199 |
| two_routes | 221/256 | 159 | 63/63 | 0.0005481 | 1/1 | 0.0007079 |

On Push-T, the most frequent failed criterion was the required relative improvement. The unchanged continuation sometimes left little error to correct. The overlapping counts and sequential funnel preserve cases that failed more than one check. Recorded contact counts are a timing proxy. Independent replay gives physical anchor phases for this cohort and shows where the recorded integers differ. [Acceptance and predicted versus measured gain](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/report/figures/teacher.png) · [Replay contact audit](docs/CONTACT_TIMING.md)

The fitted linear reference recovers the toy dynamics to numerical precision. On both toy tasks larger local accelerations raised the central predictor’s error. The exact-dynamics and minimum-rejoining witnesses separate a feasible control from a poor solver. On the bounded screen, duplicate elite seeds in the original small-population CEM caused premature variance collapse. The preserved and corrected CEM runs show how much that implementation detail changed acceptance. [Eight configurations, exact witnesses and paired clips](docs/TEACHER_SCREEN.md)

## Did natural proposals stay inside the validation support limit?

All 64 verified Push-T physical F and R trajectories and all 64 optimized trajectories stayed below the calibrated joint five-neighbor threshold of 0.552 throughout the ten-command horizon. Substantial block errors remained inside that region. In the single-route toy, 1/64 F, 3/64 R, and 20/64 optimized trajectories crossed the measured threshold of 0.126. Optimization could move the query into sparser regions even when the original generated prefix was nearby. [Every distribution, threshold and measured denominator](artifacts/reports/pilot-63fcf6f1f574/physical-support.json).

For the Push-T terminal history, the 0.16 RMS limit spans 14 coordinates. If every other residual vanished, it would admit roughly 61 native units of pusher x error, 39 units of block x error or a 34.8° orientation discrepancy in one pose. Simultaneous errors share that allowance. The filter therefore enforces a weaker physical endpoint condition than a 0.16-unit position tolerance. [Coordinate and follow-through conversions](artifacts/reports/pilot-63fcf6f1f574/physical-support.json)

## Case-level evidence

[Original trajectories and replay verification](artifacts/reports/data-review/index.html) · [State history, rollout loss and demonstration-count screen](artifacts/reports/pusht-state-local-screen-v1-3d359bb44858/index.html) · [Scratch visual readout and recursive forecasts](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/visual_review/index.html) · [Generic image pretraining comparator](artifacts/reports/generic_image_pretraining/generic-dinov2-feature-pusht-v1-456589df22a1/index.html) · [Model families under identical physical commands](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/physical_model_comparison/index.html) · [Validation disagreement and physical forecast error](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/reliability/index.html) · [Teacher screen including original CEM result](artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-1111c9b8b8f7/index.html) · [Corrected CEM comparison](artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-c54be2ef9677/index.html) · [Replayed versus recorded contact timing](artifacts/development_diagnostics/contact_timing/agreement.json) · [Predicted-history control using unchanged expert targets](artifacts/reports/policy-axis-unchanged-target-a44338f5df89/pusht/s17/report/index.html) · [Cache ablations and high-budget DDIM](artifacts/reports/policy-inference-controls-892a9b2cfcc2/index.html) · [Toy stopping and decision-history coverage](artifacts/development_diagnostics/pilot-63fcf6f1f574/toy-stopping/stopping.json) · [Matched horizon, execution and inference comparisons](artifacts/reports/policy-axes-92cc9aec3c26/index.html) · [Compute, information and presentation accounting](artifacts/reports/compute/index.html)

[Full development forecast and teacher tables](artifacts/reports/pilot-63fcf6f1f574/WORLD_MODEL_AND_LABEL_REPORT.md) · [Machine-readable job inventory](artifacts/reports/run-ledger.json)

[Deferred confirmation conditions, reasons, seeds and job configurations](artifacts/reports/deferred.json)
