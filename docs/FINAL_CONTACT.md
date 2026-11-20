# Contact phases on frozen Push-T test anchors

The frozen confirmation reserves 11 original Push-T test episodes. Each received one independent seeded replay over its measured-successor commands, for **1,511 evaluation-only physical commands**. Source-A pose checks use the same 0.0001 px coordinate and 0.000002 rad wrapped-angle limits as the validation audit. The largest observed coordinate and wrapped-angle differences were 1.53e-05 px and 2.38e-07 rad. The production labels and original proposal sampling use the archived proxy. [Predeclared replay and join](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/plan.json) · [Per-command contacts and pose checks](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/traces.json)

A phase uses the next recorded command at the reference anchor t. Rotation exceeding three degrees takes precedence. Otherwise, a zero-to-positive counter identifies onset, and consecutive positive counters identify sustained contact. The pinned simulator counter can include contacts with a wall. The sidecar separately classifies the first generated command under the intervention.

| Pipeline seed | Fixed cases | Measured | Source episodes | Changed phase | Paired records |
|---|---:|---:|---:|---:|---|
| 17 | 64 | 64 | 11 | 5 | [Paired cases](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/confirmation-cbc1f1218048-s17.json) · [Frozen audit](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/pusht/s17/audit/index.json) |
| 43 | 64 | 64 | 11 | 5 | [Paired cases](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/confirmation-cbc1f1218048-s43.json) · [Frozen audit](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/pusht/s43/audit/index.json) |
| 89 | 64 | 64 | 11 | 5 | [Paired cases](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/confirmation-cbc1f1218048-s89.json) · [Frozen audit](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/pusht/s89/audit/index.json) |

| Seed | Phase | Archived proxy | Measured under recorded command | Measured under generated first command |
|---|---|---:|---:|---:|
| 17 | free motion | 22 | 24 | 27 |
| 17 | stationary | 1 | 0 | 0 |
| 17 | contact onset | 4 | 1 | 1 |
| 17 | sustained contact | 21 | 23 | 17 |
| 17 | rotation | 16 | 16 | 19 |
| 43 | free motion | 22 | 24 | 25 |
| 43 | stationary | 1 | 0 | 0 |
| 43 | contact onset | 4 | 1 | 2 |
| 43 | sustained contact | 21 | 23 | 18 |
| 43 | rotation | 16 | 16 | 19 |
| 89 | free motion | 22 | 24 | 24 |
| 89 | stationary | 1 | 0 | 0 |
| 89 | contact onset | 4 | 1 | 1 |
| 89 | sustained contact | 21 | 23 | 25 |
| 89 | rotation | 16 | 16 | 14 |

Across the completed seed cohorts there are 64 distinct episode/time anchors. The number of distinct anchors with measured onset is 1. The same test episode may support multiple seeds or anchors. Counts describe each fixed cohort. Cross-seed sums repeat physical source episodes. Gain strata and the full proxy-to-measured transition counts are available per seed. [All counts and current stage status](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/summary.json)

The archive convention pairs row t+1 with command t. Across 1,478 common interior ticks this matches 17 of 37 measured onsets, with 24 additional proxy onsets. The other predeclared offsets use the same interior clocks. [Offset-by-episode agreement](../artifacts/final_prediction_tests/confirmation-cbc1f1218048/contact_timing/agreement.json)

From the repository root, persist the bounded plan and then run its replay. The join command refreshes the report from saved traces as further frozen audit receipts close.

```bash
uv run python -m rechunk.evaluation.final_contact plan --plan artifacts/manifests/confirmation-cbc1f1218048/plan.json
uv run python -m rechunk.evaluation.final_contact run --plan artifacts/manifests/confirmation-cbc1f1218048/plan.json
uv run python -m rechunk.evaluation.final_contact join --plan artifacts/manifests/confirmation-cbc1f1218048/plan.json
```
