# Push-T contact timing

**The release’s contact count provides an approximate phase stratum.** The published collector saves the preceding step’s info with the current observation and stores that row before stepping the next action. By that convention, row t+1 carries the count for command t. The pinned controller counts collision points (including wall contacts) across the ten native physics substeps and rounds the average upward. A pose-equivalent replay allowed a direct check of the stored field against that same counter. [Collection code](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/demo_pusht.py) · [Physics implementation](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/env/pusht/pusht_env.py)

A bounded evaluation replayed all 1,140 measured native commands in the ten validation episodes. The offset analysis compares the same 1,110 interior ticks at all offsets, retaining the preceding tick to detect onset. An onset means that the integer contact count changes from zero to positive. All ten trajectories passed the same pose-error tolerances as branching verification. [Plan and cap](../artifacts/development_diagnostics/contact_timing/plan.json) · [Measured and archived time series](../artifacts/development_diagnostics/contact_timing/traces.json) · [Per-episode agreement](../artifacts/development_diagnostics/contact_timing/agreement.json)

| Recorded row used for command t | Exact count matches | Binary contact matches | Matched onsets | Spurious onsets | Missed onsets |
|---|---:|---:|---:|---:|---:|
| t−1 | 1,024 | 1,034 | 0 | 31 | 31 |
| t | 1,080 | 1,087 | 18 | 13 | 13 |
| t+1 | 1,073 | 1,076 | 13 | 18 | 18 |
| t+2 | 1,010 | 1,019 | 0 | 33 | 31 |

Both offsets t and t+1 recover many sustained-contact ticks. Neither aligns all onsets. The discrepancy varies within episodes as well as across episodes. The archive does not establish a universally correct alternate offset. The original experiment sampled cohorts using the specified t+1 convention and measured rotation separately from pose. Its archived **contact_onset** and **sustained_contact** names denote this recorded proxy. The overall teacher, policy and student results still use the original frozen candidate identities, predictions, thresholds and physical continuations.

For the independent physical supplement, the phase at a frozen anchor uses the real replay contact immediately before the anchor and the real contact under the next recorded command. Significant rotation takes precedence at the declared threshold of three degrees per tick. The sidecar also records the phase under the first generated command. All saved cohorts are source A. Of ten local-pilot anchors, one changes phase under the measured signal. Of 64 full-pilot anchors, four change phase. [Local pilot paired cases](../artifacts/development_diagnostics/contact_timing/local_pilot-e7f3147b1e03-s17.json) · [Full pilot paired cases](../artifacts/development_diagnostics/contact_timing/pilot-63fcf6f1f574-s17.json)

| Full-pilot phase under the recorded command | Physical cases | Source episodes | Model accepted | Physical correction improved G |
|---|---:|---:|---:|---:|
| Free motion | 22 | 10 | 8 | 14 |
| Rotation greater than 3° | 16 | 9 | 1 | 8 |
| Sustained contact | 23 | 9 | 8 | 19 |
| Contact onset | 3 | 3 | 2 | 3 |

Only three anchors had measured contact onset under this phase hierarchy, so that stratum cannot support a precise gain estimate. The deployment-style disturbance pulses already trigger from the actual post-step simulator signal, independent of the archive counter.

```bash
uv run python -m rechunk.evaluation.contact_timing plan
uv run python -m rechunk.evaluation.contact_timing run \
  --cohort artifacts/manifests/local_pilot-e7f3147b1e03/plan.json \
  --cohort artifacts/manifests/pilot-63fcf6f1f574/plan.json
```

The `link` subcommand reuses the saved physical traces to stratify another completed development audit without additional simulation. Its output is an evaluation artifact that fitting routines reject.

The same recorded-command rule was subsequently applied to the eleven frozen Push-T test episodes and paired to each final seed’s original audit cohort. [Frozen final measured-phase counts](FINAL_CONTACT.md)
