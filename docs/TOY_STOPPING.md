# Toy stopping and supervision near the goal

The full development pilot had **no original policy-input decisions within 0.20 m of the goal** in either toy variant. The task requires five consecutive ticks with position error at most 0.08 m and speed at most 0.10 m/s. Training requires a complete 16-command target at every decision anchor and replans after four commands. Consequently, the final 15–18 stored native command times in each episode lie after the last eligible anchor. Stopping commands do occur in the copied later positions of complete chunks. At deployment, the policy executes only the first four commands and must condition subsequent chunks on the reached history. [Counts, saved rollouts and checkpoint hashes](../artifacts/development_diagnostics/pilot-63fcf6f1f574/toy-stopping/stopping.json) · [Terminal positions and support figure](../artifacts/development_diagnostics/pilot-63fcf6f1f574/toy-stopping/stopping.png)

| Seed 17, H16/K4/M8 | Single route | Two routes |
|---|---:|---:|
| Training rows within the 0.08 m disk | 1,412 / 9,323 | 1,413 / 9,370 |
| Training rows satisfying position and speed | 720 | 720 |
| All stride-four measured decision clocks inside the disk | 348 / 2,394 | 345 / 2,407 |
| Eligible policy input states within 0.20 m | 0 / 1,724 | 0 / 1,739 |
| First four target positions from these anchors within 0.20 m | 0 / 6,896 | 0 / 6,956 |
| Later target positions inside the disk, with overlap | 1,571 / 20,688 | 1,601 / 20,868 |
| Accepted synthetic input histories within 0.20 m | 0 / 139 | 0 / 221 |
| Median goal distance at the last eligible original anchor | 0.559 m | 0.541 m |

The single-route R+C policy entered the goal disk on every nominal rollout, but on **none of the twelve** did its in-disk speed fall to 0.10 m/s for even one native tick. Its median closest approach was 0.030 m at 0.432 m/s. All twelve eventually moved slowly outside the goal disk and timed out, at a median final distance of 0.195 m and final speed of 0.026 m/s. F, F+C and DP also entered the disk on all twelve and never met the speed limit there. R never entered the disk on these twelve paired initializations.

| Nominal two-route method | Entered disk | At least one qualifying tick | Five consecutive qualifying ticks | Timeout | Collision |
|---|---:|---:|---:|---:|---:|
| F | 12 | 0 | 0 | 12 | 0 |
| R | 6 | 5 | 2 | 10 | 0 |
| F+C | 12 | 3 | 1 | 11 | 0 |
| R+C | 11 | 7 | 6 | 5 | 1 |
| DP | 12 | 4 | 3 | 9 | 0 |

No committed route switches occurred in these two-route nominal rollouts. Of the six R+C failures, one never entered the disk, four entered without meeting the speed limit inside, and one qualified for fewer than five consecutive native ticks. The final-distance and speed medians for all twelve R+C runs were 0.076 m and 0.028 m/s. The observed difference between the two variants is in approaching and dwelling at the goal. It does not establish that route continuity caused the difference.

**Measured stopping histories lie far from the permitted policy inputs.** Two train-only nearest-neighbor indices use the same ten normalized measured history features for L=2. The first includes every complete-history stride-four anchor with a complete H=16 target. The second also includes the otherwise excluded late stride-four histories. Both use the fifth neighbor distance divided by the square root of the feature dimension, and thresholds come from leave-one-entire-training-episode-out queries. The measurements below are medians across rollout medians of the first three or last five eligible policy calls. Early terminal rollouts contribute the available calls. The teacher’s support filter additionally conditions on the current command and uses its own separately calibrated index.

| R+C histories | Single route | Two routes |
|---|---:|---:|
| Eligible-anchor training P95 | 0.160 | 0.172 |
| Early rollout median distance to eligible anchors | 0.113 | 0.133 |
| Late rollout median distance to eligible anchors | 1.411 | 1.146 |
| Late rollout calls beyond eligible-anchor P95 | 100% | 100% |
| Late median distance with omitted tails restored to diagnostic index | 0.268 | 0.129 |
| All-decision training P95 | 0.153 | 0.168 |

These measurements identify absent supervision at near-goal decision histories and a common full-task failure mode. They cannot quantify the causal gain from a different objective or terminal-window policy. This analysis only read the original training split and prior development artifacts. It added zero world-model/policy fits and zero simulator steps. [Vector figure](../artifacts/development_diagnostics/pilot-63fcf6f1f574/toy-stopping/stopping.pdf)

```bash
uv run python -m rechunk.evaluation.toy_stopping \
  --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json
```
