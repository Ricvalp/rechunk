# Policy comparison

pilot · pipeline seeds 17. The episode split is fixed across fitted components. A command spans 0.1 s. The central teacher uses the deterministic residual state model, with the training-only joint support index. Candidate selection and physical evaluation use separate artifacts. All tables use development conditions.

| condition | seed | policy | nominal successes at training M |
| --- | --- | --- | --- |
| single_route | 17 | F | 0/12 |
| single_route | 17 | R | 0/12 |
| single_route | 17 | F+C | 0/12 |
| single_route | 17 | R+C | 0/12 |
| single_route | 17 | DP | 0/12 |
| pusht | 17 | F | 1/12 |
| pusht | 17 | R | 0/12 |
| pusht | 17 | F+C | 0/12 |
| pusht | 17 | R+C | 0/12 |
| pusht | 17 | DP | 0/12 |

## Matched comparisons

F generates from Gaussian noise. R starts from its editable generated cache. Both augmented policies use a single accepted training file and the same sampled synthetic IDs. All four start their main training phase from one empty-cache warm start. DP uses the same causal pose/command history and future-action targets with a cosine diffusion schedule and deterministic DDIM sampler. M counts actual network evaluations. The prespecified primary contrast is R+C minus F+C at H=16, K=4, M=8.

## single_route · seed 17

[Rollout and student imitation gallery](artifacts/reports/pilot-63fcf6f1f574/single_route/s17/report/index.html) · [Per-rollout scores, exposures and trajectory index](artifacts/development_diagnostics/pilot-63fcf6f1f574/single_route/s17/evaluate/index.json)

| method | M | pulse | success / N | exposed | success after full pulse | median ms | rollouts switching side |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F | 2 | 0 | 0/12 | 0 | 0 | 0.8975 | 0 |
| F | 2 | 0.25 | 1/12 | 12 | 1 | 0.896 | 0 |
| F | 4 | 0 | 0/12 | 0 | 0 | 1.616 | 0 |
| F | 4 | 0.25 | 0/12 | 12 | 0 | 1.614 | 0 |
| F | 8 | 0 | 0/12 | 0 | 0 | 2.938 | 0 |
| F | 8 | 0.25 | 0/12 | 12 | 0 | 2.942 | 0 |
| R | 2 | 0 | 0/12 | 0 | 0 | 0.8716 | 0 |
| R | 2 | 0.25 | 0/12 | 12 | 0 | 0.875 | 0 |
| R | 4 | 0 | 0/12 | 0 | 0 | 1.608 | 0 |
| R | 4 | 0.25 | 0/12 | 12 | 0 | 1.613 | 0 |
| R | 8 | 0 | 0/12 | 0 | 0 | 3.008 | 0 |
| R | 8 | 0.25 | 0/12 | 12 | 0 | 3.004 | 0 |
| F+C | 2 | 0 | 0/12 | 0 | 0 | 0.8775 | 0 |
| F+C | 2 | 0.25 | 0/12 | 12 | 0 | 0.8757 | 0 |
| F+C | 4 | 0 | 0/12 | 0 | 0 | 1.581 | 0 |
| F+C | 4 | 0.25 | 0/12 | 12 | 0 | 1.583 | 0 |
| F+C | 8 | 0 | 0/12 | 0 | 0 | 2.971 | 0 |
| F+C | 8 | 0.25 | 0/12 | 12 | 0 | 2.97 | 0 |
| R+C | 2 | 0 | 0/12 | 0 | 0 | 0.8833 | 0 |
| R+C | 2 | 0.25 | 0/12 | 12 | 0 | 0.8823 | 0 |
| R+C | 4 | 0 | 0/12 | 0 | 0 | 1.59 | 0 |
| R+C | 4 | 0.25 | 0/12 | 12 | 0 | 1.588 | 0 |
| R+C | 8 | 0 | 0/12 | 0 | 0 | 2.984 | 0 |
| R+C | 8 | 0.25 | 0/12 | 12 | 0 | 2.983 | 0 |
| DP | 2 | 0 | 0/12 | 0 | 0 | 0.9594 | 0 |
| DP | 2 | 0.25 | 0/12 | 12 | 0 | 0.957 | 0 |
| DP | 4 | 0 | 0/12 | 0 | 0 | 1.721 | 0 |
| DP | 4 | 0.25 | 0/12 | 12 | 0 | 1.717 | 0 |
| DP | 8 | 0 | 0/12 | 0 | 0 | 3.203 | 0 |
| DP | 8 | 0.25 | 2/12 | 12 | 2 | 3.206 | 0 |

The disturbance begins on the command after the first eligible contact onset (Push-T), or entry past x = −0.55 m (toy). It lasts four commands. Exposed failures and timeouts remain in the denominator. Each rollout record includes the remaining time budget, actual clipped pulse, recovery status and latency excluding rendering. M values differing from the training M are inference-only conditions.

| method | warm targets | stage original | stage synthetic | distinct labels | source episodes | mean draws/label | parameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F | 51200 | 76800 | 0 | 0 | 0 | — | 922498 |
| R | 51200 | 76800 | 0 | 0 | 0 | — | 922498 |
| F+C | 51200 | 57600 | 19200 | 139 | 116 | 138.1 | 922498 |
| R+C | 51200 | 57600 | 19200 | 139 | 116 | 138.1 | 922498 |
| DP | 0 | 128000 | 0 | 0 | 0 | — | 922498 |

| primary-budget nominal contrast | paired resets | Δ success | paired 95% percentile interval |
| --- | --- | --- | --- |
| R+C minus F+C | 12 | 0 | 0 to 0 |
| R+C minus R | 12 | 0 | 0 to 0 |
| F+C minus F | 12 | 0 | 0 to 0 |
| R minus F | 12 | 0 | 0 to 0 |
| R+C minus DP | 12 | 0 | 0 to 0 |
| F minus DP | 12 | 0 | 0 to 0 |

Intervals resample shared initialization IDs within the displayed pipeline seed. At low success rates a degenerate interval can reflect identical observed outcomes across these resets.

| sampled student | predicted-history command RMSE | actual-history command RMSE | held-out cases |
| --- | --- | --- | --- |
| F | 0.0689 | 0.06901 | 64 |
| R | 0.1089 | 0.1089 | 64 |
| F+C | 0.06076 | 0.06088 | 64 |
| R+C | 0.06157 | 0.06183 | 64 |

Offline and evaluation wall time, seconds per stage on this host. integrity 0.00, wm 14.02, recorded 1.72, policy 38.56, proposals 0.38, labels 10.86, audit 8.72, evaluate 26.72, report 6.77. Instrumented physical commands including replay and probes: 76564 across 17 stage records. [Stage records](artifacts/manifests/pilot-63fcf6f1f574/jobs/single_route/s17).

## pusht · seed 17

[Rollout and student imitation gallery](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/report/index.html) · [Per-rollout scores, exposures and trajectory index](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/evaluate/index.json)

| method | M | pulse | success / N | exposed | success after full pulse | median ms | terminal overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F | 2 | 0 | 0/12 | 0 | 0 | 0.9285 | 0.3316 |
| F | 2 | 10 | 0/12 | 12 | 0 | 0.9272 | 0.3256 |
| F | 4 | 0 | 1/12 | 0 | 0 | 1.627 | 0.4786 |
| F | 4 | 10 | 0/12 | 12 | 0 | 1.62 | 0.3952 |
| F | 8 | 0 | 1/12 | 0 | 0 | 3.04 | 0.5453 |
| F | 8 | 10 | 0/12 | 12 | 0 | 3.029 | 0.4633 |
| R | 2 | 0 | 0/12 | 0 | 0 | 0.9371 | 0.1428 |
| R | 2 | 10 | 0/12 | 12 | 0 | 0.9351 | 0.2209 |
| R | 4 | 0 | 0/12 | 0 | 0 | 1.651 | 0.04067 |
| R | 4 | 10 | 0/12 | 12 | 0 | 1.65 | 0.1306 |
| R | 8 | 0 | 0/12 | 0 | 0 | 3.052 | 0.06305 |
| R | 8 | 10 | 0/12 | 12 | 0 | 3.065 | 0.1269 |
| F+C | 2 | 0 | 0/12 | 0 | 0 | 0.9295 | 0.4042 |
| F+C | 2 | 10 | 0/12 | 12 | 0 | 0.929 | 0.366 |
| F+C | 4 | 0 | 1/12 | 0 | 0 | 1.647 | 0.4671 |
| F+C | 4 | 10 | 0/12 | 12 | 0 | 1.649 | 0.3894 |
| F+C | 8 | 0 | 0/12 | 0 | 0 | 3.054 | 0.3114 |
| F+C | 8 | 10 | 0/12 | 12 | 0 | 3.073 | 0.4347 |
| R+C | 2 | 0 | 0/12 | 0 | 0 | 0.927 | 0.1482 |
| R+C | 2 | 10 | 0/12 | 12 | 0 | 0.9279 | 0.1605 |
| R+C | 4 | 0 | 0/12 | 0 | 0 | 1.639 | 0.1411 |
| R+C | 4 | 10 | 0/12 | 12 | 0 | 1.632 | 0.1535 |
| R+C | 8 | 0 | 0/12 | 0 | 0 | 3.03 | 0.1069 |
| R+C | 8 | 10 | 0/12 | 12 | 0 | 3.029 | 0.1931 |
| DP | 2 | 0 | 1/12 | 0 | 0 | 1.003 | 0.4061 |
| DP | 2 | 10 | 2/12 | 12 | 2 | 1.006 | 0.4939 |
| DP | 4 | 0 | 0/12 | 0 | 0 | 1.761 | 0.4216 |
| DP | 4 | 10 | 0/12 | 12 | 0 | 1.759 | 0.5324 |
| DP | 8 | 0 | 0/12 | 0 | 0 | 3.256 | 0.4429 |
| DP | 8 | 10 | 1/12 | 12 | 1 | 3.255 | 0.3968 |

The disturbance begins on the command after the first eligible contact onset (Push-T), or entry past x = −0.55 m (toy). It lasts four commands. Exposed failures and timeouts remain in the denominator. Each rollout record includes the remaining time budget, actual clipped pulse, recovery status and latency excluding rendering. M values differing from the training M are inference-only conditions.

| method | warm targets | stage original | stage synthetic | distinct labels | source episodes | mean draws/label | parameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F | 51200 | 76800 | 0 | 0 | 0 | — | 923010 |
| R | 51200 | 76800 | 0 | 0 | 0 | — | 923010 |
| F+C | 51200 | 57600 | 19200 | 79 | 74 | 243 | 923010 |
| R+C | 51200 | 57600 | 19200 | 79 | 74 | 243 | 923010 |
| DP | 0 | 128000 | 0 | 0 | 0 | — | 923010 |

| primary-budget nominal contrast | paired resets | Δ success | paired 95% percentile interval |
| --- | --- | --- | --- |
| R+C minus F+C | 12 | 0 | 0 to 0 |
| R+C minus R | 12 | 0 | 0 to 0 |
| F+C minus F | 12 | -0.08333 | -0.25 to 0 |
| R minus F | 12 | -0.08333 | -0.25 to 0 |
| R+C minus DP | 12 | 0 | 0 to 0 |
| F minus DP | 12 | 0.08333 | 0 to 0.25 |

Intervals resample shared initialization IDs within the displayed pipeline seed. At low success rates a degenerate interval can reflect identical observed outcomes across these resets.

| sampled student | predicted-history command RMSE | actual-history command RMSE | held-out cases |
| --- | --- | --- | --- |
| F | 46.64 | 46.16 | 64 |
| R | 45.93 | 45.57 | 64 |
| F+C | 49.13 | 48.98 | 64 |
| R+C | 47.83 | 47.82 | 64 |

Offline and evaluation wall time, seconds per stage on this host. integrity 0.23, wm 22.98, recorded 4.37, policy 31.89, proposals 1.09, labels 15.69, audit 30.00, evaluate 102.48, report 9.86. Instrumented physical commands including replay and probes: 206808 across 19 stage records. [Stage records](artifacts/manifests/pilot-63fcf6f1f574/jobs/pusht/s17).

## Reproduction and open work

[Exact experiment DAG and caps](artifacts/manifests/pilot-63fcf6f1f574/plan.json) · [Original data and replay videos](artifacts/reports/data-review/index.html)
