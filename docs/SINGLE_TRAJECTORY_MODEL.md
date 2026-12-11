# Push-T world model and physical validation

## Authoritative development records

The physical screen uses the separately observed pusher–T pair. See the [1,200-update report](../artifacts/single_trajectory/runs/expanded_1200/world/report/readiness.md) and [4,800-update report](../artifacts/single_trajectory/runs/expanded_4800/world/report/readiness.md). The best longer-fit checkpoint reduces 20-command perturbed block p95 to 13.42 px and angle p95 to 6.34°. It still fails every tested correction horizon.

## Forecasts

The model consumes exactly two measured poses and the preceding applied target at its initial clock. For a native 5-vector pose the encoder standardizes the four position coordinates and appends the sine and cosine of the angle. Both native target coordinates are standardized with the dynamics training statistics. The differentiable history has 14 entries. Each update drops the oldest pose, appends the predicted pose and replaces the previous target with the actual conditioning command. Forecasts, physical sensitivities and the teacher use the same normalized map and weights.

The residual baseline reuses the repository's smooth state MLP with a rotation of the current sine/cosine pair. The kinematic variant derives the circle controller from the canonical ten semi-implicit Euler substeps. With one substep of duration `d = 0.01` seconds, the transition matrix for pusher position and velocity relative to a fixed target is

```text
S = [[1 - 100 d², d (1 - 20 d)], [-100 d, 1 - 20 d]]
M = S^10
a = 1 - M[0,0]
p[t+1] = trace(M) p[t] - det(M) p[t-1]
       + a u[t] + (1 - trace(M) + det(M) - a) u[t-1]
```

The circle is kinematic in this simulator. Its motion is independent of the T's contact forces. The T response is learned. The network sees current and proposed relative pusher positions in the body's frame, target offset, recent pusher/block displacements, angular motion, orientation and arena-relative block position. It predicts body-frame translation and a smooth rotation. Neither candidate receives a simulator velocity, contact bit, future observation or persistent latent state.

Training windows start at `t >= 1` and end no later than the final measured observation in that episode. Each update samples one horizon from the declared weights and rolls out all its commands from one initial history. The loss is the average predicted-observation error across all rollout steps, with default group weights 1, 2, 2 for pusher XY, block XY and sine/cosine orientation. Half of each batch samples windows with measured block displacement above 0.3 px or angular motion above 0.3° on at least one transition. The other half samples all eligible windows. Natural validation draws uniform windows at each horizon. The physical evaluation separately balances independent source families.

Both architectures use the same horizon/batch random stream and a fixed validation sample per horizon. AdamW uses gradient clipping, validation plateau LR reductions and a validation-patience stopping rule configured under `wm`. The best within-architecture checkpoint minimizes a prespecified weighted validation rollout loss. Between-architecture selection uses the physical development bank, with priority for verified autodiff, then the number of admissible B values, followed by equal-weight forecast and physical compliance. The two selection stages are saved separately.

Fit outputs include the selected checkpoint, optimizer/RNG/scheduler state for resumption, history contract and data identities, metrics at every recorded update and fixed-case forecast GIFs. The same candidate-independent validation episode/time is rendered after update one, every ten validation intervals and at the final budget. Local training metrics and media survive disconnected runs. Specify `--wandb-mode offline` to additionally write W&B sessions, or `online` for direct delivery. Training directories are immutable with respect to the scientific recipe and device; resume the same CLI invocation to continue the existing fit. Optional group scaling sets `wm.group_fraction` in a new config and run directory. Fractions share a seed-stable nested family ordering.

## Validation measurements

The development bank stores native commands and measured successor poses on broad recorded, contact-balanced, perturbed, prefix-interpolated and measured post-prefix query sequences. Rows of a rollout span `n+1` poses and `n` commands. Termination ends a sequence immediately. Errors use Euclidean pusher and block positions and the absolute shortest angular difference in degrees. The comparison includes persistence, causal constant velocity, the archived geometric residual and the archived validation-selected member of the earlier ensemble when those checkpoints are installed. Each historical predictor uses its recorded normalizer. Historical training episodes can overlap new development families, so their measured errors are descriptive comparisons.

The protocol measures endpoints and maximum path errors at 1, K, B, K+B, H, K+H and K+B+L_f commands, also recording longer suffixes and full remaining episodes beginning with the first complete measured history. Report CSVs contain means and quantiles at 0.50, 0.90 and 0.95, plus the raw count above five times the corresponding component cap. The primary table and plots use equal mass for families, then origins within families, then realizations within each origin. Intervals for joint pass proportions resample whole independent families, with 512 deterministic bootstrap draws. A bank with one group has no estimable between-group uncertainty.

Two separate tests probe derivatives. The first compares float64 autodiff to centered finite differences of the learned endpoint, separately along history and native-action directions; the action transform is inside the differentiated function. The second executes nominal and symmetric perturbed commands after restoring the same full physical prefix in all three branches. Direct command derivatives are measured at recorded and perturbed query histories. Prefix derivatives perturb actual executable prefix commands. Native observed endpoint histories contain two XY/angle poses and the last absolute target. Angular increments are wrapped; translation and rotation also have separate response scores. For the combined block response an angular displacement is converted to equivalent displacement at 60 px from the reference point. The physical denominator floor is 0.03 native response units per pixel of command. Near-zero cases retain their measured/predicted magnitudes. Both one-sided physical responses, the centered response and model equivalents are recorded. Any within-branch or between-branch contact change moves a case into the finite-response regime. The check compares both measured perturbed endpoints to their own predictions using the native joint caps. Pusher and last-command derivatives never contribute to the block sensitivity criterion.

Readiness is indexed by exact model hash, normalization, grouped data, H, K, B, follow length and domain. At one step all three p95 components must satisfy 1 px, 1 px and 0.5°, and at least 95% of windows must pass the three caps jointly. Through K+H the joint cap is 2 px, 3 px and 2° on at least 95% of windows. Beyond K+H the follow cap is 3 px, 5 px and 3°. Independently replayed object-contact strata must each meet 90% at the decisive horizons. Stable nonzero actions must attain median cosine at least 0.9 and median relative error at most 0.25, with at least 90% simultaneously above 0.75 cosine and below 0.5 relative error. Each scope requires at least 20 origins and 3 families. A sparse case count is explicitly labeled even when every observation exceeds a cap. Source-domain, query, finite-switch and geometric-scale coverage are graded per B. The production teacher checks the selected model, saved evidence and requested experiment coordinates before loading the frozen map.

## Commands exercised

The fitting jobs originally wrote the checkpoints to `runs/bounded_expanded` and `runs/bounded_longer`. The final `runs/expanded_1200` and `runs/expanded_4800` plans imported those identical checkpoints and executed the additional pair-specific contact replay. The commands below use the final run names and current contact protocol. The fit stage reuses completed verified weights when present.

Run from the repository root with the prepared data names below. The bounded comparison uses all eligible training families and 1,200 updates per architecture. The larger development and full policy-training budgets remain available in the experiment runbook.

```bash
R=artifacts/single_trajectory/runs/expanded_1200
uv run --locked python -m rechunk.single_trajectory plan \
  --run-dir "$R" --root artifacts/single_trajectory/expanded --device cuda \
  --config configs/single_trajectory/bounded_development.yaml
uv run --locked python -m rechunk.single_trajectory world-fit \
  --run-dir "$R" --wandb-mode offline \
  --wandb-project rechunk-pusht-single-trajectory --log-every 100
uv run --locked python -m rechunk.single_trajectory world \
  --run-dir "$R" --wandb-mode offline \
  --wandb-project rechunk-pusht-single-trajectory
uv run --locked python -m rechunk.single_trajectory status --run-dir "$R"
uv run --locked python -m rechunk.single_trajectory world-report --run-dir "$R"
uv run --locked pytest -q tests/test_single_trajectory_world.py
```

The numerical tests independently step the canonical pusher physics and check the analytic two-position formula. An independent native-coordinate plant generates exact simulator-like responses, including action normalization and crossing the angle branch cut. Tests check the complete first/last observation clock, periodicity, input JVPs, simultaneous native criteria, sparse re-contact, B-specific follow-through, family weighting and bit-identical uninterrupted/resumed CPU weights. The initial reduced-GPU smoke additionally paused both candidates after five updates, resumed to twelve, evaluated all native branches, rendered the report and rejected production access. Results from the expanded pool follow.

## Bounded development on the corrected expanded pool

The final measurement uses `artifacts/single_trajectory/expanded`, dataset `73b8dc10aad50f961c7583d7ffe803c234308eb0827a827c4ceceba0ca100673`. A preliminary 1,200-update run on `full_v2` remains in `runs/bounded_development`. That pool contained one sequence later identified as a duplicate within an already shared source family. The final model was fitted from scratch in `runs/bounded_expanded` after deduplication. Results below use this final run, protocol v2 and the fixed development bank.

The final train split contains 14,875 episodes, 1,794,046 transitions and 168 independent families. Those transitions provide 1,779,171 complete one-step windows and 1,379,337 complete 28-step windows with genuine past context. The development bank includes 24 recorded origins in 21 validation families, 24 targeted origins in 11 families and 48 post-prefix query sequences. It records 82,307 native simulator ticks including prefix restoration, 474 usable three-way sensitivity comparisons and six out-of-bounds perturbation attempts. Each budget's independent contact replay consumed a further 91,826 native control ticks. The shared audit payload checksum is `ac30ce1e2ee5ceae47b56b6c9152dd6b4038003bf63867d8b5f3bf3915056691`. Its pair-specific contact masks were pose-verified on 143 of 144 forecast cases and all 1,422 nominal/positive/negative sensitivity curves. One archived recorded contact trace could not be reproduced within tolerance; its measured poses remain useful for forecast errors and its contact stratum is unknown. A total of 32 wall-only positive ticks occurred in forecast curves and zero in these sensitivity curves. Rebuilding with the corrected masks preserved the forecast array hashes and every horizon admission decision. The new production gate requires the signed raw bank, audit and corrected envelope. The learned-map gradient check passed 16 of 16 float64 history/command directions.

| Result at 20 native commands | Pusher p95 (px) | Block p95 (px) | Angle p95 (degrees) | Weighted joint pass |
|---|---:|---:|---:|---:|
| Recorded | 0.000026 | 34.04 | 35.56 | 0% |
| Executed perturbed prefix | 0.000032 | 23.12 | 14.87 | 9.09% |
| Executed interpolation | 0.000032 | 22.8 | 14.8 | 9.09% |
| Contact-balanced | 0.000032 | 22.7 | 15.9 | 9.09% |

The perturbed joint-pass 95% family bootstrap interval is 0–27.27%. Recorded one-step p95 was already 3.82 px and 1.78° for the block, versus one-step limits of 1 px and 0.5°. The two new predictors each trained for 1,200 updates; measured fit times were 10.5 seconds for the residual MLP and 21.8 seconds for the kinematic model on the available RTX 5000 Ada. The selected kinematic update was 1,200, SHA-256 `d10453cf1e758938faadef123b53103a679be4a0b647e00e9b18bcde2fb83be0`. The residual's best validation loss came at update 1,000. Its perturbed 20-command block and angle p95 were 67.1 px and 36.8°. The historical selected member had 16.7 px and 6.65° on these commands, with a different training split.

For B=4 and a 1 px direct edit, three independent sustained-contact origins gave median combined-block cosine 0.890 and relative error 0.500. At 25 px, two eligible origins gave 0.554 and 0.450. Zero of four switches met both finite endpoint caps at 25 px. Larger B values have at most two eligible sustained-contact origins at these scales. The reachable-state values and the hard-cohort sample sizes both prevent admission. All four B values failed; the world command returned status 3, and the production authorization check denied B=4. These errors exceed plausible several-pixel correction gains. No production correction bank is justified by this screen.

The pusher control law matches measured motion closely. Object/contact errors grow substantially even on held-out recorded commands and survive at physically measured query histories. Training progress remained visible near the kinematic update cap. The next comparison is the same two architectures on the same eligible pool and a longer prespecified update budget, together with the fuller development bank needed for contact evidence. If block-error curves plateau, collect more independently reset sustained, switching and rotating interactions using the measured collector, then examine near-identical observed histories with differing physical successors before introducing any longer-history condition.

All six dedicated tests passed, including denial of an aggregate-only or detached contact bank. Rebuilding the report preserved the SHA-256 of the checkpoint, forecast arrays and readiness evidence. All four saved MP4s decoded at 760 × 376 and 10 fps (61, 65, 61 and 65 frames for fixed-random, median, high and worst). The decoded frames show synchronized target coordinates, measured contact flags and the divergence between predicted and observed T poses. The pusher trajectories visibly coincide. The horizon plot connects only prespecified command counts; varying terminal lengths are retained in the CSV. We also inspected the per-magnitude tails, physical response cosines and separate learning curves. Training sessions for both models and a development-screen session with metrics, figures and videos were exercised in offline W&B mode.

## Matched update-budget comparison

We preregistered a second budget of 4,800 updates per architecture after the 1,200-update result. The two resolved configs differ only in `wm.steps`. The two budgets shared byte-identical measured trajectories, raw bank file SHA-256 `3df4690748ab532feff4b980d233c0de3d80ed9d5f51e7c25d8763caccdb27a4`, and byte-identical object-contact banks, file SHA-256 `2e7ace374fe7f39f7bc9a31830923aceaa5b6ccc99b381c217230f0cf1a52328`. For both architectures, validation loss was exactly equal across the two runs at every one of the 13 common checkpoint measurements (update 1 and every 100th update through 1,200).

The longer fit selected the kinematic checkpoint at update 4,700, SHA-256 `5baa02f015c4f7aca5fddfa812afa1ce493c4bafd13bb893ae09a21e762c6a54`. Its best weighted validation rollout loss fell from 0.004771 to 0.001079. The longer residual fit selected update 4,800 and reduced loss from 0.016187 to 0.013064. The fits took 81.7 and 29.7 seconds respectively on the same GPU. Both completed the scheduled budget.

| Measured validation sequences | Block p95, 1,200 → 4,800 (px) | Angle p95, 1,200 → 4,800 (°) | Joint pass rate, 1,200 → 4,800 | Paired improvement, 95% interval (percentage points) |
|---|---:|---:|---:|---:|
| Recorded, 20 commands | 34.04 → 17.39 | 35.56 → 11.41 | 0% → 21.43% | +7.14 to +39.58 |
| Perturbed prefix, 20 commands | 23.12 → 13.42 | 14.87 → 6.34 | 9.09% → 41.67% | +10.61 to +57.58 |
| Contact-balanced, 20 commands | 22.71 → 14.24 | 15.86 → 6.68 | 9.09% → 43.18% | +12.88 to +56.82 |
| Measured post-prefix query, 16 commands | 25.65 → 15.40 | 16.52 → 4.91 | 9.09% → 25.76% | +2.27 to +32.58 |

The paired intervals were computed from the same case IDs. Within each family, average the casewise change in passing the three caps jointly, with equal mass per distinct source episode/time. Sample the resulting family means with replacement 4,096 times (NumPy PCG64 seed 9749); the endpoints are the 2.5% and 97.5% quantiles. The sample sizes remain 21 broad and 11 targeted families. The historical selected member had 16.7 px and 6.65° perturbed tails on the same inputs. Its historical split differs from the expanded protocol.

At B=4, sustained direct edits now had combined block median cosine 0.990 and relative error 0.176 at 1 px (three independent origins). At 25 px, the two nonzero origins yielded 0.987 and 0.183. Both finite switch endpoints passed in zero of four cases at 25 px. Autodiff passed all 16 directions. Longer training improved held-out block accuracy substantially, but none of B=4, 8, 12 or 16 was admissible. All measured passes remain far below the required 95% through K+H. The physical screen measures too few independent origins for the stable hard-cohort claims. The residual mismatch cannot be attributed uniquely to hidden state from these data. The next development run can use the existing 25,000-update budget with the larger predeclared physical bank; evidence should include sample sizes in the switching, rotating and sustained-contact cohorts before changing model inputs.

The longer job used the same CLI stages, with the following run and config. `world` generated its report and returned exit status 3. `world-report` rebuilt the plots and videos from saved outputs.

```bash
R=artifacts/single_trajectory/runs/expanded_4800
uv run --locked python -m rechunk.single_trajectory plan \
  --run-dir "$R" --root artifacts/single_trajectory/expanded --device cuda \
  --config configs/single_trajectory/bounded_longer.yaml
uv run --locked python -m rechunk.single_trajectory world-fit --run-dir "$R" \
  --wandb-mode offline --wandb-project rechunk-pusht-single-trajectory --log-every 100
uv run --locked python -m rechunk.single_trajectory world --run-dir "$R" \
  --wandb-mode offline --wandb-project rechunk-pusht-single-trajectory
uv run --locked python -m rechunk.single_trajectory status --run-dir "$R"
uv run --locked python -m rechunk.single_trajectory world-report --run-dir "$R"
```
