# World models and corrective teachers

## Tracking a world-model fit

The standalone trainer and the four presets in `configs/world_model/` enable W&B. The default project is `rechunk-world-model-forecasts-20261126`. Run from the repository root using the existing prepared data and a W&B login.

```bash
# Full Push-T training split, residual state MLP
uv run --locked python -m rechunk.models.fit

# Scratch image encoder and latent dynamics, same split and project
uv run --locked python -m rechunk.models.fit --config configs/world_model/lewm.yaml
```

The state preset uses CUDA, batches of 256 and a 20,000-update cap with validation every 500 updates. The trainer also logs at update 1, halfway, and at the final update or a saved interruption. Specify `--device cpu` to use a CPU, `--seed 20` for another initialization, or `--val-every 100` for more frequent measurements. For the generic-DINO preset include `uv run --locked --extra generic-pretraining`. The ensemble opens one W&B run for each bootstrap member and groups the five runs together.

| W&B history key | Measurement |
| --- | --- |
| `train/prediction_loss` | Predictive loss of the optimizer minibatch used at the logged update, before the update. |
| `validation/prediction_loss` | The same loss and rollout length on a fixed set of held-out windows, measured after the update and averaged over windows. |
| `prediction_horizon` | Number of native commands in those two losses. The state preset uses one command during the first 500 updates and two thereafter. |
| `train/total_loss` | Full optimizer objective. The visual models also log their real-frame pose-readout loss, and scratch LeWM logs SIGReg regularization. |
| `validation/pose_rms_h01`, … | Decoded normalized-pose RMS by forecast horizon. `validation/mean_pose_rms` is the checkpoint-selection score. Each native command spans 0.1 s. |
| `forecasts/ep…-t…` | Animated comparison of the recorded trajectory and the model’s recursive pose forecast under identical recorded commands. Update the W&B media panel’s step selector to watch the same case at another checkpoint. |

For a deterministic state model, prediction loss is normalized pose MSE. For a probabilistic state model it is the training likelihood loss. For visual models it is latent-prediction MSE, with the pose readout and regularizer reported separately. Compare visual and state models using the decoded pose metrics. The GIF uses only the initial observed context as model input and defaults to one fixed validation case and 16 forecast commands. To change the media budget, set `wandb: {gif_cases: 2, gif_horizon: 32}` in a copy of the model YAML.

The CLI prints the selected checkpoint path. Its directory contains `curve.json`, `wandb-run.json`, and local copies of each forecast GIF and its native pose/command arrays. Repeating the same invocation resumes an interrupted fit or reuses its completed checkpoint. For a new fit under identical settings, pass an unused `--out` directory. The `train(dataset, config, output)` Python entry point honors the same YAML tracking settings. The historical pilot and confirmation manifests keep their original logging configuration.

Use `--mode offline` to write the W&B history and media locally. The SDK prints the directory to pass to `uv run --locked wandb sync <offline-run-directory>`. Following an offline resume, the most recent segment includes the earlier recorded metrics and GIFs. Use `--mode disabled` for a local fit with tracking switched off.

The first tracked Push-T state MLP (seed 19, all 185 training episodes) stopped at update 11,000. Validation selected update 7,500 using the mean pose RMS over ten commands. The run has 23 matched train/validation loss entries and 23 forecast GIFs for validation episode 56 at command 65. [W&B run](https://wandb.ai/ricvalp/rechunk-world-model-forecasts-20261126/runs/2a3e21522b3d) · [Selected-checkpoint forecast](../artifacts/checkpoints/rechunk-world-model-forecasts-20261126/pusht/state-s19-b97e4aab00b4/forecasts/step-007500/ep056-t0065.gif)

## Full-episode Push-T forecasts

Each learned transition advances one 0.1 s command. All five evaluated checkpoints use a history of length two. The state models take the previous and current measured pose, the previous command and the current command. LeWM and the frozen-DINO model take two image embeddings and the same commands, advance a learned latent state, and decode it to a pose. At the first observation, the history repeats that observation and pads the missing previous command with zero in normalized coordinates.

The evaluation uses every measurable transition in every original validation episode. **Open-loop** predictions start once at the first observation, consume the recorded expert commands in order, and feed each predicted pose or latent back into the model. **One-step** predictions restart from the measured history before each command. Both are scored against the same next pose. The initial observation is excluded from scoring. The final archived command has no measured successor.

Run all saved checkpoints on this checkout, or evaluate one of your own fitted checkpoints with the same references:

```bash
uv run --locked --extra generic-pretraining python -m rechunk.models.trajectory_eval
uv run --locked python -m rechunk.models.trajectory_eval --checkpoint artifacts/checkpoints/rechunk-world-model-forecasts-20261126/pusht/state-s19-b97e4aab00b4/selected.pt
```

The first command uses the checkpoint paths in `configs/experiments/trajectory_forecasts.yaml`. For a fresh checkout, train a model first and use the single-checkpoint command with the printed path. Include the generic-pretraining extra for a DINO checkpoint. The evaluator prints the local HTML index and W&B run URL. `--mode offline` keeps W&B media locally and `--predictions-only` saves just the numerical forecasts. Matching checkpoint and dataset hashes let subsequent invocations reuse the arrays.

To evaluate an ensemble during training, pass its run directory. CPU evaluation leaves the GPU available for fitting. For example, from the repository root:

```bash
uv run --locked python -m rechunk.models.trajectory_eval \
  --ensemble-run artifacts/checkpoints/rechunk-world-model-forecasts-20261126/pusht/ensemble-s20-536ffb6d849f \
  --device cpu
```

After the first validation check, the evaluator can select the lowest recorded validation rollout score across the members trained so far. It copies those weights into an immutable snapshot, prints the member and update, and evaluates all validation episodes. You can repeat the command during fitting to evaluate a new best. Once training finishes, the same command uses the ensemble's final selected checkpoint.

The executed comparison covered 10 episodes, 1,140 recorded transitions and episode durations of 6.6–15.4 s. The table gives Euclidean error of the block origin in the original 512 px arena. The first two columns average over time within each episode, then weight the ten episodes equally. The last column compares the final forecast and measured block position of each episode.

| Checkpoint or reference | One-step mean (px) | Open-loop mean (px) | Open-loop final (px) |
| --- | ---: | ---: | ---: |
| State MLP, seed 19 | 0.58 | 45.99 | 52.33 |
| State MLP, seed 17 pilot | 1.84 | 46.40 | 54.23 |
| Bootstrap ensemble, selected member | 1.66 | 39.34 | 46.95 |
| Scratch LeWM | 28.66 | 51.48 | 26.18 |
| Frozen DINO + learned dynamics and pose readout | 35.96 | 78.10 | 75.89 |
| Persistence | 1.44 | 52.92 | 98.14 |
| Constant velocity | 0.37 | 52.92 | 98.14 |

For the seed-19 MLP, mean open-loop block error grew from 0.70 px after the first command to 13.29 px at 1 s, 37.73 px at 3.2 s and 56.04 px at 6.4 s. All ten episodes contribute at each of those leads. The pusher itself stayed within 0.43 px on average across the rollout. Constant velocity estimates zero initial motion from the repeated first observation and consequently tracks persistence in this open-loop protocol. Both visual-model errors include their learned pose readout. These measurements evaluate the saved checkpoints on expert action sequences. Their training budgets differ and validation also informed checkpoint selection. [Full curves and episode gallery](../artifacts/reports/trajectory-forecasts-03b508587ef7/index.html) · [W&B evaluation](https://wandb.ai/ricvalp/rechunk-world-model-forecasts-20261126/runs/traj-a4cd0d3c83641dd42083)

## Dynamics and model selection

All learned transitions operate at the native 0.1 s control interval. A model receives the last L measured observations, L−1 issued commands and the next native command. Policies use the same pose encoding. Each bootstrap member fits its own resample of whole training episodes. Its identity stays fixed through a rollout. The central ensemble option selects the single member with the lowest validation forecast error. The standalone state model can also serve as central predictor with a separately fitted ensemble for disagreement.

The residual SiLU MLP predicts four standardized linear-coordinate increments. For Push-T it additionally rotates the input unit orientation by a predicted angular increment. The optional probabilistic head uses diagonal Gaussian linear-coordinate losses and a von Mises angular likelihood. The training objective unrolls the requested number of native transitions without inserting true intermediate observations. The toy linear reference fits an affine delta model to measured train-only transitions. Its design contains normalized current state, normalized command and a bias. The diagnostics persist design rank, singular values and condition number. Analytic toy coefficients live in a distinct evaluation-only reference.

## Visual representations

The scratch LeWM adaptation trains a compact convolutional encoder that retains spatial layout and a causal action-conditioned latent predictor. The loss combines action-conditioned latent prediction with SIGReg. Per-time unit random projections compare the empirical characteristic function against the standard Gaussian using 17 quadrature points on [0,3], a Gaussian window and an Epps–Pulley batch-size multiplier. By default this implementation samples 128 projections, compared with 1024 in the source. A separate pose MLP learns from real training-frame embeddings using stopped encoder gradients. Every validation interval measures the recursive decoded forecast from actual starting frames. The chosen checkpoint minimizes average normalized validation pose RMS over the evaluation horizon. A visual teacher retains its own predicted latent context across the prefix, optimization and follow-through. [LeWM source at the adapted revision](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac)

The generic-image-pretraining comparator freezes DINOv2 ViT-S/14, trained with LVD-142M, including its patch embeddings. A fixed pooled 2×2 patch grid supplies latent targets. The action-conditioned dynamics predictor and pose readout train on the same permitted Push-T episodes as the scratch model. The fixed grid and compact action-conditioned MLP reduce computation relative to the original patch-token transformer. Use the optional dependency group `generic-pretraining`. The exact repository revision in the model configuration pins the encoder and its fixed image preprocessing. This group has a separate configuration. [Encoder weights](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [DINO-WM source](https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c) · [JEPA-WMs source](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0)

Real and recursively predicted images in the visual review are decoded with one frozen, train-only linear ridge RGB readout per encoder checkpoint. The saved case includes held-out real-frame reconstruction MSE and pose errors beside autoregressive RGB and pose errors. Recorded camera images and learned renderings have separate panels.

## Counterfactual targets

The teacher tracks the full terminal history and the following L_f observations. It averages over coordinates and observation times and penalizes the mean over B of the squared Euclidean standardized command change. The rejoining score G excludes the edit penalty. The unchanged expert initialization participates as a candidate in every solver. For gradient optimization, native-unit projected Adam uses the same fixed predictor at every iteration. CEM uses a local seeded generator and includes both the expert initialization and the current incumbent in each population. First project onto the native action set, then move toward the legal reference along the connecting segment until the per-step edit falls within its Euclidean ball. Convexity keeps every point on this segment legal. The projection is a feasible retraction; it need not return the nearest point of the intersection.

Support queries index paired histories and next commands from complete measured training transitions and include the history commands in their matched temporal slots. For each indexed point and query, concatenate normalized features, then divide the Euclidean distance by the square root of the dimension. Validation pairs query the training index. A versioned calibration stores numerical support limits and, when enabled, per-horizon ensemble spread limits. The ensemble rolls the entire prefix separately in each member. Its gain compares optimized and unchanged continuations from that same member’s own post-prefix history. Batches of candidate actions never introduce measured simulator outcomes into training.

The teacher logs overlapping rejection reasons and sequential surviving counts. Its support rule checks all issued prefix, corrective and follow-through commands on the corresponding predicted histories. Intermediate trials carry separate support diagnostics for sampled iterations. For the toy, collision clearance is measured on swept predicted segments and workspace bounds include the robot radius. Near-zero unchanged error is reported as `already_adequate`. A failed solver search cannot certify that a feasible rejoin is impossible.

Both solvers record forward transition counts. Adam additionally reports transition-equivalents differentiated through in the backward pass. Runtime includes optimizer overhead. Peak RSS and CUDA memory are process high-water marks. Signal checkpointing occurs after the current optimizer update. Restarts restore the exact optimizer and RNG states, model and dataset identities, and validation-cohort definition. Floating-point nondeterminism can arise from hardware and kernels on other accelerators.

## Visualizing a corrective target

### Compare trained W0 and R proposals

This command creates one gallery with a corrective target for each policy, using the same validation episode, starting observation, world model, sampling seed and optimizer settings.

```bash
run_dir=artifacts/checkpoints/pusht-revision-100ep-every10k
uv run --locked python scripts/visualize_corrective_targets.py \
  --ensemble-run artifacts/checkpoints/rechunk-world-model-forecasts-20261126/pusht/ensemble-s20-536ffb6d849f \
  --policy-checkpoint "$run_dir/R/best.pt" \
  --policy-checkpoint "$run_dir/W0/best.pt" \
  --episode 204 --t 32 --h 32 --k 8 --b 16
```

Use one `--policy-checkpoint` to visualize only that policy. The script pins each `best.pt` to the best available closed-loop snapshot when it starts. Each case records the exact checkpoint path, hash, optimizer update, sampled plan, and input cache. The script prints the gallery path when it finishes.

At demonstration step 32 (figure step 0), each policy proposes its own 16 native actions. W0 samples with an empty cache. R samples on the recorded histories at steps 0, 4, …, 32, carrying its 12 unused actions from each plan into the next decision. Choose a `--t` on R's trained decision interval. The recorded observations and prior expert actions supply the history for both policies.

Here `--k 8` executes the first eight actions of each proposal. Omit `--k` to use the checkpoints' trained interval (four actions here). The original policy line ends at relative step 16. With the command above, the teacher starts a new `--h 32` target at step 8, optimizes `--b 16` actions to rejoin the expert at step 24, and copies 16 expert actions through step 40. The two policies have independent correction anchors because their issued prefixes differ.

### Artificial proposals

Run the standalone diagnostic on a Push-T world-model checkpoint. This command uses seed 20's completed bootstrap member 0 at its best validation update.

```bash
uv run --locked python scripts/visualize_corrective_targets.py \
  --checkpoint artifacts/checkpoints/rechunk-world-model-forecasts-20261126/pusht/ensemble-s20-536ffb6d849f/member_0/selected.pt \
  --h 32 --k 8 --b 8
```

The script prints a local HTML gallery with animations, action plots and the native-coordinate records. Set `--h` to the length of each chunk, `--k` to the number of artificial actions to execute, and `--b` to the number of corrective actions to optimize. To compare settings with the same prefix, use `--k 8 --case 8 32 --case 16 32 --case 32 64`. These are also the defaults when you omit all three horizon flags. Use `--amplitude` to change the artificial perturbation in pixels or `--ensemble-run` and its directory to use the best available bootstrap member, including during a fit.

**Step 0 in every visualization is the start of the artificial prefix.** The correction starts at step K, the rejoin target is the observation at step K+B, and the final observation is at step K+H. For H=32, K=8, B=8, the prefix commands are 0–7, the optimized commands are 8–15, and the copied expert commands are 16–39. Command 15 produces observation 16, where rejoin error is measured.

`--episode` and `--t` choose the source recording and the demonstration step shown as step 0. The defaults use validation episode 56 and source step 16. The original recording must contain a measured observation at `t+K+H`. The selection function `select_validation_contact_anchor(ds, K=8, H=64)` reproduces the default choice from recorded contact and subsequent block motion. [Anchor selection and simulator replay](../src/rechunk/evaluation/corrective_example.py)

A seeded smooth displacement of the demonstration's commands supplies the artificial proposal. Starting from the recorded history at step 0 on the visualization clock, the world model executes K artificial commands. The projected Adam optimizer starts from the resulting predicted history and adjusts B commands to match the expert **history** at step K+B, with an additional two-step follow-through for the default settings and an action-edit penalty. The original proposal spans H commands from step 0. The replacement target spans H commands from step K.

The unchanged comparison resumes expert commands from the **same predicted history** as the correction. The physical comparison replays the original simulation to the anchor, executes the same artificial prefix, and compares those same continuations from the resulting physical state. These examples are visualization records. Production training and label acceptance retain their own horizon and support rules. [Teacher optimizer](../src/rechunk/teachers/optimization.py)

In this example, the model predicted a smaller block-position error at the requested rejoin time for all three corrections. In the simulator, the eight-action correction reduced this error from 7.63 to 0.89 px. For 16 actions it grew from 7.77 to 11.21 px, and for 32 actions it grew from 11.48 to 12.93 px. The three settings target different times of this single demonstration. [Animated gallery with exact target commands](../artifacts/reports/corrective-examples-14dd3386c5fd/index.html)

For a sustained push, use `--episode 204 --t 32` with the same checkpoint. In the recording, contact starts two commands into the prefix and the block moves 134 px from the start of the 16-command correction to its rejoin target. At that time, the unchanged expert commands gave 21.88 px block-position error in the simulator and the optimized commands gave 13.66 px. [Episode 204 gallery](../artifacts/reports/corrective-examples-9ae03fada2ca/index.html)

## Executed state sensitivity screen

The dedicated one-seed Push-T screen ran seven 1,800-update state MLP fits, one axis at a time. For each of the 40/90/full nested sets it fitted a separate normalizer and learned all coefficients on that subset. The 72 fixed validation anchors span all ten validation episodes. Ten-step error for L=2 and L=8 was 19.44 and 16.32 block units respectively, with 10.57° and 8.28° angular error. Pusher error rose from 0.72 to 1.49 native units. Rollout supervision lengths of 1, 2 and 4 yielded block errors of 18.96, 19.44 and 19.47. The report includes all seven learning curves, native forecast curves and nine matched-checkpoint MP4/GIF pairs. [Screen report](../artifacts/reports/pusht-state-local-screen-v1-3d359bb44858/index.html) · [Frozen screen manifest](../artifacts/manifests/pusht-state-local-screen-v1-3d359bb44858/plan.json)

```bash
uv run --frozen python -m rechunk.models.screen plan
uv run --frozen python -m rechunk.models.screen fit
uv run --frozen python -m rechunk.models.screen report
```

## Executed generic-pretraining pilot

A separate one-seed comparator used 160 updates, batch size 8, native-step L=2 and the original 185 training episodes. It downloaded the official generic DINOv2 ViT-S/14 encoder. The safetensors SHA-256 is `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`. The task-specific predictor and pose readout used random initialization. At ten commands, the 24 fixed cases yielded episode-weighted mean pusher error 71.63, block error 44.81 and angular error 41.50°. Decoding the corresponding real held-out frames gave errors of 51.21, 32.56 and 41.81°. The inaccurate observation readout limits interpretation of the latent prediction result. No secondary corrective students were trained on this comparator. [Generic-feature report and clips](../artifacts/reports/generic_image_pretraining/generic-dinov2-feature-pusht-v1-456589df22a1/index.html) · [Pretraining manifest](../artifacts/manifests/generic-dinov2-feature-pusht-v1-456589df22a1/plan.json)

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/rechunk-generic-venv
uv run --frozen --extra generic-pretraining python -m rechunk.models.generic_pilot plan
uv run --frozen --extra generic-pretraining python -m rechunk.models.generic_pilot fit
uv run --frozen --extra generic-pretraining python -m rechunk.models.generic_pilot report
unset UV_PROJECT_ENVIRONMENT
```

## Visual forecasts and empirical reliability

For each scratch visual checkpoint, compare recorded RGB, decoded held-out real features and decoded recursive predictions. The nine clips share a case list fixed before viewing forecast metrics. The separate reliability analysis excludes each query's reference episode when estimating validation-calibrated 90th-percentile central error within spread bins. Physical frequencies are also grouped by source, native lead, reference motion phase and command distribution. These diagnostic envelopes never influence label acceptance. [Scratch visual gallery](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/visual_review/index.html) · [Physical reliability](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/reliability/index.html)

```bash
uv run --frozen python -m rechunk.models.visual_review --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json
uv run --frozen python -m rechunk.models.reliability --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json
```

## Same-branch counterfactual comparison across model families

The model comparison reuses 64 verified Push-T physical audit cases from ten original validation episodes. For each case and command variant, all models predict the archived actual command sequence from the same pre-prefix observations. Source A uses the original recorded camera context. Source B requires a saved marker-free camera context from the development rollout. The secondary analysis fitted no parameters and issued zero new simulator commands.

At ten commands, the state model's episode-weighted block error increased from 15.31 native units under the recorded commands to 16.70 under a fixed-direction 20-unit prefix change. On the archived optimizer branches, the state MLP, selected bootstrap member and scratch LeWM errors were 16.43, 16.04 and 34.16. The separate generic DINOv2 pilot yielded 42.61. The state predictor had 17.01 units of error on 52 moving endpoints and 14.18 on 12 stationary endpoints. Actual motion is defined as at least one native unit of displacement from the physical anchor. The mean joint support distance immediately before the tenth optimizer command was 0.141 on actual reached histories and 0.158 on the central model's predicted histories. The same commands evaluated on scratch LeWM's predicted histories yielded 0.189. The report provides signed native direction and applied-perturbation diagnostics; directions were set per case, so source-case mix limits directional inference. [Paired counterfactual measurements and six synchronized videos](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/physical_model_comparison/index.html) · [Frozen parent checkpoints and budget](../artifacts/manifests/pilot-63fcf6f1f574/physical_model_comparison/plan.json)

```bash
UV_PROJECT_ENVIRONMENT=/tmp/rechunk-generic-venv uv run --frozen --extra generic-pretraining \
  python -m rechunk.models.counterfactuals \
  --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json \
  --generic-plan artifacts/manifests/generic-dinov2-feature-pusht-v1-456589df22a1/plan.json
```

Non-finite prefix states, invalid generated numerical values and failed numerical optimizations produce a rejected attempt with a failure stage and null corrective target. A previously verified finite incumbent can survive a subsequent gradient failure. Where the initial model forecast is usable, its unchanged objective stays in the record. At a verified evaluation anchor, an unavailable learned correction leaves the paired gain undefined. Physical unchanged or exact-reference branches with valid issued commands still run. The case index records partial and omitted branches explicitly. Conditional empirical calibration with failed numerical cases is unavailable for filtering. Developer errors such as mismatched horizons and wrong dataset parents still stop the affected computations.

## Read-only artifact integrity

`scripts/local/verify_outputs.py` checks every completed stage and its dependency hashes, original dataset payloads, split membership, normalizer parents, and versioned calibration inputs. It independently recomputes validation joint-support thresholds using train-only neighbors. It verifies accepted examples byte-for-byte against attempted records and independently replays the original/synthetic anchor sampling streams for matched students. It follows relative HTML links and decodes representative MP4 frames and GIF metadata. Final results require a matching frozen selection receipt. The verifier prints failures without repairing artifacts.

```bash
uv run --frozen python scripts/local/verify_outputs.py \
  --plan artifacts/manifests/smoke-29c9c4c0b02d/plan.json \
  --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json
```

The axis verifier follows each declared development parent and validates inherited stage outputs against that producer. For shared policy evaluations it checks each reused base rollout record after resolving its relative path. It checks same-cohort draw traces for unchanged-target and mixture comparisons. Every saved attempt must contain the frozen proposal's original full chunk, source cache, sampling seed and producer hash. Supply the suite manifest to check every finished axis and list any unfinished ones.

```bash
uv run --frozen python scripts/local/verify_outputs.py \
  --plan artifacts/manifests/confirmation-cbc1f1218048/plan.json \
  --completed-axis-suite artifacts/manifests/policy-axes-92cc9aec3c26/suite.json
```
