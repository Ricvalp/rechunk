# Policy training and comparisons

All policies consume the same causal history. Physical observations are encoded through the active training-split normalizer. History inputs concatenate observation slots, previous-command slots, then the per-slot validity masks. At L=2 on Push-T this gives 14 measured features and three mask bits. Each target consists of exactly H future native commands beginning at the decision clock. The first and last registered anchors are 0 and the last multiple of K that still admits H commands within the same episode. All four internal methods use uniform sampling with replacement over this same population. Longer episodes therefore supply proportionately more decisions.

## Train W0 and R on Push-T

Run these from the repository root with the prepared Push-T dataset and a W&B login. On a fresh checkout, prepare the data once with `uv run --locked python -m rechunk.data prepare --task pusht`.

```bash
uv run --locked python -m rechunk.policies.fit W0 --run-dir artifacts/checkpoints/pusht-revision-100k
uv run --locked python -m rechunk.policies.fit R  --run-dir artifacts/checkpoints/pusht-revision-100k
```

Run W0 first. It starts from random weights and trains on expert action chunks from all 185 training demonstrations. R initializes from the exponential moving average (EMA) of the final W0 weights and starts a fresh optimizer. Its inputs include the unused suffix of its own previous plan, generated at demonstration histories. Its targets are still expert actions. Both stages train for 100,000 optimizer updates each, with H=16, K=4, batch size 64 and seed 17.

Every 5,000 updates, a separate CPU process loads a fixed EMA snapshot and runs 16 nominal episodes in the Push-T simulator. Both stages use the same reset seeds, 81000 through 81015. Each episode ends on success or after 300 native commands. Training continues while the worker processes its queue. The command waits for any pending evaluations after the final optimizer update.

W&B uses project `rechunk-pusht-policy-training` with one run per stage. It logs `train/flow_loss` at the first update, every 100 updates, and at completion. Find success rate, mean final and peak overlap, and a rollout GIF from the first fixed reset under `closed_loop/`. Each simulation result is plotted at the update that produced its weights. Use `--project NAME` to select a different project or `--mode offline` to record locally.

Each stage writes its outputs under `W0/` or `R/`.

- `best.pt` points to the checkpoint with the highest success rate so far. Ties favor higher mean final block–goal overlap, then the earlier update. `best.json` records the score and update.
- `last.pt` points to the latest saved training state and lands on update 100,000 at completion. Repeating the same command restores the stage, including R's generated cache bank, and completes outstanding evaluations. Choose a new `--run-dir` to start another experiment.
- `periodic/step-010000.pt`, `step-020000.pt` and subsequent checkpoints are saved every 10,000 updates.
- `closed_loop/results/` holds per-checkpoint and per-reset scores. `closed_loop/episodes/` contains the individual rollout records and GIFs.

To initialize R from the simulation-selected W0 weights, add `--warm-start artifacts/checkpoints/pusht-revision-100k/W0/best.pt` to the R command on its first launch. To change the schedule, use `--steps`, `--eval-every` and `--checkpoint-every`. The final update is always evaluated. `--eval-episodes` controls the number of fixed resets and `--eval-threads` controls the worker's CPU thread limit (default 2).

## Shared backbone and objectives

All methods share an original conditional temporal 1-D U-Net. The three channel widths are w, 2w and 4w. Average pooling downsamples the action sequence, interpolation restores its exact length, and skip connections join resolutions. Each block conditions on the full causal history and the sinusoidal embedding of computational time. All methods receive the same five action channels (current two-dimensional iterate, two cache channels and one validity channel), at every temporal position. F, W0, F+C and DP set the three cache-related channels to zero. Parameter counts match exactly within a given width.

The flow objective uses a straight conditional path from the noisy cache to the supervised future action chunk. Invalid source positions use a standard Gaussian. Valid positions use the cached normalized command plus 0.1 times the same Gaussian draw. The regression target is the full target minus the sampled source. Euler integration makes exactly M calls and updates every position. The sampler decodes and projects its emitted chunk to native action coordinates before execution, caching or training a teacher. [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)

The external control combines a separate Gaussian diffusion objective, the shared U-Net and a deterministic DDIM sampler. Training samples one of 100 noise levels uniformly. A cosine cumulative signal schedule uses offset 0.008 and caps each noise variance at 0.999. The network predicts the velocity parameterization, which keeps the clean-sample estimate finite at low signal-to-noise ratios. DDIM follows M evenly spaced rounded integer intervals, including the transition to time zero. An M of 8 means eight denoiser calls. Forecast horizon H begins at the current decision in this implementation. The matched-state adapter differs from published image/keypoint and observation-offset evaluations. [Diffusion Policy](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/policy/diffusion_unet_lowdim_policy.py) · [DDIM](https://arxiv.org/abs/2010.02502) · [Cosine schedule](https://arxiv.org/abs/2102.09672)

## Training lineage and sampling

W0 and DP start from random initialization. Each internal post-W0 branch starts from the same completed W0 EMA parameters and a new AdamW optimizer at a fixed learning rate. During each stage EMA decay is capped by the number of updates observed. The selected weights are the EMA at the prescribed last step. The experiment profiles specify bounded stage lengths. The YAML files under `configs/policy/` supply a separate longer training recipe. The 50,000-update diffusion template matches the 10,000+40,000 flow budget. Each optimizer update supervises exactly one batch of decisions.

R and R+C periodically freeze the current EMA to build a source bank. For every training episode, the producer starts at the true first observation with an empty cache, samples a full projected chunk, and retains its positions K through H−1. At t+K it receives the recorded history and that retained suffix. Independent episodes batch together. Noise depends only on the bank seed, episode ID and decision time. Original histories and targets always come from the demonstrations. The bank stores normalized retained commands in deterministic anchor order. The checkpoint records its contents, producer-state digest, seed, creation update and data hashes. A separate production proposal call reconstructs all source chains for the requested episodes with the explicitly named completed R EMA.

Corrective students verify the accepted manifest's SHA-256, parents, episode membership, task-data hashes, horizons and payloads. They sample exactly the same saved rows with the same independent ID stream. Twenty-five percent of targets come from accepted examples by default. Cumulative integer rounding implements other fractions without silently dropping sparse mixture components. The original and synthetic draw streams each have their own RNG. Baselines draw more original examples because they use the entire target budget on originals. Empty accepted sets raise `NoAcceptedLabels`. R+E uses the accepted rows' unmodified recorded targets to control for predicted-history augmentation. The manifest records realized target counts and how often every sampled accepted example was used.

## Callable interfaces

The stage planner supplies parent paths and checksums. The standalone Python API supports the same operations. The following assumes a prepared artifact root and a cheap `cfg` with `method, seed, steps, batch_size, width, H, K, L, M, device`. All paths name specific runs.

```python
from pathlib import Path
from rechunk.data import Dataset
from rechunk.policies import train_policy, load_policy, generate_proposals

root = Path("artifacts")
ds = Dataset.open(root, "single_route")
out = root / "checkpoints" / "example"
cfg = dict(seed=17, steps=3, batch_size=8, width=16, H=16, K=4, L=2, M=2, device="cpu")
warm = train_policy(ds, {**cfg, "method": "W0"}, out / "W0")
fresh = train_policy(ds, {**cfg, "method": "F"}, out / "F", warm_start=warm)
revision = train_policy(ds, {**cfg, "method": "R"}, out / "R", warm_start=warm)
diffusion = train_policy(ds, {**cfg, "method": "DP", "steps": 6}, out / "DP")

rows = generate_proposals(ds, revision, [(ds.split["train"][0], 4)], seed=120)
p = load_policy(revision, ds)
```

`train_policy(..., labels=path)` expects a teacher-produced accepted manifest or its containing directory. `train_policy(..., resume=True)` requires identical configuration and parent checksums. SIGUSR1 and SIGTERM request a checkpoint after the current optimizer step and exit with code 75. The serialized state includes every RNG used by sampling/training, counters, optimizer, constant scheduler, live network, EMA and current versioned cache bank. Single-threaded CPU restart equivalence is tested bitwise. GPU kernels may differ across driver and device configurations. The checkpoint and sibling `manifest.json` contain the training curve, timings, parameters and parent lineage.

The inference call `p.sample(features, native_cache_or_None, noise, M)` accepts single or batched arrays and emits a projected native chunk. The runner supplies explicit Gaussian draws; paired nominal/disturbed runs reuse the same draws up to their divergent histories. Each call holds its planned native suffix in the cache while appending the actually issued command to history. Capture solver iterates for a single decision with `policies.diagnostics.generation_trace`. It returns the source, every pre-projection iterate in normalized and native coordinates, and the emitted projected chunk.

`evaluate_student` takes held-out teacher rows and an optional map from example IDs to independently audited actual histories. It fixes cache and noise across both input histories and reports native command RMSE across the first B decisions and across source episodes. Optional forecast/verified-branch callbacks evaluate rejoin metrics. `paired_contrasts` groups by environment, budget, disturbance and pipeline seed. Its conditional percentile intervals resample matched initialization IDs only. Across-seed results preserve each seed's actual contrast.

## Bounded horizon and corrective-target controls

Generate the one-factor suite from the immutable primary development plan.

```bash
python -m rechunk.policies.pilot_axes --dry-run --parent-plan artifacts/manifests/pilot-63fcf6f1f574/plan.json
```

Planning also works on a clean root with `--root /path/to/artifacts --dry-run`; it first writes the parent plan specified in `configs/experiments/policy_axes.yaml`. Each child lists every stage, dependency and resource cap. `suite.json` records the exact parent checksum, paths to the resolved child YAML and plans, per-child estimates, aggregate bounds and the measured timing basis. Run a named child via `python -m rechunk run --plan <child-plan>` after preparing original data and executing its explicitly named parent stages.

Only Push-T and pipeline seed 17 enter the initial axis screen. H takes 8 or 32 at K=4. K takes 2 or 8 at H=16. For K=2, B=2 preserves B≤K; that comparison changes both execution and correction horizons. The two lower M configurations train matching cache and proposal generators at M=2 or 4. Each axis reuses the identical development-selected dynamics checkpoint and refits horizon-dependent components. It generates new targets, ensembles' disagreement calibrations and frozen proposal chains. The M comparisons share W0. Lower-M performance of the original M=8-trained policies remains a separate inference-only curve.

The unchanged-target control adds one reviser, R+E. Its cache, predicted history, example IDs, mixture, shared warm start, post-W0 budget and acceptance cohort match R+C exactly. Only the saved supervised chunk changes to the unmodified expert future. The mixture child trains fresh/revision pairs at 10% and 50% on the same accepted examples as the parent 25% controls. Control children reuse explicit, checksum-verified original pilot rollouts on matching initialization IDs and perform fresh physical and student evaluations for the extra students. The protocol remains in development; final evaluation cases stay reserved for separately frozen plans.

### Completed unchanged-expert-target control

On Push-T development seed 17, R+E and R+C used the same warm-start and accepted-file SHA-256 values, entire sampled-ID sequence and per-example multiplicities. Each trained on 57,600 original and 19,200 synthetic decisions after the shared 51,200-decision warm start. The 79 accepted examples came from 74 training episodes. At M=8 each scored 0/12 nominal and 0/12 disturbed successes. Mean terminal overlap was 0.223 for R+E and 0.107 for R+C under nominal execution, and 0.167 and 0.193 under disturbance. At the same 64 preselected validation teacher queries, first-four-command RMSE to the optimized teacher under predicted-history conditioning was 47.39 native units for R+E and 47.83 for R+C, weighting reference episodes equally. The observed success contrast was zero in this small cohort. [Matched control plan](../artifacts/manifests/policy-axis-unchanged-target-a44338f5df89/plan.json) · [Paired physical cases and clips](../artifacts/reports/policy-axis-unchanged-target-a44338f5df89/pusht/s17/report/index.html)

## Completed inference controls on Push-T

The 32-evaluation diffusion reference and cache interventions used the frozen primary pilot checkpoints, 12 identical development initializations, Gaussian streams and pulse directions. Each method had one run per reset and disturbance condition. At the primary M=8 the native R and R+C baselines had 0/12 successes in both conditions. Their mean terminal overlaps were 0.063/0.126 and 0.107/0.193 (nominal/disturbed), respectively. The table shows each additional intervention. [Case plan and caps](../artifacts/development_diagnostics/policy-inference-controls-892a9b2cfcc2/plan.json) · [Numerical records with conditional paired intervals](../artifacts/development_diagnostics/policy-inference-controls-892a9b2cfcc2/results.json) · [Synchronized videos and full case index](../artifacts/reports/policy-inference-controls-892a9b2cfcc2/index.html)

| Policy | Cache or sampler | Nominal successes | Disturbed successes | Exposed under disturbance | Mean terminal overlap, nominal / disturbed | First-replan change, native command RMSE |
|---|---|---:|---:|---:|---:|---:|
| DP | DDIM, M=32 | 0/12 | 0/12 | 12/12 | 0.414 / 0.424 | — |
| R | absent, M=8 | 0/12 | 0/12 | 6/12 | 0.075 / 0.075 | 75.04 |
| R | stale, M=8 | 0/12 | 0/12 | 12/12 | 0.104 / 0.127 | 75.04 |
| R+C | absent, M=8 | 0/12 | 0/12 | 9/12 | 0.078 / 0.077 | 71.06 |
| R+C | stale, M=8 | 0/12 | 0/12 | 12/12 | 0.175 / 0.182 | 71.06 |

At M=8, the diffusion checkpoint scored 0 nominal and 1 disturbed success. Increasing its budget to 32 denoiser calls gave no additional success on these resets. Removing the cache changed median first-replan command RMSE by 75.04 native units in R and 71.06 in R+C, measured against native-cache samples with the same state, previous command and Gaussian draw. The stale-cache intervention uses the preceding call's input cache. At the first replan this is also empty, which explains the matching values. Later decisions depend on the physically diverged histories. Fewer absent-cache policies reached the contact pulse. The exposure column counts episodes with a nonzero post-clipping perturbation. It excludes episodes that missed the trigger.

These CPU-only diagnostics consumed 36,000 additional native steps and 55.6 seconds of summed rollout wall time (165.9 process CPU-seconds), at batch size one with three PyTorch threads. One evaluation process ran at a time. Other study jobs shared the host. Median per-episode median sampling time was about 12 ms/call for DP at M=32 and 3 ms/call for the cache interventions at M=8. Each timer excludes a separate warm-up, rendering and physical simulation.

```bash
python -m rechunk.evaluation.inference_controls \
  --parent-plan artifacts/manifests/pilot-63fcf6f1f574/plan.json --run --render
```

The cross-condition review reads the explicit suite and its completed child rollout indices. It shows separate matched-training and inference-only M curves, the H/K comparisons, the effect of synthetic fraction, and paired differences on shared reset IDs. Its acceptance table and machine-readable lineage identify which arms regenerated labels and which inherited the parent teacher, warm start and base evaluations. Unavailable outcomes retain their stage status. [Horizon, inference and mixture review](../artifacts/reports/policy-axes-92cc9aec3c26/index.html)

```bash
python -m rechunk.reporting.axis_review \
  --suite artifacts/manifests/policy-axes-92cc9aec3c26/suite.json
```
