# Policy training and comparisons

All policies consume the same causal history. Physical observations are encoded through the active training-split normalizer. History inputs concatenate observation slots, previous-command slots, then the per-slot validity masks. At L=2 on Push-T this gives 14 measured features and three mask bits. Each target consists of exactly H future native commands beginning at the decision clock. The first and last registered anchors are 0 and the last multiple of K that still admits H commands within the same episode. All four internal methods use uniform sampling with replacement over this same population. Longer episodes therefore supply proportionately more decisions.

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
