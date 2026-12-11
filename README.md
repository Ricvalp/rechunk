# ReCHUNK corrective targets

## Single-demonstration Push-T with broad dynamics pretraining

Train a differentiable Push-T world model on grouped public and collected dynamics data, then test corrective supervision for an FM policy trained on one demonstration. The world-model workflow can run independently through its physical readiness decision.

[Experiment commands](RUN_PUSHT_SINGLE_TRAJECTORY.md) · [Measured results and limitations](IMPLEMENTATION_PUSHT_SINGLE_TRAJECTORY.md)

## Geometric corrective-target experiments

The pendulum recovery and Push-T studies train ordinary flow-matching and diffusion policies on demonstrated and model-generated action chunks. The new studies have their own data manifests, experiment commands and local reports. [Run the experiments](RUN_EXPERIMENTS.md) · [Implementation and validation results](IMPLEMENTATION_GEOMETRIC_CORRECTIONS.md)

## Earlier revision-policy experiments

This repository tests whether a model trained on fixed demonstrations can label useful corrections to a policy's previous action chunk. The teacher predicts a generated prefix, optimizes a short correction, and filters it using model predictions and a training-only support index. At deployment, a learned policy emits native commands from its observed history. Every method uses the same original training episodes.

The experiments cover the original Diffusion Policy Push-T simulator and two inertial-navigation conditions. The primary Push-T data budget is 185 training episodes from the original 206-episode release. Every fitting component starts from scratch except the explicitly separated generic-DINO comparison.

On the frozen Push-T comparison, the fresh policy given corrective targets solved 17, 14 and 13 of 50 paired nominal starts. The policy that revised its previous chunk with the same targets solved 10, 2 and 7. Revision reduced success by an average of 16.7 percentage points across three independent training pipelines. Most accepted teacher corrections improved physical rejoining when executed directly, but their median change in block–goal overlap was zero for each seed. [Paired final results](POLICY_COMPARISON_REPORT.md) · [Synchronized videos and case records](artifacts/reports/index.html)

- [World-model and label results](WORLD_MODEL_AND_LABEL_REPORT.md)
- [Policy results](POLICY_COMPARISON_REPORT.md)
- [Dataset and simulator provenance](DATASET_CARD.md)
- [Run inventory, engineering choices and limitations](IMPLEMENTATION_NOTES.md)
- [World-model implementations and local accuracy screen](docs/WORLD_MODELS.md)
- [Full-episode Push-T forecast errors, GIFs and evaluation commands](docs/WORLD_MODELS.md#full-episode-push-t-forecasts)
- [Visualize corrective action targets from W0, R, or an artificial Push-T chunk](docs/WORLD_MODELS.md#visualizing-a-corrective-target)
- [Policy implementation, cache construction and resume semantics](docs/POLICIES.md)
- [Train W0 and the revision policy with asynchronous simulation and W&B](docs/POLICIES.md#train-w0-and-r-on-push-t)
- [Teacher optimizer and horizon comparisons](docs/TEACHER_SCREEN.md)
- [Generate Push-T corrective targets and watch their simulator rollouts](docs/PUSHT_IVP_PLAYGROUND.md#generate-corrective-targets-and-watch-the-result-with-one-command)

## Train a world model with W&B

From this checkout, the following command trains the state MLP on all 185 original Push-T training episodes and logs to the **rechunk-world-model-forecasts-20261126** project. It uses the prepared `artifacts` directory, the CUDA preset and your W&B login.

```bash
uv run --locked python -m rechunk.models.fit
```

Open the run to see `train/prediction_loss`, `validation/prediction_loss`, and the `forecasts` media panel. The GIF follows the same held-out episode, starting observation and command sequence at every validation checkpoint. For a fresh checkout, prepare the data with `uv run --locked python -m rechunk.data prepare --task pusht` first. [Loss definitions, alternative models and offline runs](docs/WORLD_MODELS.md#tracking-a-world-model-fit)

## First run

The lock targets Linux x86-64, Python 3.11 and PyTorch 2.10. The default setup works on CPU. The named GPU pilots use CUDA. From the repository root run the following command for the self-contained CPU workflow. It collects the single-route demonstrations once, runs the integrity tests, fits very small models, builds and audits labels, evaluates policies, and creates the gallery.

```bash
bash scripts/local/smoke.sh
```

To reproduce the first GPU milestone on the original release and both toy variants, run `bash scripts/local/first_milestone.sh`. Set `RECHUNK_ROOT` when invoking that script to use a different storage volume. Its component commands for the default artifact root are shown below. The experiment YAML determines the manifest path.

```bash
uv sync --locked --python 3.11
source .venv/bin/activate
export SDL_VIDEODRIVER=dummy
python -m rechunk.data prepare --task pusht --root artifacts
python -m rechunk.data collect --task single_route --root artifacts
python -m rechunk.data collect --task two_routes --root artifacts
python -m rechunk.data inspect --task pusht
python -m rechunk.data verify --task pusht
python -m rechunk.visualization.data_gallery all --root artifacts
pytest -q
python -m rechunk plan --profile local_pilot --dry-run
python scripts/local/workflow.py --profile local_pilot
python -m rechunk.reporting.milestone --plan artifacts/manifests/local_pilot-e7f3147b1e03/plan.json --out artifacts/reports/local_pilot-e7f3147b1e03
```

The first milestone gallery opens directly as a local HTML file. Select a numbered physical case to see the identical commands under the learned model and simulator, the frozen acceptance decision and both branches. Each clip links to the underlying numerical record. [Local pilot gallery](artifacts/reports/local_pilot-e7f3147b1e03/index.html) · [Replay videos with discrepancies](artifacts/reports/data-review/index.html)

## Run individual stages

The primary pilot increases the training, candidate and physical audit budgets and evaluates inference budgets 2, 4 and 8. Each stage resolves named parents from a content-checked manifest. Jobs can be resumed by repeating the same command. A completed training shard is reused only after verification.

```bash
python -m rechunk plan --profile pilot --dry-run
plan=artifacts/manifests/pilot-63fcf6f1f574/plan.json
python -m rechunk run --plan "$plan" --task pusht --through recorded-reference
python -m rechunk run --plan "$plan" --task pusht --through proposals
python -m rechunk run --plan "$plan" --task pusht --through labels
python -m rechunk run --plan "$plan" --task pusht --through audit
python -m rechunk run --plan "$plan" --task pusht --through evaluate
python -m rechunk run --plan "$plan"
python -m rechunk status --plan "$plan"
python -m rechunk render --plan "$plan"
python -m rechunk.reporting.milestone --plan "$plan" --out artifacts/reports/pilot-63fcf6f1f574
```

To execute just one ready job use, for example, `python -m rechunk run --plan "$plan" --job pusht/s17/R`. The stage names are listed by `plan`. `wm-state`, `wm-ensemble` and `wm-lewm` fit predictors. `warm`, `F`, `R`, `F+C`, `R+C` and `DP` fit policies. `proposals` rebuilds frozen-cache chains. `labels` freezes validation calibration and stores every production attempt. `audit` executes accepted and rejected validation candidates from independently verified branches. `evaluate` runs complete episodes, inference-budget comparisons and held-out student-imitation probes. `render` rebuilds the figures, videos and HTML from saved records without fitting.

The teacher uses normalized full-history and follow-through RMS costs, a separate normalized action-edit penalty and native per-command Euclidean edit balls. It records both Adam and CEM work in model transitions. The ensemble keeps each member's predicted prefix as its own correction starting point. The central teacher is a single deterministic model. State, visual and generic-pretrained adaptation details and the frozen DINO launch are in the model guide. [Model guide](docs/WORLD_MODELS.md) · [Teacher screen](docs/TEACHER_SCREEN.md)

## Storage and execution

All large outputs live under the chosen artifact root and are ignored by Git. `original_data`, `splits`, and `normalizers` establish data lineage. `checkpoints`, `proposals`, `calibration`, and `synthetic_training` hold training derivatives. `development_diagnostics`, `final_prediction_tests`, and `final_policy_tests` hold measured evaluation outcomes. `reports` contains linked local galleries and chart data. `manifests/<run>/jobs/<task>/s<seed>/<stage>/stage.json` records parent hashes, environment, resolved settings, timing and product checksums. Copy the artifact tree with its relative structure to move the report and records together.

Each task has one independent split. Optional 40- and 90-episode runs use prefixes of the fixed training ordering and fit new statistics. Validation controls model selection, support and empirical disagreement calibration. Use `freeze --selection-record` to bind a confirmation plan to its development decision before any final audit or test forecast. Each final evaluation must use the declared settings without further selection.

The Slurm scripts generate a serialized sequence of stage arrays, with independent task/seed entries and explicit resource options. They print the commands by default. Use the shared checkout and artifact volume on compute nodes. Run `uv sync --locked` on that filesystem first. Inspect the launch commands before supplying `--submit` in an allocated environment.

```bash
python -m rechunk plan --profile confirmation --dry-run
confirmation_plan=artifacts/manifests/confirmation-cbc1f1218048/plan.json
python -m rechunk freeze --plan "$confirmation_plan" --selection-record docs/CONFIRMATION_SELECTION.md
python scripts/slurm/submit.py --plan "$confirmation_plan"
# On this workstation, the corresponding local command is:
# python -m rechunk run --plan "$confirmation_plan"
# Optional switches: --account, --partition, --gpu-partition, --gpu-resource, --cpus, --mem, --wall.
```

A `USR1` or `TERM` during fitting saves progress at an optimizer boundary. Re-executing the identical shard restores optimizer and RNG state and, for a reviser, its generated cache bank. Intermediate output files can exist after an interrupted job. The completed stage record is written after the products have been validated.

## Validate a release

The read-only verifier checks artifact hashes, train-only label parents, validation-derived calibration, exact F+C/R+C target draws, per-case records and local media. It decodes representative GIFs and MP4s. The release ledger also links independent checks for contact timing, toy stopping and physical error under identical commands.

```bash
python scripts/local/verify_outputs.py \
  --plan artifacts/manifests/smoke-29c9c4c0b02d/plan.json \
  --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json \
  --plan artifacts/manifests/confirmation-cbc1f1218048/plan.json \
  --completed-axis-suite artifacts/manifests/policy-axes-92cc9aec3c26/suite.json
python -m rechunk.reporting.compute
python -m rechunk.reporting.release
python scripts/local/verify_outputs.py --release-index artifacts/reports/index.html
```

[All experiment galleries](artifacts/reports/index.html) · [Physical interaction and compute accounting](docs/COMPUTE.md) · [Contact timing](docs/CONTACT_TIMING.md) · [Supervision near the toy goal](docs/TOY_STOPPING.md)
