# Running the geometric corrective-target experiments

Run the commands below from the repository root in Bash. The two CPU smoke profiles exercise the complete experiment graph on the pendulum and original Push-T. The pilot, five-seed paper, matched geodesic, and model-diagnostic commands are for user-launched studies. The implementation ledger records which checks were executed, their measured results, and any branches that lacked accepted labels. [Implementation and verification ledger](IMPLEMENTATION_GEOMETRIC_CORRECTIONS.md)

## Environment and original data

The lock targets Linux x86-64 and Python 3.11. The CLI accepts `cpu` and `cuda` for model and policy fitting. Set `RECHUNK_TRAIN_DEVICE=cpu` before the setup block to run the larger profiles on CPU. The committed profiles perform teacher differentiation, numerical solving and physical evaluation on CPU. The scientific artifacts are stored locally. Pilot and paper runs also stream metrics and validation media to W&B. Headless rendering uses SDL and the locked FFmpeg package.

```bash
export RECHUNK_GEOMETRIC_ROOT="${RECHUNK_GEOMETRIC_ROOT:-$PWD/artifacts/geometric}"
export RECHUNK_TRAIN_DEVICE="${RECHUNK_TRAIN_DEVICE:-cuda}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

geo_runs="$RECHUNK_GEOMETRIC_ROOT/runs"
geo_configs="$PWD/configs/geometric"
geo() { uv run --locked python -m rechunk.geometric "$@"; }

uv sync --locked --python 3.11
geo doctor --root "$RECHUNK_GEOMETRIC_ROOT"
uv run --locked pytest -q
geo prepare --task pendulum_recovery --root "$RECHUNK_GEOMETRIC_ROOT"
geo prepare --task pusht --root "$RECHUNK_GEOMETRIC_ROOT"
```

`doctor` reports CUDA availability, prepared data manifests, and an MP4 encode/decode check. A fresh root shows missing manifests until `prepare` runs. Pendulum preparation creates paired demonstrations for 45 initial angles and splits whole initial-angle groups. Push-T preparation uses the pinned 206-episode release and checks the archive hash. It reuses an existing prepared dataset when available and can otherwise fetch the archive. To use a prepared dataset elsewhere, set `RECHUNK_ORIGINAL_ROOT` to the directory containing `original_data/pusht/dataset.json` before preparing Push-T. Keep this data accessible for the lifetime of the run. [Dataset preparation](src/rechunk/geometric/data.py) · [Push-T provenance](configs/data/pusht.yaml)

## Training progress and W&B

Pilot, paper and model-diagnostic commands stream to the **rechunk-geometric-corrections** project by default. Each planned run directory is a W&B group. Each world model, demonstration policy and trained augmented policy gets its own run. The terminal prints the optimizer update, budget, percentage, elapsed time, ETA and current losses. The default interval is 50 updates, with additional measurements at validation and completion. Teacher screening and labeling show progress within each panel, update a current-panel summary and record acceptance, replay reliability and rejection counts with denominators. Physical evaluation publishes results on completion with separate matched-history and closed-loop metrics, including exposure and recovery counts.

Run these from the repository root for the existing pendulum pilot. The first command verifies the saved fit receipt and publishes the original training histories and selected-checkpoint diagnostics. It reuses the same W&B run IDs on replay. The second runs the validation teacher screen, reusing the completed fits. `status` includes the individual run URLs. [W&B project](https://wandb.ai/ricvalp/rechunk-geometric-corrections) · [Pendulum dataset and trajectory figure](PENDULUM_DEMONSTRATIONS.md)

```bash
pendulum_run="$PWD/artifacts/geometric/runs/pendulum_pilot"
uv run --locked python -m rechunk.geometric log-results --run-dir "$pendulum_run" --through fit --wandb-mode online
uv run --locked python -m rechunk.geometric run --run-dir "$pendulum_run" --through screen --resume --wandb-mode online
uv run --locked python -m rechunk.geometric status --run-dir "$pendulum_run"
```

For future fits, the neural world-model chart records training and original-validation prediction MSE, with one-step and four-step components. The selection objective is the equally weighted average of those two errors. The pilot measures it every 250 updates and selects the earliest minimum. Forecasts use recorded validation commands in open loop. W&B receives predicted-versus-recorded GIFs at bounded intervals and for the selected checkpoint, per-horizon mean and 95th-percentile native errors, and available derivative diagnostics. Analytic oracle initialization and the structured least-squares fit each report zero optimizer updates.

New FM and diffusion fits log their respective stochastic training objective, fixed-window EMA validation objective (first update, every 250, and final), gradient norm before clipping, learning rate, EMA decay, data presentation counts and augmentation usage. The validation probe uses its own repeatable window and noise draws from original validation episodes. Policy evaluation uses the prescribed final EMA. For the seed-17 pilot fit collected before logging was added, W&B has the 20 archived world-model loss pairs and 11 archived training losses per policy. The selected model's GIF and the selected policies' CPU validation measurements can be regenerated from checkpoints. The `validation/selected_ema_loss_cpu` summary records that separate post-training measurement.

Use `--log-every 10` to print and stream training metrics every ten updates. Use `--wandb-project NAME` or `RECHUNK_GEOMETRIC_WANDB_PROJECT` to choose a project before a run's first upload. Set `--wandb-entity ENTITY` if needed. The smoke CLI defaults to local-only metrics. `--wandb-mode offline` additionally records W&B media and SDK segments without a network connection. `--wandb-mode disabled` keeps console progress and local scalar history. The CLI honors `WANDB_MODE` when the flag is omitted. Each job's identity, URL, SDK session directories, SQLite metric history and selected summary live under `<run>/telemetry/seeds/<seed>/`. This directory is separate from signed checkpoints and stage receipts. To publish an offline or interrupted run's **completed scientific stages**, rerun `log-results --wandb-mode online` with that run directory and desired stage. An individual unfinished offline job's latest SDK segment can also be synced with `uv run --locked wandb sync /path/to/offline-run-...` using the last offline segment directory recorded in its `run.json`.

## Canonical reduced verification

Each smoke run uses seed 17, 50 optimization updates per neural fit, 16 training proposals, eight validation proposals and a four-case teacher audit budget per proposer family. The selection step is automatic when the graph advances from screening to labeling. These runs test the numerical, training, physical replay and reporting paths. Scientific coverage and eligible student counts come from the run's actual attempts.

```bash
geo plan --config "$geo_configs/pendulum_smoke.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --run-dir "$geo_runs/pendulum_smoke" --device cpu
geo run --run-dir "$geo_runs/pendulum_smoke" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pendulum_smoke"

geo plan --config "$geo_configs/pusht_smoke.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --run-dir "$geo_runs/pusht_smoke" --device cpu
geo run --run-dir "$geo_runs/pusht_smoke" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pusht_smoke"
```

The independent 132-case native pendulum regression can also be run directly. It integrates analytical derivatives on the prescribed pulse grid and writes the native torque and terminal-history checks. The production solvers have separate tests against the published pendulum case and independent affine and nonlinear reference solutions.

```bash
uv run --locked python -m rechunk.geometric.oracle_regression \
  --out "$RECHUNK_GEOMETRIC_ROOT/verification/pendulum_oracle_132.json"
uv run --locked pytest -q tests/test_geometric_solvers.py tests/test_geometric_data_models.py
```

The independent physical and media audit can also regenerate the exact published editions from a clean directory of JSON results. It writes its checks and decoded preview images under `verification/inspection/`.

```bash
uv run --locked python scripts/verify_geometric_native_media.py \
  --root "$RECHUNK_GEOMETRIC_ROOT" --check-numeric-rebuild
```

## User-launched development pilots

Each pilot fits and freezes a demonstration-only proposer for each policy family, uses up to 5,000 neural world-model updates and 5,000 updates per policy fit, and screens the teachers on original validation episodes. Pendulum uses 600 training proposals per family and Push-T uses 1,024. The selected rule and its validation evidence are saved to `selection.json`. Running `select` again verifies the same decision.

```bash
geo plan --config "$geo_configs/pendulum_pilot.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --run-dir "$geo_runs/pendulum_pilot" \
  --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pendulum_pilot" --through screen --resume
geo select --run-dir "$geo_runs/pendulum_pilot"
geo run --run-dir "$geo_runs/pendulum_pilot" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pendulum_pilot"

geo plan --config "$geo_configs/pusht_pilot.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --run-dir "$geo_runs/pusht_pilot" \
  --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pusht_pilot" --through screen --resume
geo select --run-dir "$geo_runs/pusht_pilot"
geo run --run-dir "$geo_runs/pusht_pilot" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pusht_pilot"
```

Pendulum fixes the correction horizon at `B=4`. Push-T selects the smallest of 4, 8, 12 and 16 for which at least 90% of the 256 validation proposals have reliable expert replay at both reference times, and at least 10% of all proposals yield accepted, useful continuation corrections at the primary edit radius. The proposal bank, thresholds and eligible counts are visible in the screen. A `no_eligible_horizon` selection completes successfully and produces a diagnostic report. Subsequent stages record `blocked_no_horizon` for dependent augmentations and run the eligible baseline and diagnostic branches. An empty accepted set yields `unavailable_no_labels`. Failed geodesic initialization or unresolved refinement also receives an explicit outcome.

## User-launched paper studies

Each task imports its own completed pilot selection. The five pipeline seeds are 17, 43, 89, 113 and 157. Each seed fits its own original-data world model and proposers and recalibrates thresholds on its original validation episodes. The final protocol uses 20,000 neural world-model updates, 40,000 per FM policy, 50,000 per diffusion policy, and 2,400 pendulum or 8,192 Push-T training proposals per family. An augmented student runs when its declared training dataset is available.

```bash
geo plan --config "$geo_configs/pendulum_paper.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --selection "$geo_runs/pendulum_pilot/selection.json" \
  --run-dir "$geo_runs/pendulum_paper" --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pendulum_paper" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pendulum_paper"

geo plan --config "$geo_configs/pusht_paper.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --selection "$geo_runs/pusht_pilot/selection.json" \
  --run-dir "$geo_runs/pusht_paper" --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pusht_paper" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pusht_paper"
```

Final pendulum evaluation uses all 40 held-out episodes, three pulse times and five torque biases, yielding 600 matched-history cases and the corresponding closed-loop grid per proposer seed. Final Push-T preselects up to 256 stratified matched anchors from the 11 held-out demonstration episodes and requires full-prefix replay verification for the physical branches. It also uses 50 native reset seeds for nominal and contact-triggered closed-loop trials. Unavailable reconstructions and partial pulse exposures are recorded. The teacher completes an open-loop block of `B` actions. The student replans after four actions, including when `B>4`.

## User-launched matched geodesic studies

Pass both the pilot selection and the corresponding paper run. The focused run reuses compatible model, FM proposer and training proposal bank artifacts. Per seed, 256 candidate IDs are chosen by hash before solver outcomes. The three student datasets use the continuation/geodesic common-success IDs for the geodesic, continuation and unchanged targets. Full-cohort results include failed initializations and refinements.

```bash
geo plan --config "$geo_configs/pendulum_geodesic.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --selection "$geo_runs/pendulum_pilot/selection.json" \
  --parent-run "$geo_runs/pendulum_paper" --run-dir "$geo_runs/pendulum_geodesic" \
  --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pendulum_geodesic" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pendulum_geodesic"

geo plan --config "$geo_configs/pusht_geodesic.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --selection "$geo_runs/pusht_pilot/selection.json" \
  --parent-run "$geo_runs/pusht_paper" --run-dir "$geo_runs/pusht_geodesic" \
  --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pusht_geodesic" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pusht_geodesic"
```

Each mesh optimizes the joint history/action path with a free terminal action. The checks include full endpoint equality, admissibility, stationarity, energy stability and interpolation defect. A boundary can stop the local refinement. The stored terminal feasibility and path status distinguish a feasible endpoint from a sufficiently resolved path. The compute record includes continuation initialization. [Numerical defaults](src/rechunk/geometric/solvers.py) · [Geodesic implementation](src/rechunk/geometric/geodesic.py)

## User-launched pendulum model diagnostics

The development diagnostic compares the exact oracle, a structured model fitted on original transitions, and a neural model on a shared FM proposer bank. The supplied profile enables matched continuation and unchanged students for each available model condition.

```bash
geo plan --config "$geo_configs/pendulum_model_diagnostic.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --run-dir "$geo_runs/pendulum_model_diagnostic" \
  --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pendulum_model_diagnostic" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pendulum_model_diagnostic"
```

For an oracle-only teacher diagnostic, the following block writes a self-contained derived profile under the artifact root and measures the oracle on natural FM proposal draws. The exact world model has zero fit updates. The demonstration-only FM proposer is still trained, and `diagnostic_students: false` disables the optional augmentation students for the oracle. The standalone 132-case calculation above needs neither a proposer nor a fitted model.

```bash
uv run --locked python - <<'PY'
import os
from pathlib import Path
import yaml

source = Path("configs/geometric")
defaults = yaml.safe_load((source / "defaults.yaml").read_text())
profile = yaml.safe_load((source / "pendulum_model_diagnostic.yaml").read_text())
profile.pop("inherits")
resolved = {**defaults, **profile, "models": ["oracle"], "diagnostic_students": False}
path = Path(os.environ["RECHUNK_GEOMETRIC_ROOT"]) / "profiles" / "pendulum_oracle_only.yaml"
path.parent.mkdir(parents=True, exist_ok=True)
contents = yaml.safe_dump(resolved, sort_keys=False)
if path.exists() and path.read_text() != contents:
    raise SystemExit(f"A different profile already exists at {path}")
if not path.exists():
    path.write_text(contents)
print(path)
PY

geo plan --config "$RECHUNK_GEOMETRIC_ROOT/profiles/pendulum_oracle_only.yaml" \
  --root "$RECHUNK_GEOMETRIC_ROOT" --run-dir "$geo_runs/pendulum_oracle_only" \
  --device "$RECHUNK_TRAIN_DEVICE"
geo run --run-dir "$geo_runs/pendulum_oracle_only" --through report --resume
geo validate-artifacts --run-dir "$geo_runs/pendulum_oracle_only"
```

## Status, restart and resource use

The stage order is `fit → screen → labels → students → evaluate → report`. Use `--through` to stop after any named stage. On restart, use the same planned run directory and `--resume`. The runner checks stage receipts, reuses verified draws and attempts, and resumes incomplete fits from their saved optimizer and RNG states. A changed scientific configuration, implementation or parent requires a fresh run directory. Keep the original data, pilot and paper parents accessible at their recorded paths.

```bash
geo_run="$geo_runs/pendulum_smoke"
geo status --run-dir "$geo_run"
geo run --run-dir "$geo_run" --through report --resume
geo report --run-dir "$geo_run" --rebuild
geo validate-artifacts --run-dir "$geo_run"
du -sh "$geo_run" "$RECHUNK_GEOMETRIC_ROOT/data"
df -h "$RECHUNK_GEOMETRIC_ROOT"
```

The resolved plan is at `<run>/plan.json`. The `model_fits` count includes each scheduled model artifact, including analytic oracle initialization. Its manifest records zero training updates. Each `seeds/<seed>/<stage>/` contains an `index.json` and a completed stage's `receipt.json` with elapsed time and file hashes. Screen, label and held-out teacher records preserve rejected attempts as well as accepted labels. Inspect `seeds/<seed>/students/index.json` for the actual fitted and unavailable student counts. Adaptive steps, dense geodesic checks, actual source availability and the number of eligible student fits determine runtime and disk use. Use measured stage times, attempt counts and directory sizes from the completed pilot on the intended host to budget larger runs. The paper commands have no measured completion-time or storage guarantee.

## View or copy the report

`report --rebuild` regenerates the HTML, tables, plots and videos from saved numerical records in a fresh process. To serve a completed report locally, run the following and open `http://127.0.0.1:8000/`.

```bash
geo_run="$geo_runs/pendulum_smoke"
uv run --locked python -m http.server 8000 --bind 127.0.0.1 --directory "$geo_run/report"
```

Copy the complete `report/` directory, including `index.html` and `editions/`, to share the static report. Its local links resolve within this directory. The full scientific run also references original data and upstream artifacts. Preserve their paths for resuming and full lineage verification. To verify the media, file hashes and links in a copied static report, set `report_copy` to its actual directory.

```bash
report_copy="$geo_run/report"
uv run --locked python -c 'from pathlib import Path; import sys; from rechunk.geometric.report import validate_report; print(validate_report(Path(sys.argv[1])))' "$report_copy"
```
