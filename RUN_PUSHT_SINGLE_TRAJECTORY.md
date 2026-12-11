# Run the single-demonstration Push-T experiment

To generate a corrective chunk from a single edited prefix with the frozen DINO-WM and kinematic checkpoints, see the [Push-T IVP walkthrough](docs/PUSHT_IVP_PLAYGROUND.md). It includes the paired simulator replay and the separate full-history local-model command.

## Start with dynamics

Run these commands from the repository checkout. The experiment has its own output tree and W&B project. The CPU works with every profile. Use CUDA for the larger fits.

```bash
cd /home/rvalperga/rechunk
uv sync --locked --inexact
export SDL_VIDEODRIVER=dummy
export S="$PWD/artifacts/single_trajectory"
st() { uv run --locked python -m rechunk.single_trajectory "$@"; }

st inventory --root "$S"
st download --root "$S"
st prepare --root "$S/expanded" --source-root "$S" --original-root "$PWD/artifacts" \
  --sources original dino gpc collection --collection-episodes 12 --collection-steps 96
```

The inventory records pinned revisions. Download retrieves the low-dimensional data. Preparation checks source-native and canonical replay, resolves demonstration families, removes duplicates and writes a separate converted pool. The original archive is reused or retrieved. The default preparation includes a small measured collection from the canonical simulator. To execute collection as a separate step, run the following **before** preparing the same root. Both commands reuse the same ledger. A different collection budget needs a separate pool directory.

```bash
st collect --root "$S/expanded" --original-root "$PWD/artifacts" \
  --collection-episodes 12 --collection-steps 96
```

Use the **full comparison profile from the beginning** if you want to proceed from the selected world model to three student seeds in the same run. The world-only command stops after writing the readiness decision, numerical results, plots and videos. It can take substantial time to build the fixed physical bank. For model development alone, replace `full_experiment` with `world_model_development` and choose a new run directory. The former budgets 60,000 updates per architecture and the latter 25,000. Both can finish earlier on a validation plateau.

```bash
export R="$S/runs/full_experiment"
st plan --run-dir "$R" --root "$S/expanded" --profile full_experiment --device cuda
st world --run-dir "$R" --wandb-mode online --wandb-project rechunk-pusht-single-trajectory
```

Exit 0 admits at least one correction horizon. Exit 3 means no horizon was admitted. The latter is a completed world-model experiment. Open `$R/world/report/readiness.md` and `$R/world/world_model_readiness.json`. Check the per-horizon decisions, number of independent groups, difficult contact cohorts, perturbation magnitudes and block action responses before interpreting the aggregate error. The four forecast videos live beside the Markdown report.

### Resume, evaluate a trained model, or just rebuild figures

```bash
st status --run-dir "$R"
st bank --run-dir "$R"
st evaluation-plan --run-dir "$R"
st world-fit --run-dir "$R" --stop-after 5000 --wandb-mode online
# Exit 2 at a partial update budget. Repeat without --stop-after to finish.
st world-fit --run-dir "$R" --wandb-mode online
st world-evaluate --run-dir "$R"
st freeze --run-dir "$R"
st world-report --run-dir "$R"
```

`--stop-after` is an absolute update number per architecture. It applies to an unfinished fit. To resume an interrupted world workflow, repeat `st world --run-dir "$R" --wandb-mode online`. `bank` also freezes the development and final perturbation schedules. `evaluation-plan` reconstructs them from the audited demonstration clock and the signed plan, without a policy or final simulation. The two models have separate optimizer, scheduler, sampler, checkpoint and local metrics records. `world-evaluate` measures predictions and derivatives from the selected checkpoints against the existing validation bank. `freeze` ranks the models and writes the signed per-B decision. Cached evidence is hash-checked. `world-report` only reads saved results and redraws media. W&B modes are `online`, `offline` and `disabled`. Console progress and local metrics also work with tracking disabled. In offline mode, the W&B SDK prints the path to each syncable segment. Use the same project when resuming an existing run.

For a **bounded real-data development run** with 1,200 updates per architecture and a smaller physical bank, use the following. All numerical readiness thresholds are identical to the full protocol.

```bash
export R="$S/runs/expanded_1200"
st plan --root "$S/expanded" --run-dir "$R" \
  --config "$PWD/configs/single_trajectory/bounded_development.yaml" --device cuda
st world --run-dir "$R" --wandb-mode offline
st status --run-dir "$R"
```

For the four-times-longer budget comparison, use the same commands with the following run and configuration. It uses exactly the same development cases and has the same optimizer settings and early-stop rule.

```bash
export R="$S/runs/expanded_4800"
st plan --root "$S/expanded" --run-dir "$R" \
  --config "$PWD/configs/single_trajectory/bounded_longer.yaml" --device cuda
st world --run-dir "$R" --wandb-mode offline
st contact-audit --run-dir "$R"
```

The measured bank has a separate body-specific sidecar at `$R/banks/object_contact_audit.json`. It checks every physically generated trajectory and the three action-response branches, distinguishes pusher–T contact from wall contact, and verifies that attaching the observer reproduced the original poses.

A completed dynamics fit can also be reused in a new measurement run. The following commands were used to import the two fitted architectures for the contact-specific regrades. They check the dataset, normalization, recipe, device, model source, selected weights and fit receipts. The new run owns its development bank and downstream evidence.

```bash
st import-world-fit --from-run "$S/runs/bounded_expanded" --run-dir "$S/runs/expanded_1200" \
  --root "$S/expanded" --config "$PWD/configs/single_trajectory/bounded_development.yaml" --device cuda
st import-world-fit --from-run "$S/runs/bounded_longer" --run-dir "$S/runs/expanded_4800" \
  --root "$S/expanded" --config "$PWD/configs/single_trajectory/bounded_longer.yaml" --device cuda
```

## After a horizon passes

Use the same `R` that contains the frozen model and readiness decision. Each command verifies its scientific parents. The proposer trains ordinary FM from scratch on all legal action windows of the one selected demonstration. It never uses the dynamics episodes as policy targets. The teacher pilot tests B = 4, 8, 12, 16 with shared natural policy draws. The model-based acceptance tests and separate physical audit are both recorded. Exit 4 after the production pilot means it found no eligible horizon. Inspect its selection and audit reports before spending a larger label budget.

```bash
st proposer --run-dir "$R" --wandb-mode online
st pilot-queries --run-dir "$R"
st teacher --run-dir "$R"
st teacher-report --run-dir "$R"
st label-queries --run-dir "$R"
st labels --run-dir "$R"
st students --run-dir "$R" --wandb-mode online
st evaluate --run-dir "$R" --split development
st report --run-dir "$R" --split development
# Use the untouched final cases after freezing the comparison.
st evaluate --run-dir "$R" --split final
st report --run-dir "$R" --split final
```

`teacher` and `labels` also create or verify their respective query banks, so the two explicit query commands can be skipped. `report` rebuilds the teacher and student reports from saved numerical artifacts. The policy report opens at `$R/report/{development,final}/index.html`. It includes seed-level estimates, exposure counts, native command clocks and videos. Missing label sets produce unavailable conditions in the registry. Training is paired per seed and the smallest eligible B is frozen from development. `st run --run-dir "$R" --through report --split development --wandb-mode online` runs the dependency chain, or resumes it, through the same production checks.

## Reproduce the reduced validation

This is a software check with six broad and six contact-targeted origins. It trains each world model for 12 updates and the FM proposer for eight. It deliberately keeps the minimum evidence requirements of the larger experiment.

```bash
st collect --root "$S/smoke_data"
st prepare --root "$S/smoke_data" --sources original collection
export R="$S/runs/smoke_object"
st plan --root "$S/smoke_data" --run-dir "$R" --profile smoke --device cpu
st bank --run-dir "$R"
st world-fit --run-dir "$R" --stop-after 4 --wandb-mode offline --log-every 4
st status --run-dir "$R"
st world --run-dir "$R" --wandb-mode offline --log-every 4
```

The original interruption and resume were exercised in `smoke_release`. The current smoke report uses its independently verified weights. To reproduce that handoff, the explicit command is

```bash
st import-world-fit --from-run "$S/runs/smoke_release" --run-dir "$S/runs/smoke_object" \
  --root "$S/smoke_data" --profile smoke --device cpu
```

To test the later code paths with an unready model, explicitly request the diagnostic namespace. These commands exercise natural proposals, the numerical solver, simulator audit, matched student bookkeeping and real simulator evaluation on development cases. Scientific production admission stays closed for this run.

```bash
st proposer --run-dir "$R" --wandb-mode offline --log-every 4
st pilot-queries --run-dir "$R" --diagnostic
st teacher --run-dir "$R" --diagnostic
st teacher-report --run-dir "$R" --diagnostic
st label-queries --run-dir "$R" --diagnostic
st labels --run-dir "$R" --diagnostic
st students --run-dir "$R" --diagnostic
st evaluate --run-dir "$R" --diagnostic --split development
st report --run-dir "$R" --diagnostic --split development
```

Every corrective candidate, including failures, is in `$R/{diagnostic,production}/{pilot,augmentation}`. The isolated student index is `$R/diagnostic/students/index.json`. The diagnostic report opens at `$R/diagnostic/report/development/index.html`. Only the production workflow supports final evaluation.

### Optional nested group-scaling diagnostic

Use identical data, optimizer, seed, architecture and validation windows. Change only the fraction of hash-ordered training families. All points share the full training-pool normalizer. This reduced example is sufficient to check the plot. A larger run can inherit the development profile instead.

```bash
cat >/tmp/rechunk-single-smoke-half.yaml <<EOF_CONFIG
inherits: $PWD/configs/single_trajectory/smoke.yaml
wm: {group_fraction: 0.5}
EOF_CONFIG
st world-fit --root "$S/smoke_data" --device cpu --config /tmp/rechunk-single-smoke-half.yaml \
  --run-dir "$S/runs/scaling_smoke_half"
st scaling-report --runs "$S/runs/scaling_smoke_half" "$S/runs/smoke_release" \
  --output "$S/scaling_smoke"
uv run --locked pytest -q
```

The source audit, run results, artifact locations and remaining scientific limitations are in [the implementation note](IMPLEMENTATION_PUSHT_SINGLE_TRAJECTORY.md).
