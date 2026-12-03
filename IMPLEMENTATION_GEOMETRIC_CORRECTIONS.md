# Geometric corrective targets — implementation and verification

Both CPU smoke workflows ran on original data through fitting, target generation, ordinary policy training, physical evaluation and local reporting. The pendulum oracle yielded two useful continuation labels among 16 natural training proposals. Its corrected-label FM student and its paired unchanged-label student both trained. The learned Push-T model yielded no eligible horizon. Its demonstration-only policies still ran in the simulator. The smoke results measure engineering behavior at 50 updates and one seed. [Pendulum gallery](artifacts/geometric/runs/pendulum_smoke/report/index.html) · [Push-T gallery](artifacts/geometric/runs/pusht_smoke/report/index.html) · [Commands for the full experiments](RUN_EXPERIMENTS.md)

## Checkout and scope

The audited commit was `48215330cdbc68464cfaa6c7c7ced384f4d7e24b`. The initial checkout was `9a13665`. The eight intervening commits changed 29 files, adding 5,948 lines and removing 35. They include ensemble/forecast selection, closed-loop policy evaluation during training, W&B, and corrective-target visualizations. The checkout already had an uncommitted edit to `src/rechunk/models/trajectory_checkpoint.py`. That edit, the supplied addendum, original datasets, and earlier result directories were preserved. The historical revision-policy workflow remains available. The geometric study uses `src/rechunk/geometric`, separate configurations and the new `artifacts/geometric` namespace.

The initial plan was to validate native clocks and grouped splits first, verify the numerical methods on independently solvable systems, connect the frozen banks to ordinary generative policies, then exercise the physical and report paths on each real task. Independent implementation/review covered allocation of source times, derivative conventions, physics branching, loss/sampler selection, report content and provenance. Local commits `97af919` and `f49b1a0` contain the computational implementation exercised by the final canonical runs. Each final report edition identifies the independent rendering revision by file hashes. Each plan captures the working source hash, resolved settings, environment and original-data identities. Checkpoint and stage manifests carry their own parent hashes. [Resolved pendulum plan](artifacts/geometric/runs/pendulum_smoke/plan.json) · [Resolved Push-T plan](artifacts/geometric/runs/pusht_smoke/plan.json)

## Data, models and policies

| Contract | Implementation and evidence |
|---|---|
| Pendulum | Semi-implicit Euler at 0.1 s, torque clipped to ±8. Two PD controllers per initial angle, 45 angles, data seed 20261120. Grouped splits contain 40/10/40 episodes. Each contains 81 observed angles and 80 applied torques. The policy sees normalized previous angle, current angle and previous applied torque. Dynamics training uses 3,160 one-step and 3,040 four-step training windows. |
| Push-T | Original 206-episode release, splits 185/10/11, absolute two-coordinate targets in [0,512], 10 physics ticks per 0.1 s command, 300-command timeout and native success at coverage >0.95. Original archive SHA-256 is `63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9`. The last stored command can be a policy target. A model window requires a measured successor. There are 22,608 one-step and 22,053 four-step training windows. |
| Complete histories | Pendulum has three normalized coordinates. Push-T has 14, ordered as two poses (pusher x/y, block x/y, sin/cos of block angle) then one applied x/y target. Linear observations and commands use training means and standard deviations. The orientation pair is on the unit circle. Two angular redundancies give 12 intrinsic coordinates. Push-T partial-history masks enter ordinary policies at startup. They stay outside all continuous endpoint optimizations. |
| World models | Pendulum supports analytic oracle, a three-coefficient regression and a state MLP. Push-T uses a smooth state MLP with a rotation update for orientation. Original training episodes fit the normalizers and learned dynamics. The neural loss equally weights one-step observation MSE and mean four-step observation MSE. The saved model minimizes the declared original-validation forecast criterion. Per-horizon native errors and post-selection pendulum action-Jacobian errors are saved separately. Geometric differentiation uses frozen float64 weights, histories and commands. |
| Ordinary policies | Policy family controls the loss and sampler. FM regresses the flow velocity; DP uses denoising with the repository diffusion schedule and deterministic DDIM sampling. Each policy emits a complete 16-action chunk with eight network evaluations. Training uses equal episode/phase sampling of demonstrated decisions. Paired augmented policies share initialization, draw order, batch size, update count and synthetic fraction 0.25. Demo-only policies receive the whole batch as original examples. Checkpoints include EMA, optimizer, RNG streams, exact presentations, label identity and unique counts. |
| Comparison design | One demonstration-only proposer per family/seed also serves as its demo control. Each official student has a matched proposer/model/data lineage. The generic trainer accepts independently identified teacher datasets, including an FM-authored dataset for a DP consumer. Empty sets and empty paired intersections produce named unavailable conditions. Both real neural policy families were fitted and deployed on both tasks. |

[Task/data contracts](src/rechunk/geometric/data.py) · [World models](src/rechunk/geometric/models.py) · [Policy training and sampling](src/rechunk/geometric/policies.py) · [Original Push-T pin](configs/data/pusht.yaml) · [Ordinary policy tests](tests/test_geometric_policies.py)

## Teacher math, acceptance and comparisons

For each source time `t`, the policy proposes a whole native chunk. The saved bounded prefix has length `K=4`. Let `q=t+K`. From the same recorded history, the model rolls the expert prefix to `he`, the applied policy prefix to `hq`, and the B recorded commands from `he` to the fixed model endpoint `y`. Recorded histories at q and q+B are independent model-accuracy references. Every successful corrective target contains the B generated native commands followed by the recorded commands from q+B through q+H−1. B=H has an empty appended suffix. The separate eight-step follow-through audit still has measured successors. Pendulum augmentation uses t=4,8,…,60. Push-T eligibility reserves room for the largest screened B before sampling. The bank cycles source episodes and samples aligned times within each episode.

- **Adaptive continuation.** Interpolate the K prefix commands at artificial parameter s and roll the model to h(s). A source JVP and an endpoint JVP give the directional change to cancel. An SVD of the whitened action Jacobian evaluates the actual compatibility residual and gives the weighted minimum-norm lift. The whitened system uses the transpose of the lower Cholesky factor of R. The Euler/Heun difference supplies the local error estimate. Fixed-source Newton corrections, bounded line search, singular-spectrum and admissibility checks precede an accepted step. Compatibility has a separate tolerance from numerical endpoint equality and integration error.
- **Joint geodesic.** On each mesh, optimize every interior history and action and every final action. Fix the complete initial node and the terminal history. Minimize the discrete squared Q/R deformation energy under the original full model endpoint equality at each node. A sparse equality-constrained SQP uses independent SVD rows and the chart pullback of the quadratic energy. It checks all endpoint coordinates, projected stationarity, terminal fiber stationarity and native admissibility. Push-T uses a local angle chart with unit-circle decoding. Each mesh starts from a feasible resampling of saved continuation. Checks include quarter-, half- and three-quarter-segment defects, a same-mesh feasible-initializer energy comparison, and convergence across the final two meshes. An unresolved initialization/mesh or trust-boundary encounter produces a failure record.
- **Direct and one-shot.** Direct fixes the final query and starts its iterative root solve at the entire demonstrated B-command block. One-shot takes one sensitivity update at the initial anchor. All corrective methods undergo the same final numerical and data checks. Legally executable one-shot trials that miss the endpoint can be physically audited as failures.
- **CCIL-style block DisturbedAction.** Freeze an independently seeded proposal bank around demonstrated actions, keep the last command exactly fixed, then solve over the starting history in its valid chart. Preserve the proposed actions throughout. The Q-radius is 0.5 and the primary normalized noise is 0.05, with a separate validation panel. The recorded history seed and generated history have distinct meanings. The block horizon, model-predicted endpoint, trust domain and chunk-policy supervision are adaptations. Evaluation uses model-label diagnostics and downstream physical students for CCIL histories. [CCIL paper](https://arxiv.org/html/2310.12972v2) · [Pinned reference implementation](https://github.com/personalrobotics/CCIL/tree/f656990a4cb9e94cee9726e19a20a7deef918002)
- **Paired unchanged labels.** Copy precisely the accepted continuation histories, source IDs and recorded suffixes, replace their corrected block by the original expert commands, and recompute endpoint, native component and follow-through metrics. This control is admissible to the paired student by construction. Continuation/direct and continuation/geodesic use their own pairwise accepted intersections. The geodesic cohort is selected by an ID hash before solving.
- **Filtering and costs.** Each learned model uses a five-neighbor joint history/command index built from training transitions; its threshold and three replay/follow thresholds come from original validation data. The oracle is explicitly privileged and exempt from learned support. A useful label meets native bounds, model-replay and support checks, the model endpoint infinity-norm condition, at least 5% improvement, and the recorded follow-through condition from the actual candidate endpoint. All attempts retain their reasons and measured cost, including failed attempts. The model-work and time summaries separate source JVPs, endpoint JVPs/Jacobians and inherited geodesic initialization. A wall clock, a derivative call and a model transition count measure different resources.

The normalized endpoint tolerance is `1e-8 + 1e-7*max(1, ||y||∞)`. Direction compatibility uses `1e-9 + 1e-7*||v||₂`. The native Push-T replay caps are 10 px for pusher and block positions and 5° for orientation. Selection requires at least 90% reliable expert replays and at least 10% useful full-bank continuation labels at the primary 25 px radius. It selects the smallest eligible B in 4,8,12,16, using the FM validation bank. Final runs import the pilot evidence, refit and recalibrate per pipeline seed, and retain the frozen horizon. The 10/50 px sensitivity and CCIL noise panels never substitute for the primary gate. [Solver defaults and operations](src/rechunk/geometric/solvers.py) · [Geodesic optimizer](src/rechunk/geometric/geodesic.py) · [Banks and gates](src/rechunk/geometric/banks.py) · [Stage graph and selection](src/rechunk/geometric/pipeline.py)

## Physical evaluation

For held-out matched histories, each teacher or student independently reconstructs the recorded source and applies the same saved prefix. Push-T uses full-prefix replay from the original start, disposable native continuations, observation/hidden-motion checks and rendering invariance. Contact, rotation and velocities are evaluation diagnostics. There is no pose-only initialization of mid-episode branches. Unavailable reconstructions, early exits and partial exposure retain their original case IDs.

Closed-loop evaluations use each student's own decisions. Pendulum starts at genuine h[1], executes three commands before t=4, replans every four commands and runs on its original 80-step clock. The five bias levels and three pulse times are predeclared. Recovery requires ten consecutive post-pulse states within the angle/velocity limits. Nominal results deduplicate zero-bias schedules and use the whole-clock hold. The full final pendulum bank contains 600 matched cases per proposer seed and the corresponding closed-loop grid. Final Push-T uses up to 256 stratified cases from 11 source episodes and 50 fixed native resets per training seed. Measured onset triggers the four-command magnitude-ten condition. Exposure and censored recovery are separate fields. A teacher can execute its entire B-command block; a deployed student replans at K. [Physical evaluation](src/rechunk/geometric/evaluation.py) · [Physical branch and pulse tests](tests/test_geometric_evaluation.py)

## Independent mathematical checks

The SciPy native-coordinate RK45 calculation integrated 132 cases over 11 initial angles, two gains, three pulse times and both signed biases. Maximum sampled absolute torque was **7.23453197940** and maximum terminal-history residual **2.44 × 10⁻¹⁵**. It uses independent analytic derivatives. The torch production code separately recovered the published example and the native last-three-action minor. A nonlinear geodesic also matched an independent optimizer with the constraint eliminated. On the published pendulum case the production geodesic's interpolation defect decreased from approximately 2.29 × 10⁻⁶ to 5.85 × 10⁻⁷ from four to eight intervals. [Native regression record](artifacts/geometric/verification/pendulum_oracle_132.json) · [Analytic and numerical solver tests](tests/test_geometric_solvers.py)

| Addendum verification | Observable check |
|---|---|
| Weighted affine projection and coordinates | Compare continuation/direct/one-shot and joint geodesic with an independent constrained solution, including off-diagonal SPD metrics and a transformed coordinate system. Inspect the free terminal action and energy. Configured Q/R propagate through real teacher cases. |
| Rank and derivative correctness | Test tall full-column-rank incompatible systems and rank-deficient compatible directions. Finite-difference the source JVP and full terminal Jacobian. Check history/action dependencies and unchanged frozen parameters. |
| Nonlinear boundary and mesh | Test nonlinear first-order versus integrated lifts, native torque/final velocity, terminal fiber stationarity, cost relative to the feasible initialization, interpolation defects and tighter tolerances. |
| Failures and CCIL | Exercise nonfinite models/derivatives, singularities, budgets, bound encounters, invalid charts, failed initialization and radius rejections. Check fixed proposed terminal commands, zero noise, and genuinely distinct Q and Euclidean distances. |
| Timing and provenance | Test final observed transition, complete scalar and two-dimensional commands, B>K and B=H, no future command in history, learned-vs-oracle separation, invalid natural proposals, independent CCIL IDs, immutable selections and paired controls. |
| Resume and policy dispatch | Interrupt both model and student fits at optimizer boundaries. Compare final model/EMA weights, optimizer state, draw order, sampling and validation selection with the uninterrupted run. Both families perform genuine losses and sampling using mixed training data. |
| Graph and output integrity | Change a parent receipt, config or label lineage and check rejection. Exercise empty sets, training-free diagnostics, interrupted report rendering and relocation. Validation checks each candidate's source, bank, model, calibration, recorded suffix and panel denominator. |

[Data and forecast tests](tests/test_geometric_data_models.py) · [Cross-stage tests](tests/test_geometric_pipeline.py) · [Configured metric and proposal tests](tests/test_geometric_profile_metrics.py) · [Parent reuse tests](tests/test_geometric_final_parent.py) · [Report interruption/portability test](tests/test_geometric_report.py)

## Smoke results

These are development results on validation episodes. Each task fitted a neural model for 50 updates and fitted FM and DP demonstration-only proposers for 50 updates apiece. The smoke widths are 32 for the neural dynamics and 16 for policies; pilot/paper widths are 256 and 64. Each ordinary demo policy saw 800 original windows. Each available augmented student also saw 800 presentations, split into 600 original and 200 synthetic presentations with replacement.

### Pendulum recovery

The structured regression on 3,160 original training transitions had design rank three. Its fitted coefficients were (0.9849999999999997, 0.9810000000000016, 0.10000000000000014). Its forecasts agreed with the original demonstrations to floating-point precision. Nevertheless, all eight natural FM prefixes in its validation bank failed the learned joint support check. The neural model's mean one-step errors were 0.00914 rad and 0.0914 rad/s; mean 16-step errors were 0.14369 rad and 0.0839 rad/s. All eight neural replay anchors failed the joint native reliability condition. [Structured fit and design](artifacts/geometric/runs/pendulum_smoke/seeds/17/fit/structured/manifest.json) · [Neural forecast errors](artifacts/geometric/runs/pendulum_smoke/seeds/17/fit/neural/diagnostics.json)

| FM validation method, B=4 | Oracle accepted / attempted | Structured accepted / attempted | Neural accepted / attempted |
|---|---:|---:|---:|
| Continuation | 1/8 | 0/8 | 0/8 |
| Direct | 2/8 | 0/8 | 0/8 |
| One-shot | 0/8 | 0/8 | 0/8 |
| CCIL-style, independent proposals at σ=0.05 | 3/8 | 3/8 | 0/8 |
| Joint geodesic, preselected subset | 2/2 | 0/2 | 0/2 |

Six of the eight oracle continuation attempts had `recorded_follow` as their primary rejection; one encountered inadmissibility. Exact reference dynamics make the independently calibrated follow-through discrepancy extremely small. The numerical endpoint tolerance alone does not ensure acceptance under that additional gate. Geodesic can refine an endpoint-feasible continuation initializer even when its label subsequently fails the recorded-data filter. Its denominator is the preselected subset. Natural CCIL estimates concern a different input distribution. [All validation panels, banks and attempt paths](artifacts/geometric/runs/pendulum_smoke/seeds/17/screen/index.json)

Of the 16 oracle training proposals, continuation accepted 2, direct 1 and one-shot 0. At its primary noise scale CCIL accepted 6/16; the oracle geodesic accepted 2/2 on its hashed training subset. The diagnostic grid trained the FM oracle-continuation and unchanged students on their identical two input IDs. Four policies (two demonstration-only, two oracle-data FM students) actually ran; fourteen attempted augmentation conditions were unavailable. The 240 matched and closed-loop rollout rows all failed their scheduled recovery criterion. Several disturbances were partial or unexposed. The privileged oracle result establishes a real train/generate/train path. Learned-model policy efficacy remains unmeasured. [Label sets](artifacts/geometric/runs/pendulum_smoke/seeds/17/labels/index.json) · [Students](artifacts/geometric/runs/pendulum_smoke/seeds/17/students/index.json) · [Evaluation](artifacts/geometric/runs/pendulum_smoke/seeds/17/evaluate/evaluation.json)

### Push-T

| Native open-loop validation error, mean | 1 command | 4 commands | 16 commands | 28 commands |
|---|---:|---:|---:|---:|
| Pusher position, px | 9.48 | 36.47 | 99.57 | 122.14 |
| Block position, px | 2.74 | 10.91 | 42.46 | 74.44 |
| Absolute wrapped block angle, degrees | 1.49 | 5.88 | 22.84 | 39.23 |

At B=4, 8, 12 and 16, **0/8** FM validation anchors met the native reliability rule and **0/8** yielded useful continuation labels at the primary radius. The explicit selection result was `no_eligible_horizon`. The rank and compatibility records give another reason a four-command compensation can fail, even with well-behaved retained singular values. All candidates remain in the denominator. The graph ran baseline policies, original-data forecasts, held-out-style development replay and report generation. The real Push-T augmented-student path remains scientifically unexercised because the gate blocked it. The model forecasts, physical replay and analytic/fixture student tests are independently checkable. [Original validation forecasts](artifacts/geometric/runs/pusht_smoke/seeds/17/fit/neural/diagnostics.json) · [Horizon decision](artifacts/geometric/runs/pusht_smoke/selection.json) · [Student statuses](artifacts/geometric/runs/pusht_smoke/seeds/17/students/index.json)

## Commands exercised

The terminal invocations below reproduce the final acceptance checks from the repository root. Runs used Python 3.11.15 and PyTorch 2.10.0+cu128 on this host. All scientific smoke computations used CPU. Local QA also used Ruff 0.14.4, Git inspection against both recorded revisions and an independent inspection of decoded film frames.

```bash
export RECHUNK_GEOMETRIC_ROOT="$PWD/artifacts/geometric"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYGAME_HIDE_SUPPORT_PROMPT=1
g() { uv run --locked python -m rechunk.geometric "$@"; }

uv sync --locked --python 3.11
g doctor --root "$RECHUNK_GEOMETRIC_ROOT"
g prepare --task pendulum_recovery --root "$RECHUNK_GEOMETRIC_ROOT"
g prepare --task pusht --root "$RECHUNK_GEOMETRIC_ROOT"
uv run --locked pytest -q
uv run --locked python -m rechunk.geometric.oracle_regression \
  --out "$RECHUNK_GEOMETRIC_ROOT/verification/pendulum_oracle_132.json"
uv run --locked pytest -q \
  tests/test_geometric_policies.py::test_mixed_policy_fit_and_resume \
  tests/test_geometric_data_models.py::test_structured_identification_oracle_derivatives_and_resume

for study in pendulum pusht; do
  run_dir="$RECHUNK_GEOMETRIC_ROOT/runs/${study}_smoke"
  g plan --config "configs/geometric/${study}_smoke.yaml" \
    --root "$RECHUNK_GEOMETRIC_ROOT" --run-dir "$run_dir" --device cpu
  g run --run-dir "$run_dir" --through report --resume
  g validate-artifacts --run-dir "$run_dir"
  g status --run-dir "$run_dir"
  g select --run-dir "$run_dir"
  g run --run-dir "$run_dir" --through report --resume
  g report --run-dir "$run_dir" --rebuild
  g validate-artifacts --run-dir "$run_dir"
done
```

A separate integration driver exercised the actual pilot → imported final selection → paper parent → focused geodesic chain on each task. Its explicitly reduced profiles use one seed, one optimizer update, one screen case, two training proposals, and bounded solver work. It checks the hashes of the imported model, proposer and training bank. The pendulum final check included all 40 held-out episodes at one phase and two biases (160 rollouts in each final study). The Push-T final check covered the 11 held-out source episodes and one native reset with nominal and disturbance schedules (24 rollouts per final study). The normal final configurations retain their complete predefined grids. [Driver](scripts/verify_geometric_final_chain.py) · [Pendulum chain results](artifacts/geometric/verification/pendulum_final_chain/verified.json) · [Push-T chain results](artifacts/geometric/verification/pusht_final_chain/verified.json)

```bash
for study in pendulum pusht; do
  uv run --locked python scripts/verify_geometric_final_chain.py \
    --task "$study" --root "$RECHUNK_GEOMETRIC_ROOT" \
    --out "$RECHUNK_GEOMETRIC_ROOT/verification/${study}_final_chain"
done
```

The acceptance tests include recovery from a deliberate stop immediately after optimizer updates. They compare stochastic samples, original/augmented draw order, selected model weights and optimizer tensors against uninterrupted training. The report interruption test raises during plotting, confirms that the last published page still works, then damages a copied gallery and verifies detection. The first end-to-end pass found a checksum error in paired unchanged rows that inherited their parent's signature. The final implementation signs the derived body once, has a regression for that case, and validates all of the regenerated attempts. [Optimizer resume test output](artifacts/geometric/verification/optimizer_resume.log) · [Runtime doctor](artifacts/geometric/verification/doctor.log)

## Physical records, inspected figures and videos

The final repository-wide run passed **105 tests** in 17.06 s, with 18 PyTorch deprecation warnings. Both canonical runs passed `validate-artifacts`. A second `run --through report --resume` verified and reused all five computational receipts and the completed report. Separate `report --rebuild` processes read saved records and reproduced the same published editions. A second check copied JSON records to empty directories, prohibited checkpoint and original-dataset loading, and reproduced both edition hashes. [Numeric-only reconstruction log](artifacts/geometric/verification/numeric_only_report.log) The initial Push-T shell pipeline ended with signal 15 after the report receipt had been written. Repeating the command returned success and verified every parent/output, including the independent artifact validation. [Test log](artifacts/geometric/verification/pytest.log) · [Pendulum validator](artifacts/geometric/verification/pendulum_validation.log) · [Push-T validator](artifacts/geometric/verification/pusht_validation.log) · [Pendulum resume](artifacts/geometric/verification/pendulum_resume.log) · [Push-T resume](artifacts/geometric/verification/pusht_resume.log)

| Final canonical measurement | Pendulum | Push-T |
|---|---:|---:|
| Validation teacher rows, including additional method/sensitivity panels | 159 | 296 |
| Physical teacher audit rows | 46 | 18 |
| Audited accepted corrective attempts | 3 across 2 source IDs, all oracle | 0 |
| Finite physical endpoints independently checked, including control branches | 97 | 22 |
| Complete physical suffix errors independently checked | 74 | 22 |
| Matched / closed-loop student rollout rows | 120 / 120 | 16 / 8 |
| Fully exposed / partial / unexposed nonzero closed-loop pulses | 32 / 16 / 48 | 4 / 0 / 0 |
| Publication figures / MP4–GIF pairs | 12 / 6 | 10 / 2 |
| Relative link references checked by the CLI | 89 | 63 |

For the pendulum audit, physical rejoining under the accepted oracle corrections reached normalized RMS errors between about 10⁻¹⁶ and 6 × 10⁻¹⁶. For Push-T, only 3 of 8 nonzero matched cases received a full pulse; 5 were unexposed. The two demo policies had zero successes on this small development grid. Recomputing normalized endpoint and suffix RMS from native poses and applied commands matched the stored values within 1.78 × 10⁻¹⁵ over both tasks. All 264 policy outcomes were rescored. The verification checks the native hold/coverage criteria, clock boundaries and zero-bias deduplication. [Pendulum recomputation](artifacts/geometric/verification/inspection/pendulum_smoke.json) · [Push-T recomputation](artifacts/geometric/verification/inspection/pusht_smoke.json)

The standalone galleries were copied to unrelated directories and all MP4s and GIFs decoded. Frames have a 10 Hz native clock. The pendulum oracle preselected example at q=52, B endpoint 56 shows unchanged, continuation, direct, one-shot, geodesic, and trained student commands where available. It distinguishes an executable rejected trial from a case that passed the frozen teacher gates. The separate geodesic success example at q=60 uses a diagnostic outcome-based selection. The Push-T FM case shows unchanged/model divergence and student execution at q=56 and endpoint 60. The DP case reaches q=124 and endpoint 128. Missing corrective executions have explicit reasons. Their native teacher/unchanged commands, predictions and true trajectories remain in the downloadable case records.

| Inspected output | Links to final edition |
|---|---|
| Pendulum physical motion and phase space | [Synchronized preselected MP4](artifacts/geometric/runs/pendulum_smoke/report/editions/42a6d60662bd9f03/media/preselected-17-fm-oracle-09a360e6654ce7ee0b0bf4c8.mp4) · [Diagnostic geodesic GIF](artifacts/geometric/runs/pendulum_smoke/report/editions/42a6d60662bd9f03/media/diagnostic-accepted-17-fm-oracle-6d292552cc3071e13b483355.gif) · [Pendulum dynamics PDF](artifacts/geometric/runs/pendulum_smoke/report/editions/42a6d60662bd9f03/figures/pendulum-dynamics.pdf) |
| Solver work and geometry | [Pendulum mesh energies and interpolation defects](artifacts/geometric/runs/pendulum_smoke/report/editions/42a6d60662bd9f03/figures/geodesic.pdf) · [Push-T initial failed lift, rank and tolerance](artifacts/geometric/runs/pusht_smoke/report/editions/f78f05c557b37762/figures/continuation.pdf) · [Observed completion cost curves](artifacts/geometric/runs/pusht_smoke/report/editions/f78f05c557b37762/figures/cost-curves.pdf) |
| Push-T physical motion and forecast accuracy | [FM episode 39 MP4](artifacts/geometric/runs/pusht_smoke/report/editions/f78f05c557b37762/media/preselected-17-fm-neural-8a3f3ac7f7632261f6618303.mp4) · [DP episode 132 GIF](artifacts/geometric/runs/pusht_smoke/report/editions/f78f05c557b37762/media/preselected-17-dp-neural-966fa795cbe16cde148c4cdf.gif) · [Validation native error PDF](artifacts/geometric/runs/pusht_smoke/report/editions/f78f05c557b37762/figures/world-models.pdf) |
| Student effects and uncertainty | [Pendulum per-seed performance](artifacts/geometric/runs/pendulum_smoke/report/editions/42a6d60662bd9f03/figures/student-performance.pdf) · [Planned/trained/measured seed counts and estimates](artifacts/geometric/runs/pendulum_smoke/report/editions/42a6d60662bd9f03/numbers/across-training-seed-estimates.csv) |
| Decoded frames and scientific plot contact sheets | [Pendulum](artifacts/geometric/verification/inspection/pendulum_smoke-42a6d60662bd9f03-frames-and-plots.jpg) · [Push-T](artifacts/geometric/verification/inspection/pusht_smoke-f78f05c557b37762-frames-and-plots.jpg) |

The plotted failed Push-T B4 lift in episode 56 at t=12 has eight retained singular values, directional residual 3.42 × 10⁻⁴, and tolerance 2.15 × 10⁻⁸ at s=0. The figure distinguishes this failed first evaluation from an accepted deformation step. Other visual checks included separating model forecasts from physical poses, showing native torques and replan times, plotting mesh energies on a common scale, and labeling selected diagnostic cases. Underlying tables distinguish original validation forecasts, model-only screen/label outcomes and physical observations. Seed-level uncertainty and paired differences use independent training seeds; measured counts of one leave SE and confidence intervals empty. A constructed multi-seed test verifies that duplicating a seed's trials leaves its between-seed uncertainty unchanged.

```bash
export RECHUNK_GEOMETRIC_ROOT="$PWD/artifacts/geometric"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python \
  scripts/verify_geometric_native_media.py --root "$RECHUNK_GEOMETRIC_ROOT" --check-numeric-rebuild
```

## Remaining scientific and operational limits

- The learned Push-T gate blocked all real augmentation branches, and the learned pendulum neural teacher also had zero useful coverage. The real positive augmentation tests used the **pendulum oracle**. A separate two-update DP fit consumed the two real FM-authored oracle-continuation labels and sampled a legal 16×1 chunk. This generic-loader check uses a different proposer family from the official DP comparison. [Cross-family DP record](artifacts/geometric/verification/cross_family_dp/manifest.json) Relative recovery performance remains an open empirical question.
- The smoke policies saw 50 updates and one seed. The full five-seed native evaluations, runtime, availability of common successful labels, student effect sizes and training-seed uncertainty remain open. The full pilot, paper and focused training budgets are for the user to run. The two tiny final-chain checks used explicit integration-test budgets.
- Continuation can encounter an incompatible direction, singularity or native/support boundary. The joint solver searches for a local stationary feasible path, initialized by a successful continuation solve. A failed initialization, boundary-limited search or unresolved mesh gives no certificate about existence or global minimality. Reported defects use three additional samples per segment. Endpoint history matching also leaves hidden Push-T contact state unconstrained.
- The oracle's empirical follow-through tolerance lies near machine precision. That filter excluded corrections that satisfied the separately specified numerical endpoint tolerance. The retained records expose both errors. No screening threshold or physical success criterion was loosened in response to the smoke outcomes.
- The observed validation screen took approximately 6.4 s for pendulum and 339.3 s for Push-T on this host. Adaptive solves make large-run time and storage data-dependent. Compute curves are retrospective completion thresholds. No equal-wall-budget superiority claim was tested. The canonical compute/physics path was exercised on CPU; CUDA availability was checked, while long GPU fitting, cross-device bitwise reproducibility and cloud logging were outside this validation.
- Full-run resume requires the original datasets and recorded parent paths. The HTML, figures, media and numerical tables in a copied `report/` are portable. Original scientific outputs and preliminary debugging galleries remain in the local artifact namespace. Published smoke links above point to the final verified editions.

## Supplementary validation commands

This real-data DP compatibility check used the final smoke artifact and wrote a separate verification checkpoint.

```bash
export RECHUNK_GEOMETRIC_ROOT="$PWD/artifacts/geometric"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python - <<'PY'
import os
from pathlib import Path
import numpy as np
from rechunk.geometric.data import Data
from rechunk.geometric.policies import fit_policy, load_policy
from rechunk.geometric.protocol import checked

root = Path(os.environ["RECHUNK_GEOMETRIC_ROOT"])
run = root / "runs/pendulum_smoke"
data = Data.open("pendulum_recovery", root)
config = {**checked(run/"plan.json")["config"], "dp_steps": 2, "policy_batch": 4, "M": 2}
rows = checked(run/"seeds/17/labels/datasets/fm/oracle/continuation.json")["rows"]
path = fit_policy(data, "dp", config, 17, root/"verification/cross_family_dp", "cpu", labels=rows)
raw, applied = load_policy(data, path, "cpu").sample(np.array(rows[0]["history"]), 314)
assert raw.shape == applied.shape == (16, 1) and np.array_equal(data.project(raw), applied)
print(path)
PY
```

The optional generic-pretraining packages present in the initial workspace were restored after the mandated base-environment test. No package requirement or lockfile change was necessary.

```bash
uv sync --locked --python 3.11 --extra generic-pretraining
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked --extra generic-pretraining pytest -q
```


## Completion review

| Addendum requirement | Final disposition |
|---|---|
| 1. Dimension-aware shared infrastructure | Exercised on scalar pendulum and two-command-coordinate Push-T, including different final-observation clocks and masks. |
| 2. Adaptive endpoint-preserving continuation | Verified against the analytic/KKT and native oracle cases; the empirical screen includes paths rejected at their first tangent. |
| 3. Joint geodesic optimizer | Independent nonlinear optimum, free terminal controls, tangent stationarity, same-mesh feasible energy and multiple meshes tested. Real oracle cases passed. |
| 4. Controls and CCIL adaptation | Direct, one-shot, exact paired unchanged and independent fixed-action/history-root CCIL ran on saved banks. All-failure and common-success comparisons remain visible. |
| 5. Ordinary FM and DP with augmentation | Actual demo fits/samplers on both tasks, paired real oracle FM student fits, real cross-proposer DP compatibility fit, and separate controlled regression tests. |
| 6. Filtering and physical evaluation | Learned-only gating, explicit oracle privilege, full-prefix native branching, matched and closed-loop trials, censored/partial exposure, and independent physical rescoring verified. |
| 7. Numerical records and visuals | Both stand-alone galleries regenerated from JSON, decoded and inspected; figure PDFs, numeric tables, per-seed uncertainty and synchronized MP4/GIF pairs validated. |
| 8. Reduced end-to-end validation | Both canonical smoke graphs and both reduced final/parent chains completed. The selected scientific failure statuses remain part of the results. |
| 9. Handoff and limits | Reproducible user commands are in the runbook, with actual validation commands and unresolved efficacy/scale limits recorded above. |

The unmodified full pilot and model-diagnostic profiles were also planned under a separate verification namespace. All 41 frozen protocol fields agreed across each task's pilot, paper and focused profiles. This checked the launch configurations without starting full training.

```bash
for profile in pendulum_pilot pusht_pilot pendulum_model_diagnostic; do
  uv run --locked python -m rechunk.geometric plan \
    --config "configs/geometric/$profile.yaml" --root "$RECHUNK_GEOMETRIC_ROOT" \
    --run-dir "$RECHUNK_GEOMETRIC_ROOT/verification/plan_only/$profile" --device cuda
done
```

## Geometric training telemetry and demonstration audit, 2 December 2026

The seed-17 pendulum pilot already had a signed fit receipt before this change. Its oracle, structured and neural models and two demonstration policies were published under the group `pendulum_pilot` in the new W&B project. The W&B API returned five finished jobs, 20 distinct neural optimizer-step measurements and 11 per policy, including after a repeated online backfill. All three selected world-model GIFs downloaded from W&B and decoded to 17 distinct-time frames at 760 × 376. The neural checkpoint was selected at update 4,750. The selected policies were additionally measured on 128 original validation window draws each, using their own objective and CPU noise stream. The FM velocity MSE was 0.0145084 and the DP v-prediction MSE was 0.00428954. The original fit receipt still verifies as `620372fa988dd437aeee9f24d926ca49751f19bc376318ab06df70a363a0fd94`. [W&B pilot runs](https://wandb.ai/ricvalp/rechunk-geometric-corrections) · [Commands and tracking semantics](RUN_EXPERIMENTS.md) · [Demonstration audit](PENDULUM_DEMONSTRATIONS.md)

The full suite passed 117 tests. An independent CPU comparison against commit `96ffdea1` ran eight optimizer updates each for the neural world model, FM and DP with W&B offline. We compared learned weights, optimizer states, RNG states, historical scientific loss measurements and selected weights, including EMA. All compared values matched bitwise. Both policies also resumed from legacy step-two checkpoints and produced byte-identical selected policies after four updates. Existing plans may resume across the exact verified pair of source digests. Newly completed stage receipts record the executing source digest.

A separate four-update pendulum profile exercised the complete graph, online-style progress with the real offline W&B SDK, and subsequent replay of all completed stages. The first verification profile requested a single evaluation episode and correctly failed the paired-controller check. A fresh verification profile used both controllers of one validation group. The teacher recorded 41 validation attempts and 29 training attempts across its method panels. Both demo policies reached physical evaluation. No augmented student dataset qualified in this reduced profile. The artifact validator verified 12 figures, five movies and 84 report links. The pilot teacher screen and the paper studies remain user-launched.
