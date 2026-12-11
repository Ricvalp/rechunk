# Codex addendum: world-model-first, single-trajectory Push-T

**Date:** 10 December 2026  
**Repository:** <https://github.com/Ricvalp/rechunk>  
**Immediate priority:** obtain a demonstrably accurate, differentiable Push-T world model using a substantially broader dynamics dataset, then study geometric corrective targets around one expert trajectory.  
**Experiment:** one expert trajectory supplies the FM policy's original supervision; a separately pretrained world model supplies accepted corrective examples; evaluation measures recovery from execution perturbations and eventual task completion around that demonstrated behavior.

## 0. Assignment and precedence

Implement this as a new, separately named experiment in the existing repository. Read the current repository instructions, `ADDENDUM_GEOMETRIC_CORRECTIONS.md`, `IMPLEMENTATION_GEOMETRIC_CORRECTIONS.md`, `RUN_EXPERIMENTS.md`, and the world-model documentation before editing. Inspect the current checkout; preserve useful work completed since these documents were written.

This addendum changes the priorities and data budget of the earlier Push-T experiment:

- World-model training may use all compatible, deduplicated dynamics-training data, including additional public demonstrations and measured simulator exploration. It is not limited to the old 185-episode training subset.
- Exactly one selected demonstration supplies the original policy-training targets. Additional dynamics trajectories must not enter the policy's imitation-learning loader.
- Accurate dynamics, including local action response near contact, are the first scientific milestone. Do not spend the main experiment budget generating thousands of labels with an inadequate model.
- The first downstream experiment uses ordinary FM, a frozen demonstration-only proposer, and endpoint-preserving continuation with `R=I`. Existing direct-solve infrastructure supplies a comparison. Geodesic optimization, diffusion replication, learned metrics, and revision-policy mechanisms are deferred from this addendum's required scope.
- Existing pendulum and historical benchmark experiments remain independently runnable. Create new manifests, profiles, and output directories rather than relabeling historical results.

For this new experiment, these instructions supersede the earlier restriction that simulator outcomes may never enter world-model training. **Additional dynamics collection is allowed and must be counted.** Simulator outcomes still may not silently supply, modify, or filter the primary learned-model corrective labels. Such filtering would be a separately named experiment.

The intended claim is **single-demonstration policy supervision with broad dynamics pretraining**. It is not learning the entire system from one physical trajectory.

### Ready-to-paste launcher

> Read `ADDENDUM_PUSHT_SINGLE_TRAJECTORY.md` and the referenced repository instructions, then implement the staged experiment in the existing checkout. Prioritize a strong low-dimensional differentiable Push-T world model: audit and expand the data, verify simulator/action compatibility, train with multi-step rollout supervision, and evaluate both trajectory predictions and local action sensitivities. Keep the world-model dataset separate from the single policy demonstration. Implement a machine-readable readiness gate and a resumable world-model-only workflow; do not start production corrective augmentation until that gate passes. Reuse and adapt the existing geometric solver and ordinary FM infrastructure for the later stages, preserving the method's exact model-replayed anchor, full terminal-history constraint, and acceptance accounting. Work autonomously through implementation, meaningful numerical/data-integrity tests, short end-to-end validations, and visual inspection. Provide exact tested commands for larger training, resume, evaluation, and report-only runs. Do not claim that a smoke run establishes model accuracy or that low training loss establishes readiness. If a scientific gate fails, retain the failure evidence and produce a concrete diagnosis and next experiment rather than weakening the criterion silently.

## 1. Stages and deliverables

| Stage | Work | Evidence required before progressing |
| --- | --- | --- |
| A. Data and environment | Inventory, retrieve, deduplicate, harmonize, split, and replay-check dynamics data. | Dataset manifest, compatibility report, verified action/time contract, usable held-out evaluation sets. |
| B. World model | Train and compare strong differentiable observation-history models; improve coverage and multi-step prediction. | Native-unit error curves, contact-stratified results, sensitivity checks, forecast videos, readiness report. |
| C. Teacher pilot | Freeze the selected model; train a one-demo FM proposer; generate a small immutable query bank and solve corrections. | Model endpoint residuals, compatibility/coverage results, independent simulator audits. |
| D. Policy experiment | Train matched FM students on one demo with or without the accepted labels. | Held-out perturbation recovery and task completion, including nominal execution. |

Implement the interfaces needed for all stages, but make A–B independently usable. A dedicated world-model run ends with its readiness report. An explicitly invoked end-to-end workflow may progress after the configured readiness checks pass; no extra manual approval is needed for routine implementation steps.

Distinguish two kinds of completion: software can be implemented and validated even if the learned model fails the scientific readiness gate. Report both statuses. Full training is resumable and uses an explicit resource/update budget; never report planned or unexecuted training as completed.

## 2. Integrate with the current repository

Repository documentation and the tree were inspected at `79565e2852c0bfab615890e3d54e93c6da4dc669`. This is a starting point for integration, not a claim that the current experiments or tests were rerun. Relevant existing components include:

- `src/rechunk/models/dynamics.py`, `src/rechunk/models/fit.py`, and `configs/world_model/`;
- `src/rechunk/geometric/models.py`, `data.py`, `banks.py`, `solvers.py`, `policies.py`, `evaluation.py`, and `pipeline.py`;
- `src/rechunk/environments/original_pusht/`, `src/rechunk/environments/pusht.py`, and `configs/data/pusht.yaml`;
- existing W&B tracking, resumable checkpoints, forecast rendering, simulator replay, and local reports.

Reuse these components where correct. Do not create a second incompatible model loader or silently retain a legacy cost-optimization teacher under the continuation name. The existing model reports describe relatively good pusher prediction alongside substantially poorer block prediction; use that as a reason to strengthen validation, not as evidence about new runs. [R1]

The major integration requirement is to make these separate first-class inputs:

1. `dynamics_train_manifest` and its validation/test manifests;
2. `policy_demo_manifest`, containing exactly one trajectory ID;
3. an immutable `world_model_checkpoint` with its observation/action contract and normalizer;
4. `candidate_bank`, `correction_bank`, and physical evaluation manifests.

The geometric pipeline must load the pretrained world model without refitting it on the single policy demonstration. A `single_demo` option must never accidentally restrict the dynamics loader. Conversely, selecting a large dynamics dataset must never broaden the policy-target loader.

Freeze and record coordinate transformations. A normalizer fitted on dynamics-training data may be shared if this auxiliary information is explicitly declared and identical for all policy conditions. Alternatively, keep the policy's task-defined normalization and convert at the adapter boundary. In either case, check round trips and derivatives; do not mix normalized solver increments with native-coordinate action bounds.

## 3. Build a broader dynamics dataset

### 3.1. Sources to audit

The following are concrete starting sources, not permission to assume that all files are independent or compatible:

| Source | Verified information | Required handling |
| --- | --- | --- |
| Original Diffusion Policy Push-T | The standard release has 206 episodes and 25,650 recorded frames. Original Zarr includes 5D pose observations, 2D actions, images, keypoints, and a contact-count field. [S1, S2] | Retain as the canonical environment/data reference and preferred source of the single policy demonstration. |
| LeRobot `lerobot/pusht` | Its card lists the same 206 episodes and 25,650 frames; `observation.state` is only the 2D pusher position. [S2] | Treat as an alternate encoding of the standard data, not an additional 206 demonstrations or a replacement for full block-pose observations. |
| DINO-WM `pusht_noise` | The paper reports 18,500 trajectories produced by replaying the released expert actions with noise. [S3] The official loader supports state, absolute/relative actions, sequence lengths, and optional pusher velocities. [S4, S5] | High-priority candidate for extra dynamics coverage. These are additional simulator outcomes descended from demonstrations, not 18,500 independent human demonstrations. Inspect actual archive contents and compatibility. |
| GPC Push-T world-model data | The paper reports 500 expert demonstrations, six sets of 500 perturbations, and seven long trajectories; the official repository links a public world-model data release. [S6, S7] | High-priority second candidate. Enumerate the current Zarr stores and episode boundaries; the release contents may differ from the paper's summary. Do not hard-code that count or assume no overlap with other sources. |
| Additional local data | Existing project recordings or new measured rollouts in the pinned simulator. | Admit through the same schema, provenance, split, and compatibility checks. |

Start with metadata and low-dimensional arrays. There is no need to download or decode every RGB video for the state-based milestone if the data source permits selective retrieval. Record source URLs, revisions, checksums, declared licenses/notices, observation fields, action definitions, and retained/excluded counts. Use an explicit source allow-list in the resolved configuration.

Do not impose a 200/206-episode cap. Use every eligible training trajectory from the compatible pool recorded in the source manifest, with proper held-out data. Do not keep searching indefinitely for a hypothetical largest dataset: implement these concrete sources, a reusable adapter interface, and a measured fallback collection procedure.

### 3.2. Canonical transition contract

For this experiment, retain the repository's original Push-T environment unless a deliberately separate condition is named. The current data configuration specifies absolute pusher targets, 0.1-second command ticks, 0.01-second physics ticks, legacy seeded reset behavior, and the original coverage criterion. Verify the pinned implementation and controller settings rather than inferring them from a dataset's name. [R2]

Use the causal convention:

```text
observe o[t]
issue the actual bounded command a[t]
advance the simulator for one control tick
observe o[t+1]
```

For low-dimensional modeling, retain the measured pusher position, block position, and block orientation. Encode orientation periodically, as in the repository's sine/cosine representation. The command target is not the measured pusher position.

For every source, establish:

- coordinate units, axis ordering, orientation convention, block geometry and reference point;
- absolute versus relative commands, action scaling, clipping, controller gains, control interval, and physics substeps;
- observation timing, previous-command alignment, terminal observations, padding, and true episode lengths;
- simulator/physics version, friction, damping, mass/inertia, reset ordering, and any shape or domain randomization;
- whether stored velocities are measured simulator quantities, estimates, or absent.

DINO-WM requires particular care: its loader can read `abs_actions.pth` or `rel_actions.pth`, divides raw actions by an action scale, and then normalizes them. Its environment applies its corresponding scale and relative-action convention. Prefer a verified conversion of raw absolute targets into the canonical contract; do not copy already-normalized relative actions into the canonical model. Read `seq_lengths.pkl` so padded rows never become transitions. Optional `velocities.pth` supplies pusher velocity, not a complete simulator state. [S4, S5]

Preserve all original arrays. Store conversions separately with a reversible transformation record where possible. Do not invent missing successors for final archived actions, join episodes, or turn resampled/interpolated observations into purported measured transitions. If a source has incompatible dynamics or an unrecoverable action clock, exclude it from the pooled primary model and report why; its episode count is not worth introducing contradictory training targets.

Replay representative episodes and short branches from each source in its stated environment and in the canonical environment. Check pusher and block positions, wrapped orientation, and contact timing. Different task goal/scoring definitions alone need not make transition data incompatible, but different dynamics do. Do not adopt DINO-WM's planning task or altered object-shape variant as the definition of this Push-T experiment.

### 3.3. Deduplicate and split before building windows

Count separately: physical episodes, source demonstration families, valid transitions, training windows, and later synthetic labels.

Deduplicate across archive mirrors, representations, and local copies using canonicalized state/action sequences, episode fingerprints, and source metadata. Group a demonstration with its noisy re-executions and other known descendants. Split these groups before creating training windows; do not place a nominal trajectory in validation while training on its near-identical noisy descendants.

Use a reproducible group split, initially 80/10/10 where source-family information supports it. Keep source and contact-regime composition visible. This creates a new expanded-data experiment; preserve the historical 185/10/11 manifests unchanged.

If an external archive lacks trustworthy parent IDs, attempt conservative family matching and document remaining uncertainty. Do not claim group-disjoint testing from an arbitrary episode split. A practical fallback is to keep uncertain-lineage material training-only and build validation/test rollouts from separately generated source initializations and controller seeds whose origins are recorded and disjoint. Check near-duplicate overlap explicitly.

The single policy demonstration may belong to the world-model training pool. That is allowed in the primary experiment; record `policy_demo_seen_by_world_model=true/false`, including whether its descendants were used. A leave-source-family-out dynamics ablation is useful later but is not a prerequisite for the first local-recovery study.

### 3.4. Fill coverage gaps with measured dynamics collection

If public data do not cover the intended correction neighborhood, implement a bounded, reproducible collector in the pinned canonical simulator. Useful collection modes are:

- replay expert actions with temporally smooth command offsets/noise;
- branch from verified prefixes and vary approach direction, push duration, and contact timing;
- include separation, re-contact, sliding, object rotation, and unsuccessful pushes;
- use smooth exploratory controls across legal regions, with enough object interaction to avoid a dataset dominated by free pusher motion.

Save actual observations and actually issued commands, plus initial conditions, parent IDs, seeds, and environment metadata. Full simulator states may also be saved for reset/replay diagnostics, but do not silently add their hidden components to the primary policy/model inputs. Failed task executions can still be valid dynamics data.

Do not perturb an observation and reuse the original successor as a dynamics label. Additional samples must be measured transitions. Noise replays, random exploration, and any rollout-collecting controller are auxiliary dynamics resources and must be reported separately from human demonstrations. If a policy trained on many demonstrations is used only as a dynamics collector, declare that provenance and never use its weights or action labels to initialize/train the one-demo FM student.

Keep collection/training, development perturbations, and final perturbation tests in separate manifests with independent random streams. New training data must not be drawn from final test cases after inspecting their outcomes.

## 4. Train a strong differentiable world model

### 4.1. Primary observation contract

Start with the existing low-dimensional history model. For the current `L=2` setup:

\[
h_t=(o_{t-1},o_t,a_{t-1}),\qquad
\widehat\Phi_1(h_t,a_t)=(o_t,f_\phi(h_t,a_t),a_t).
\]

With six encoded observation coordinates and two action coordinates this history has fourteen encoded coordinates. These are observation-history coordinates, not proof of a complete Markov simulator state. In particular, two poses do not automatically identify all velocities and contact-related state.

Diagnose representation limits rather than indefinitely scaling a model with insufficient inputs. A small history-length/model-capacity comparison is appropriate if errors plateau. Longer histories or an explicit learned state may be introduced only with a documented, complete rollout state and consistent history update, policy conditioning, source path, and terminal constraint. Increasing history length also enlarges a full-history endpoint constraint. Do not retain the old mathematical notation while quietly hiding a recurrent state that is reset inside the solver.

A privileged full-simulator-state model may be a diagnostic to estimate the cost of partial observability. Give it a separate identifier and data/input budget. The main experiment must not borrow its hidden states or derivatives without changing the declared condition.

### 4.2. Model choices and training objective

Reuse the smooth residual state MLP as the baseline, including its orientation update. The goal is the best validated model for this purpose, not adherence to that architecture. Compare a bounded set of plausible improvements, such as a larger residual network, a causal history encoder, or a structured kinematic/contact residual model. Choose based on held-out rollout and action-response behavior. Let code inspection and measured failure modes determine the implementation details; a broad architecture sweep is unnecessary.

Requirements for the selected teacher model:

- a deterministic, differentiable rollout in the declared history coordinates;
- meaningful input derivatives with respect to both histories and action sequences;
- valid periodic orientation handling and no accidental dependence on future observations;
- a single model identity throughout each prefix, continuation path, correction, and suffix rollout;
- no NumPy conversion, detached latent reset, or `no_grad` wrapper inside derivative computations.

Freezing parameter learning must leave gradients with respect to input histories/actions available. Use a single selected model as the primary endpoint map. A small independently fitted ensemble can provide disagreement diagnostics; do not switch members inside a rollout or assume its average across different contact outcomes is physically valid.

Train on actual one-step targets and genuinely autoregressive multi-step rollouts. A suitable generic objective is

\[
\mathcal L(\phi)=
\sum_{m\in\mathcal H_{\rm train}}\alpha_m
\frac{1}{m}\sum_{j=1}^{m}
\ell\!\left(\hat o_{t+j}^{(m)},o_{t+j}\right),
\]

where only the initial history is measured and every later input observation is predicted. Use a curriculum from short to longer rollouts if needed. Record all horizon weights and feature weights. A useful starting progression is 1, 2, 4, 8, 16, then the longest correction/suffix-relevant horizon; do not inherit an old one-/two-step loss as the final training objective without testing it.

Use separate physical/normalized errors for pusher translation, block translation, and block orientation. Ensure easy stationary frames and pusher motion do not hide poor object dynamics. Contact-aware sampling or weighting is appropriate, with both the training sampler and natural-distribution validation metrics recorded. Treat archive contact counts as a proxy until their timing is verified.

Make nested, group-consistent data-scaling curves available as an optional diagnostic; they must not delay fitting and validating the full eligible pool. They can help distinguish gains from additional independent origins, additional noisy transitions, longer training, or architecture. Do not assume a larger model or an ensemble necessarily solves poor contact coverage.

Provide training/validation curves, checkpoint selection, learning-rate scheduling, gradient diagnostics, early stopping or a plateau rule, resume, and explicit runtime/update limits. The earlier 5k/20k update caps are not binding for this stronger-model experiment. Compare enough training to distinguish underfitting from a coverage or observability limit. Reuse W&B logging and save all essential metrics/media locally; full training must remain usable without an active tracking connection.

## 5. Define and measure world-model readiness

“Almost perfect” means **accurate enough over the histories, perturbations, contact regimes, and rollout lengths the correction method will actually use**. Do not claim global perfection from a small average loss, and do not wait indefinitely for exact zero error in contact dynamics.

### 5.1. Required validation distributions

Build immutable development banks containing:

1. Held-out recorded action sequences from independent source groups.
2. Physically executed perturbed prefixes followed by prescribed action sequences, including unchanged expert continuations.
3. Prefix-interpolation cases resembling the later continuation path: execute interpolated expert/proposal-like commands in the simulator, then compare model and simulator outcomes.
4. Contact-balanced cases covering free motion, sustained contact, rotation, onset, separation, and re-contact.

The initial off-demonstration bank can use recorded prefixes plus smooth command offsets; it need not wait for policy training. After training the frozen one-demo proposer, add a separate deployment-relevance check on its natural prefixes before large-scale augmentation. New failures are evidence about distribution coverage, not an excuse to reuse final tests for tuning.

Use valid measured histories obtained by executing prefixes. Do not fabricate histories by independently perturbing observation and previous-command slots. For simulator branching, use verified full-prefix replay or a tested full-state snapshot mechanism. Resetting only the five observed pose coordinates generally loses velocity/contact evolution and is not an equivalent branch.

### 5.2. Horizons and errors

The initial policy configuration is `H=16`, `K=4`, `L=2`, with a development panel `B in {4,8,12,16}` and follow-through `L_f=8`. These are starting settings, not claims of optimality or feasibility.

Validate `1 <= K <= H`, `1 <= B <= H`, and `L_f >= 0` in every resolved configuration, including horizon-panel overrides.

Evaluate at least one-step, `K`, `B`, `K+B`, `K+H`, and `K+B+L_f` rollouts where data are available. The maximum initial horizon is 28 native commands. Also evaluate longer free rollouts and full episodes diagnostically, but do not make a whole-episode exact prediction requirement a prerequisite for a short correction study.

The `K+H` horizon is essential: the learner prefix has K commands, and the corrective training target begins at q and has another H commands. From an independently measured query history, also evaluate B- and H-step forecasts directly.

Report per-component median, mean, p90/p95, and catastrophic tail counts in native units. Include endpoint and maximum-over-rollout error. Compare against persistence, causal constant-velocity extrapolation, and the previous model on identical commands and histories. Weight origins/episodes appropriately, and report contact strata separately; overlapping windows are not independent samples.

Required media: synchronized model-versus-simulator T/pusher overlays under identical commands, action plots, contact annotations when verified, and representative fixed-random, median, high-error, and worst cases. Keep the same development examples across training checkpoints. Do not select only attractive rollouts.

### 5.3. Validate sensitivities, not just predictions

The correction teacher uses derivatives of the endpoint map. Add two different checks:

**Implementation derivative check.** Compare autodiff/JVP results with centered finite differences of the same frozen learned model, including normalization and history shifting. This checks code correctness, not physical accuracy.

**Physical action-response check.** From reproducible simulator branches, compare

\[
D_U\widehat\Phi_B(h,U)\,\delta U
\quad\text{with}\quad
\frac{\Phi_B^{\rm sim}(x,U+\epsilon\delta U)-
\Phi_B^{\rm sim}(x,U-\epsilon\delta U)}{2\epsilon},
\]

where the simulator returns the same observed endpoint-history representation, and `x` is the complete physical branch state consistent with `h`. Compare in consistent coordinates, explicitly handling action normalization and angular increments. Use several perturbation sizes and report response magnitude, alignment, and relative error with a near-zero denominator floor. Report block translation/rotation responses separately: an accurate pusher derivative or the terminal command's identity derivative must not dominate the physical sensitivity score. Also check finite action-response predictions at the actual perturbation/edit scales to be used later.

For source-history changes, perturb executable prefix parameters and compare the resulting composite rollouts; do not interpret an arbitrary perturbation of a history vector as a physically realizable simulator state.

Near contact switches, a classical derivative may be discontinuous or undefined. Diagnose these cases separately using finite-response prediction, one-sided checks, and contact timing; do not demand a stable centered infinitesimal derivative there or discard those cases from all accuracy reporting. A model can be accurate in value while unsuitable for a particular smooth continuation path.

### 5.4. Concrete engineering gate

Implement a versioned readiness configuration and output `world_model_readiness.json` plus a readable report. Separate code correctness, broad predictive accuracy, local predictive accuracy, and sensitivity validity. Index readiness by `(model, observation contract, H, K, B, L_f, perturbation domain)`, with the supported contact cohorts recorded. A B=16 condition failing its 28-command follow-through must not block a B=4 condition that passes its own required horizons, including K+H. Screen and publish all requested horizons, but admit only configurations covered by the matching readiness record.

Suggested initial native-unit targets for the canonical 512-unit arena are below. They are **engineering targets to be fixed in the development protocol**, not established benchmark thresholds or promised achievable results:

| Check | Initial target |
| --- | --- |
| One-step local forecasts | p95 pusher error <=1 px, block error <=1 px, wrapped angle error <=0.5 degrees. |
| Query/correction/full-chunk horizons, through `K+H` | At least 95% of eligible cases satisfy pusher <=2 px, block <=3 px, angle <=2 degrees at the declared endpoint; also report maximum path errors. |
| Additional follow-through, through `K+B+L_f` | At least 95% satisfy pusher <=3 px, block <=5 px, angle <=3 degrees. |
| Difficult contact cohorts | Evaluate the same native caps separately; initially require at least 90% compliance in each sufficiently populated onset/separation/re-contact cohort. Sparse cohorts are `insufficient_evidence`, not a pass. |
| Learned-map autodiff | Pass independently checked finite-difference tests at dtype-appropriate tolerances. |
| Stable-contact physical sensitivity | For non-negligible block responses: median directional cosine >=0.9 and median relative response error <=0.25; at least 90% must also have cosine >=0.75 and relative error <=0.5. Report tails and scale dependence, plus how many near-zero responses were scored separately. |
| Contact-switch finite responses | Meet the corresponding local rollout caps at the declared finite action-edit scales; report failures separately from stable-regime derivatives. |

For a case-level forecast pass, all listed components must meet their caps; do not substitute a single averaged RMS. State the validation sample counts and uncertainty. Compare errors with the perturbation sizes and expected rejoining improvements: a model accurate to several pixels cannot substantiate a one-pixel physical gain.

Preserve the measured accuracy-versus-perturbation curve. Passing only after discarding almost all hard cases is a limited-support result, not a broad readiness claim. Freeze the intended domain before checking the final gate. If practical calibration justifies changing these targets, record the physical rationale, previous results, and new protocol version; never silently relax them to label a model ready.

When a gate fails, diagnose in this order: alignment/replay errors, incompatible sources, representation/hidden-state limitations, insufficient contact coverage, optimization/capacity, and longer-horizon drift. Add measured training data or change the model accordingly, using development data. Keep final tests untouched.

Freeze the chosen checkpoint, normalizer, source manifests, model contract, and readiness record. Subsequent changes create a new model version and invalidate dependent correction banks. A high-quality world model does not itself guarantee that the finite-horizon geometric constraint is solvable.

## 6. Select exactly one policy demonstration

Choose a successful, replay-valid trajectory with approach, contact, visible T motion/rotation, and enough remaining actions for the requested windows. Select it with a documented rule or fixed seed before inspecting downstream method differences. Do not search for the demonstration that maximizes the augmentation advantage.

Save its source ID, hash, valid time range, original actions/observations, replay diagnostics, and why it was eligible. Use all valid windows from this trajectory for the demonstration-only FM policy; many windows still count as one demonstration.

The primary study fixes this trajectory across student seeds. Later robustness across several independently selected one-demo tasks is optional; do not pool their policy supervision and continue calling it a one-demo condition.

Only this trajectory supplies expert prefixes, correction anchors, terminal targets, and appended expert suffixes. A broad dynamics dataset must not supply alternate successful policy continuations, expert queries, or a pretrained all-demo policy initialization. Use ordinary FM from scratch, starting each generated chunk from noise.

## 7. Geometric correction generation after readiness

### 7.1. Freeze a demo-only proposer and immutable queries

Train `pi_base` on the single demonstration, then freeze it. It may also serve as the demonstration-only evaluation baseline if its training recipe matches. At each eligible recorded history `h_t^E`, draw and save a policy chunk and its first K actually issued legal commands `P^pi`.

Use half-open action intervals and define

\[
q=t+K,\qquad P^E=a^E[t:q],\qquad U^E=a^E[q:q+B].
\]

Construct all three quantities using the same frozen model:

\[
\hat h_q=\widehat\Phi_K(h_t^E,P^\pi),\qquad
\hat h^E=\widehat\Phi_K(h_t^E,P^E),\qquad
\hat y^E=\widehat\Phi_B(\hat h^E,U^E).
\]

The model replay makes `(hhatE, UE)` an exact model anchor. Keep recorded histories at q and q+B separately for replay-accuracy checks. Do not replace `yhatE` with the recorded endpoint inside the equality solver.

Eligibility requires measured histories and sufficient recorded continuation through `q+max(H,B+L_f)`; use the largest screened B when constructing a shared horizon-screen bank. Store all candidate IDs and policy noise draws before solving. Record already-adequate cases, unsupported histories, incompatible directions, and failures as outcomes; do not resample until a desired acceptance count appears.

Natural learner prefixes are the primary query source. Structured command perturbations may be used for separately identified development probes or a later query-source ablation; they must not silently replace the stated frozen-policy procedure.

### 7.2. Preserve the prescribed history path and full endpoint

Use

\[
h(s)=\widehat\Phi_K\!\left(h_t^E,(1-s)P^E+sP^\pi\right),
\qquad s\in[0,1].
\]

Here s is an offline continuation parameter, and `U(s)` is the entire B-command candidate correction. At each s, let

\[
A=\partial_h\widehat\Phi_B,\qquad
D=\partial_U\widehat\Phi_B,\qquad
b=A\dot h.
\]

With identity R in fixed normalized action coordinates, integrate

\[
\dot U=-D^\dagger b,\qquad U(0)=U^E,
\]

while monitoring

\[
r_{\rm comp}=b+D\dot U.
\]

Compute `b` by JVPs, holding U fixed when differentiating the source-induced endpoint change. Keep gradients through the source prefix. Use rank-revealing SVD or a verified equivalent, not an explicit inverse of `DD^T`.

For the current 14-coordinate history, D has shape `14 x (2B)`; at B=4 it is `14 x 8`. Full row rank is impossible there and is not the acceptance criterion. What matters is whether `b` lies in the image of D to the declared tolerance. Log rank, retained singular values, conditioning, and absolute/relative compatibility residuals. Increasing B need not guarantee compatibility. A failed lift is not proof that every finite recovery sequence is impossible.

Use adaptive predictor–corrector continuation: advance along s, then refine U at fixed new h(s) to reduce the nonlinear endpoint residual. Preserve the current solver's independently verified numerical tolerances or revalidate any change. Keep numerical endpoint, compatibility, integration, and physical/model error tolerances distinct. Float64 teacher derivatives/linear algebra are appropriate where practical; recompute anchor and query consistently if model precision changes.

Enforce native action bounds and declared action-edit bounds during the solve. Projection/clipping can break endpoint equality, so recheck after any such operation. Damping may stabilize a corrector but does not make an incompatible lift exact. Do not shrink the continuation step merely to hide a nonzero directional residual.

The primary endpoint is the complete terminal history, including recent observations and previous command. Do not quietly switch to block-position-only matching, drop orientation/action slots, or accept a least-squares compromise as exact continuation. A relaxed constraint requires a separate method name and explicit altered claim.

### 7.3. Acceptance and the final label

Keep a correction only when all declared checks pass:

- expert model replays agree with recorded histories within physical reliability caps;
- continuation reaches s=1 and passes the full normalized endpoint/compatibility checks;
- actions, edit bounds, finite values, and representation constraints are valid;
- predicted prefix, correction, and suffix remain within calibrated model support;
- the correction improves predicted rejoining over replaying `U^E` unchanged, with already-adequate cases separately classified;
- the recorded suffix remains valid when rolled from the correction's actual model endpoint.

Make the finite follow-through screen explicit: roll `a^E[q+B:q+B+L_f]` from the correction's actual predicted endpoint using frozen model-based residual, replay-reliability, and support criteria. Also check the complete length-H target through q+H. The diagnostic follow-through and the label suffix `a^E[q+B:q+H]` are different objects: at B=H the label has no suffix, while the L_f diagnostic can still run. Do not append diagnostic commands to the label. Compare model replay with available recorded continuation observations using the corresponding native-unit caps; model-consistent follow-through does not establish physical success.

For this expanded-data experiment, the support index is built from the **dynamics-training pool**, not only the single policy demonstration; calibrate it on held-out dynamics-development data. Call this `dynamics_support` and record that change from the original demonstration-only support condition. A small support distance or low ensemble spread is not a certificate of physical accuracy.

The accepted policy training pair is

\[
\left(\hat h_q, C_q^{\rm corr}\right),\qquad
C_q^{\rm corr}=
\left(U^\dagger, a^E[q+B:q+H]\right),\quad U^\dagger=U(1).
\]

It has exactly H actions; the suffix is empty at B=H. The input is the predicted learner history at q, and its previous-command slot comes from the actual learner prefix.

First run a small teacher pilot across B in `{4,8,12,16}` on shared preselected cases. Select the horizon using development coverage, model validity, and physical usefulness, then freeze it. Do not jointly search many solvers, metrics, and policy architectures before establishing that any useful corrections exist.

### 7.4. Independent physical teacher audit

Audit a preselected sample of accepted and rejected candidates in the actual simulator. Independently reconstruct the same physical pre-prefix state, execute the saved learner prefix, then compare unchanged expert commands, the corrective chunk, and subsequent expert suffix from equivalent branches.

Define the physical expert reference by executing `P^E` followed by `U^E` from that same pre-prefix simulator state. A replay-validated recorded history is an equivalent reference within its measured replay discrepancy. Log separately: actual post-learner-prefix history versus `hhat_q`; actual corrected endpoint versus this physical expert endpoint at q+B; and the numerical model endpoint versus `yhatE`. Physical recovery is not measured against the model's own potentially biased endpoint. These simulator reference histories remain audit-only.

Measure true endpoint-history error, block pose, contact behavior, and suffix usefulness. A model-consistent label can still fail physically. Retain all-attempt coverage and accepted perturbation severity, not just the success fraction of a small easy accepted subset.

Simulator outcomes from this audit do not alter the primary training-label bank. A simulator-filtered bank is an optional additional condition with separate environment-query accounting. Development diagnostics may motivate a new world-model version, but do not retroactively describe the old frozen-model comparison as unchanged.

If B>K, the teacher audit executes all B corrective commands, whereas the student replans after K. Report both behaviors explicitly. Intermediate corrective training windows are a possible later ablation, not an unannounced modification of the initial method.

## 8. FM students and comparisons

The required initial comparison is:

| Condition | Policy supervision |
| --- | --- |
| `fm_single_demo` | Original windows from the one selected trajectory only. |
| `fm_single_demo_unchanged` | The same original windows plus the exact continuation-accepted input histories, labeled with the unchanged expert chunk. |
| `fm_single_demo_continuation` | The same original windows plus accepted continuation labels. |
| `fm_single_demo_direct` | The same original windows plus labels from a direct final-query solve initialized at `U^E`, if a nonempty valid bank is obtained. |

The unchanged-label control uses identical query IDs, label count, original/synthetic mixture, and training budget to the continuation condition. It deliberately does not meet the corrective-improvement criterion; applying that filter to it would destroy the control.

Compare direct solving and continuation under the same final endpoint, bounds, support policy, and model, reporting quality and coverage versus actual computation. For a label-quality comparison independent of coverage, use their pairwise common-success subset and the corresponding unchanged control. Do not intersect every teacher's success set or silently replace failed direct labels with continuation labels.

Use the same FM architecture, observation contract, optimizer recipe, inference budget, and total student updates within each comparison. Train matched students from the same initialization per seed. Record original/synthetic presentations, because matching total updates does not match the number of original-example exposures. A starting synthetic fraction of 0.25 is reasonable; select any change on development data and keep the paired control matched.

One pilot seed is sufficient for pipeline debugging; provide at least three policy-training seeds for the subsequent comparison. Initially reuse one frozen world model, one frozen proposer, and one shared candidate bank. This measures student-training variability conditional on those fixed parents. Train a matched demonstration-only baseline for each student seed; reuse the proposer as that baseline only for its matching training run. Independently refitting proposers/query banks or world models is a separately declared replication axis, not variability measured by the initial student-seed study.

Deployment uses only the ordinary current-history-conditioned FM policy, with chunks initialized from noise and K-step receding-horizon execution. No world model, expert endpoint, reference-phase oracle, online correction solver, or revision cache is supplied to the primary student.

## 9. Evaluate recovery around the demonstrated behavior

The main evaluation is local robustness around the selected trajectory, including contact. Global random-reset Push-T evaluation is optional context and must not replace this experiment.

Implement two complementary modes:

**Matched-history recovery.** Replay a fixed expert prefix, apply a controlled physical/command perturbation, and start every policy from the same resulting measured history and full simulator branch state. All policies then act independently. This isolates recovery from the same deviation.

**Closed-loop disturbed execution.** Start from the demonstrated initial condition with a consistent measured-history bootstrap, let each policy run, and apply a prespecified disturbance schedule. Pre-disturbance states may differ; report this as closed-loop robustness, not a matched-state comparison.

A practical initial intervention is a bounded offset to the pusher target for four consecutive commands, with a development panel of magnitudes `{0,5,10,20,30}` native pixels and several directions. Include pre-contact, sustained-contact, and rotation/re-contact phases where available. These are proposed settings to validate and freeze, not benchmark standards. Log the intended offset, clipped issued commands, actual exposure, phase/time, and RNG seed. Keep command-history semantics consistent: the primary recorded history stores the actual issued command; an unobserved actuator-fault experiment is a different observation contract.

Development and final perturbation realizations must be disjoint. Report generalization to held-out seeds/directions/phases within the selected severity range separately from extrapolation to new magnitudes. Magnitudes with zero disturbance are paired nominal controls. Preserve the original remaining-time budget; do not grant difficult recoveries an unreported extra episode.

Use a fixed native-command evaluation clock, initially `T_eval=300` to match the existing environment timeout. Prefix replay and intervention commands consume this budget. A branch beginning at absolute command index `q_eval` receives at most `T_eval-q_eval` further commands; cloning/restoring it must not reset its clock. Measure time to recovery from the end of the intervention. Demonstration length controls label availability and does not automatically define the evaluation timeout.

Additional object impulses/displacements are useful later but must be physically valid and separately named. Do not create impossible interpenetration states or independently corrupt a history vector and call it a physical perturbation.

### Metrics

- **Recovery/rejoining:** measured return to a predefined neighborhood of a valid demonstrated continuation, including block position, wrapped orientation, pusher position, and recent motion/history. Freeze tolerances and any bounded phase-alignment window before final testing; record time to recovery, dwell/confirmation rule, and failure censoring. Do not count a return to the pre-disturbance past as progress.
- **Eventual task completion:** native Push-T success and final/max coverage after disturbance, with completion time and timeout. Use the actual environment's coverage definition; do not relabel coverage as intersection-over-union.
- **Nominal performance:** unperturbed completion and trajectory behavior, to detect degraded imitation.
- **Teacher/model diagnostics:** acceptance, predicted and actual rejoining error, error versus magnitude/contact regime, and compute.

Choose explicit numerical recovery tolerances and dwell/phase-window values in the committed development configuration, informed by the world-model/native-unit diagnostics; record both fixed-time teacher endpoint error and phase-tolerant student recovery as different metrics. Task completion can occur via a different route, so do not equate it with rejoining.

Report exposed, unexposed, unreplayable, rejected, and timed-out cases separately. An episode that terminates before the scheduled disturbance is not a successful post-disturbance recovery. Plot recovery probability, task success, and recovery time versus magnitude. Show paired case videos and seed-level variation; repeated phases of one demonstration do not support a claim about a population of independent tasks.

## 10. Artifacts, commands, and meaningful verification

Keep artifacts under a new experiment root and save enough provenance to reproduce every stage without retraining unrelated parents.

Required artifacts:

1. Dataset inventory and compatibility report; actual source/family/episode/transition counts; split and conversion manifests.
2. Training configs, local/W&B curves, checkpoints, selected model identity, normalizers, and resume records.
3. Fixed broad/local validation banks, forecast arrays and videos, sensitivity results, and readiness JSON/report.
4. Single-demo manifest, frozen proposer, immutable query bank, correction attempts including failures, and physical teacher audits.
5. Student checkpoints, matched training records, frozen perturbation-test manifest, per-case numerical results, plots/videos, and a concise experiment report.

Write a new implementation note and runbook giving exact commands for: source inventory/download, conversion/replay validation, optional collection, world-model training, resume, prediction/sensitivity evaluation, readiness/freeze, one-demo proposer training, teacher pilot, correction-bank generation, student fitting, physical evaluation, and report-only rendering. Integrate with the existing CLI where practical. The commands in the completed runbook must correspond to implemented commands and be exercised at least on reduced inputs; do not present invented flags as already working.

A world-model-only command must stop after the model report. A correction command must verify the model hash and readiness record. Failed gates should produce a useful non-success status and report rather than silently running the next stage. Explicit diagnostic runs may use an unready model, but must be labeled as such and cannot produce a production bank.

Add or adapt meaningful verification for the concrete risks introduced here:

- source conversion, action scaling, time alignment, true sequence lengths, and final-observation handling;
- cross-source duplicate/family splits and separation of dynamics versus single-demo policy loaders;
- frozen checkpoint reuse without accidental model refitting or policy-weight transfer;
- valid history shifts and indexing through `K+B`, `K+H`, and suffix follow-through;
- learned-map derivative checks and a known compatible/incompatible linear endpoint example;
- numerical endpoint/compatibility checks after action-bound handling;
- deterministic replay/branch equivalence and paired policy interventions;
- checkpoint resume, cache invalidation when data/model/protocol changes, and report-only recomputation.

Run short CPU/GPU smoke workflows appropriate to the available host, then verify representative plots/videos. Do not run a large Cartesian product simply to demonstrate that orchestration exists. Keep `smoke`, `world_model_development`, and `full_experiment` budgets distinct. A tiny successful smoke run is evidence of implementation functionality only.

## 11. Handoff and decision after the first milestone

The first substantial report should answer:

1. How many compatible unique dynamics episodes and source families are available, and what additional data were excluded or collected?
2. How accurate is the model on new recorded and perturbed rollouts, especially block rotation and contact transitions?
3. Are its local action responses reliable enough for derivative-based correction over the declared horizon/domain?
4. Which model and checkpoint were selected, under which frozen criteria, and does the readiness gate pass?
5. If not, is the main limitation data compatibility/coverage, observation sufficiency, training, or contact-sensitive derivatives?

If the model passes, run the small teacher pilot next. If it does not, deliver a working reproducible training/evaluation pipeline and a ranked, concrete next experiment. Do not describe a numerical solver failure as world-model failure, or a high-quality model as proof that corrections or the distilled policy will succeed.

The later report must separately establish model accuracy, teacher numerical feasibility, teacher physical usefulness, and student recovery/task completion. No result or improvement is assumed in advance.

## 12. Sources and implementation references

Primary sources checked on 10 December 2026. Re-resolve/pin revisions during implementation and record actual downloaded contents. Published dataset counts describe the cited release or paper; the new data manifest is authoritative for the experiment.

- **[R1] Existing repository model documentation and reported results:** <https://github.com/Ricvalp/rechunk/blob/79565e2852c0bfab615890e3d54e93c6da4dc669/docs/WORLD_MODELS.md> and <https://github.com/Ricvalp/rechunk/blob/79565e2852c0bfab615890e3d54e93c6da4dc669/WORLD_MODEL_AND_LABEL_REPORT.md>.
- **[R2] Existing canonical environment/data configuration:** <https://github.com/Ricvalp/rechunk/blob/79565e2852c0bfab615890e3d54e93c6da4dc669/configs/data/pusht.yaml>. Existing geometric defaults: <https://github.com/Ricvalp/rechunk/blob/79565e2852c0bfab615890e3d54e93c6da4dc669/configs/geometric/defaults.yaml>.
- **[S1] Original Diffusion Policy repository and data:** <https://github.com/real-stanford/diffusion_policy>; <https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip>. The repository includes `demo_pusht.py` for compatible human data collection.
- **[S2] LeRobot Push-T dataset card and metadata:** <https://huggingface.co/datasets/lerobot/pusht>.
- **[S3] DINO-WM paper, Appendix A.1/A.4:** <https://arxiv.org/html/2411.04983v2>.
- **[S4] DINO-WM official repository/data release:** <https://github.com/gaoyuezhou/dino_wm>; <https://huggingface.co/datasets/gaoyuezhou/dino_wm>; Push-T archive: <https://huggingface.co/datasets/gaoyuezhou/dino_wm/blob/main/datasets/pusht_noise.zip>.
- **[S5] DINO-WM loader/environment:** <https://github.com/gaoyuezhou/dino_wm/blob/main/datasets/pusht_dset.py>; <https://github.com/gaoyuezhou/dino_wm/blob/main/env/pusht/pusht_env.py>.
- **[S6] GPC paper, Appendix A:** <https://arxiv.org/pdf/2502.00622v4>.
- **[S7] GPC official repository and world-model dataset:** <https://github.com/han20192019/gpc_code>; <https://huggingface.co/datasets/han2019/gpc_pushT_data/tree/main/world_model_data>.

