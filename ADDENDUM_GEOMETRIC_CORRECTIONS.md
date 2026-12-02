# Codex addendum: geometric corrective-target augmentation

**Repository:** https://github.com/Ricvalp/rechunk  
**Audited base:** `48215330cdbc68464cfaa6c7c7ced384f4d7e24b` on `master`  
**Specification date:** 2026-12-01  
**Deliverable:** working, tested implementations of the pendulum-recovery and Push-T experiments, including deterministic continuation and a joint geodesic teacher, followed by verified commands for the user to run the full experiments.

## Reading guide

This is a self-contained implementation brief. The ready-to-paste launcher is in Section 0. Read the mathematics and experiment protocols before changing the pipeline.

- [0. Assignment and completion standard](#0-assignment-authority-and-completion-standard)
- [1. Repository audit](#1-repository-audit-decision-and-implementation-priorities)
- [2. Geometric teachers](#2-geometric-corrective-target-generation)
- [3. Pendulum and Push-T experiments](#3-experiment-specification-pendulum-recovery-and-push-t)
- [4. CCIL-style comparison](#4-ccil-style-block-disturbedaction-baseline)
- [5. Repository refactoring](#5-repository-refactoring-and-shared-experiment-infrastructure)
- [6. Defaults, matched comparisons and scope](#6-operational-defaults-matched-comparisons-and-bounded-scope)
- [7. Validation](#7-validation-and-implementation-completion-criteria)
- [8. Plots, videos and reports](#8-required-plots-videos-and-reports)
- [9. Commands and runbook](#9-required-command-interface-and-runbook)
- [10. Implementation order](#10-required-implementation-order-and-final-evidence)
- [11. Codex handoff](#11-codex-handoff-requirements)
- [12. Sources](#12-sources-and-provenance-for-implementation)

## 0. Assignment, authority, and completion standard

Implement this addendum in the existing repository. The audit found substantial reusable infrastructure, so a new repository is unnecessary. The existing two-dimensional action assumptions, revision-specific orchestration, and old corrective objective need substantial changes. The user explicitly authorizes breaking changes and refactoring; backward compatibility is not a goal.

This addendum replaces the earlier research scope and incompatible defaults in `PROMPT.md` and `PROMPT_RECHUNK.md`: the main question is now **offline corrective-data augmentation for ordinary generative action-chunk policies**. The principal comparison is between target-generation methods. Revision policies are a possible consumer of the same data, not a required dependency of this experiment. Existing code, documentation, and old results are useful evidence, not proof that the new method is implemented.

Read the current repository instructions and compare the checkout with the audited base. Preserve useful changes made since that base. Preserve original datasets and existing result artifacts, but revise internal APIs, obsolete tests, configs, package structure, and documentation as needed. Do not retain contradictory legacy assertions such as `B <= K` or a mandatory reviser merely to keep old tests green.

### Ready-to-paste launcher prompt

> Read ADDENDUM_GEOMETRIC_CORRECTIONS.md completely and inspect the repository before implementing. Treat its mathematical definitions, data restrictions, experiment protocols, and acceptance criteria as the task specification. Implement both experiments and both geometric teachers end to end. Prioritize mathematical correctness, experimental validity, reproducibility, and usable visualizations over speed or token economy. Substantial refactoring and breaking changes are authorized. Work autonomously through implementation, meaningful tests, short end-to-end validations, and visual inspection; resolve routine implementation choices yourself. Use parallel review where it helps, then independently check the integrated result. Do not stop at scaffolding, a plan, or an untested happy path. Continue until the completion criteria are met, or document a concrete unresolved blocker and the work completed around it. Run the required tests and reduced validation workflows, but leave the full pilot/paper training runs for me. Finish with exact copy-paste experiment commands, tested resume and report-only commands, and links to the smoke plots/videos you inspected. Report failures and negative results faithfully.

### What must exist when Codex finishes

1. A dimension-aware task/data/model/policy interface supporting scalar pendulum torque and two-dimensional Push-T commands.
2. A frozen demonstration-only proposer and immutable candidate bank independent of revision.
3. A differentiable endpoint-map adapter and interchangeable teacher backends: unchanged labels, one-shot sensitivity, direct final-query root solving, adaptive homotopy continuation, and actual joint geodesic optimization. Retain the old cost optimizer as a separately named historical comparison when useful.
4. Both paper experiments, with oracle/structured/neural world-model conditions for the pendulum and the existing state-model Push-T setup.
5. Ordinary FM and diffusion students that can consume any accepted augmentation dataset; augmentation must not change the policy family.
6. Learned-model acceptance, all-attempt accounting, physical teacher audits, matched-history recovery tests, and closed-loop policy evaluations.
7. Local numerical records, static publication plots, synchronized videos, and a portable HTML gallery, all reproducible from saved artifacts.
8. Meaningful automated tests and exercised small end-to-end workflows for both tasks.
9. `IMPLEMENTATION_GEOMETRIC_CORRECTIONS.md` with changed components and validation evidence; `RUN_EXPERIMENTS.md` with the exact implemented commands; a record of unresolved scientific or runtime limitations.

A working implementation may produce low coverage or no policy improvement. Those are valid findings. Inaccurate indexing, silent loss-family changes, unreported relaxed constraints, fabricated results, or missing implementations are not valid substitutes for completion.

### Research questions and limits of the claim

- Can a demonstrated B-action sequence be transported to a policy-induced starting history while preserving its terminal history under the chosen model?
- Does continuation improve feasibility, label quality, or computational behavior over a **direct solve initialized at the same demonstrated sequence**, using the same endpoint, bounds and support restrictions, with coverage and quality compared against measured computation?
- Does training on these labels improve ordinary FM/DM performance beyond unchanged-label or more-data controls?
- Does optimizing the entire feasible deformation with the geodesic teacher improve on the prescribed source path?
- Which failures arise from finite-horizon feasibility, contact changes, model error, derivative error, or student learning?

The continuation vector field is a weighted local minimum-norm rule; it does not globally minimize the final edit or physical effort. The geodesic objective measures deformation of candidate history/action pairs, not physical kinetic energy. Both are offline teachers. Deployment uses the usual current-history-conditioned FM or diffusion policy, with no expert endpoint, world model, or corrective solver.

The generated endpoint is a **model prediction**. Exact numerical preservation of that prediction does not certify physical recovery. The expert controller for the pendulum is used only to collect the original demonstrations. Simulator execution after that is for declared development/evaluation diagnostics, never extra learned-model training data or an undisclosed corrective-label oracle.

## 1. Repository audit: decision and implementation priorities

Reuse the repository. The following findings were verified in source at the audited commit:

- `StateMLP` uses smooth SiLU layers and an angle-rotation update; its tensor rollout is a suitable starting point for the differentiable teacher.
- `forecast` uses `torch.no_grad()` and converts to NumPy. It is an evaluation wrapper, not the endpoint function for derivatives.
- Histories, policies, and several data/evaluation paths assume action dimension two. Pendulum requires a real scalar-action refactor.
- Production proposal/label generation requires method `R`. The new primary bank must come from an ordinary frozen FM or DP baseline.
- Existing method-string checks would misclassify a naïvely added `DP+C` as flow matching. Separate family from augmentation.
- Existing teacher anchors target recorded terminal histories. The new construction needs a model-replayed demonstrated start and endpoint.
- Several old interfaces enforce `B <= K`. The method permits `1 <= B <= H`; when B exceeds K, students replan before completing the teacher chunk.
- Push-T L=2 histories have fourteen encoded coordinates, whereas B=4 provides eight action variables. Even after accounting for the two orientation redundancies, full-history compatibility is not automatic.
- The repo's `single_route` and `two_routes` tasks are inertial navigation. The paper's torque-limited inverted pendulum is a new task.
- Push-T replay verification, fixed original-data lineage, EMA/resume, synthetic-mixture accounting, and media/report utilities are valuable.
- Some reporting code contains literal results from old experiments. New reports must be computed from new records.

This is a source audit, not a claim that the existing repository's full test suite or published numerical reports were reproduced here. A separate inexpensive pendulum oracle calculation checked the mathematical protocol; its expected values appear below. Codex must validate the implementation it produces.

## 2. Geometric corrective-target generation

Implement the methods below as interchangeable offline target generators. Their common input is a frozen differentiable world model, a recorded source window, a frozen policy-generated action chunk, and one shared set of admissibility and acceptance rules. Their output is a corrective action sequence or an explicit failure record. The ordinary FM/DM student receives only its usual history at deployment. A revision student may additionally receive the retained part of the same sampled chunk; this buffer is not required by the target generator.

### 2.1. Common labeling problem and coordinate contract

Use the following notation consistently in code documentation and saved metadata:

- `H`: policy chunk length; `K`: executed prefix length; `B`: corrective sequence length; `L_f`: recorded follow-through length.
- `h_t^E`: a valid recorded initial history, with all observation and previous-command slots measured.
- `P^E = a^E[t:t+K]`: recorded prefix; `P^pi`: the actually applied, legally bounded first K actions of a frozen policy chunk; `q=t+K`.
- `U^E = a^E[q:q+B]`: demonstrated corrective-length sequence.
- `Phi_j(h,U)`: j-step deterministic world-model history rollout. In mathematical descriptions this is the paper's `widehat Phi_j`.

Construct the reference and query using exactly the same model:

\[
\hat h^E=\widehat\Phi_K(h_t^E,P^E),\qquad
\hat y^E=\widehat\Phi_B(\hat h^E,U^E),\qquad
\hat h_q=\widehat\Phi_K(h_t^E,P^\pi).
\]

The pair `(hhatE, UE)` is feasible by construction for the **model-predicted** endpoint. The recorded histories at q and q+B are separate references used to assess model replay accuracy. Store both predicted and recorded versions. Never substitute the recorded terminal history inside a corrector that claims to preserve `yhatE`.

The constraint set is

\[
\mathcal M_{\hat y^E}
=\{(h,U)\in\mathcal A:\widehat\Phi_B(h,U)=\hat y^E\}.
\]

The query specifies the subset with `h=h_query`. A solver searches for an action sequence on that subset. Admissibility includes the task's action bounds, any declared action-deviation limits, the chosen history representation, and model-support restrictions. Failure of a numerical search does not prove that the subset is empty.

Operate in fixed training-normalized history and action coordinates. Set `R=I` and `Q=I` in those coordinates initially; retain configurable SPD metrics for numerical verification and declared ablations. Document the feature ordering and normalization, including angle features. Decode actions for native-unit constraints and execution. If solver variables are native actions, transform R and the Jacobians consistently rather than mixing native increments with a normalized-coordinate identity metric. Generalize the existing two-action assumptions for the scalar pendulum.

Keep `1<=B<=H`. Remove the old teacher's restriction `B<=K`. At B=H the appended expert suffix is empty. At B>K, the teacher's B-action rejoining result and the student's receding-horizon performance are distinct measurements because the policy replans after K actions.

### 2.2. Differentiable endpoint and source-path primitives

Provide a pure torch endpoint function with explicit history/action inputs, dtype, device, and horizon. Reuse `Predictor.advance` and `models.dynamics.rollout` where appropriate. **Do not use `forecast` inside any derivative calculation:** it enters `no_grad` and converts to NumPy. Keep frozen weights in evaluation mode with parameter gradients disabled, while preserving gradients with respect to the input history and action sequence. Test both properties independently.

Prefer float64 for teacher derivatives and linear algebra where supported. If model weights are cast, recompute the reference and query with that same numerical model. Record precision and set tolerances consistent with it; do not compare a float32 anchor against a different float64 rollout and interpret the discrepancy as transport error.

Define the source homotopy by interpolating prefix actions:

\[
P(s)=P^E+s(P^\pi-P^E),\qquad
h(s)=\widehat\Phi_K(h_t^E,P(s)),\qquad s\in[0,1].
\]

Every source history comes from a rollout. Do not independently interpolate its observation and previous-command slots. Obtain `h_dot(s)` by a JVP through this prefix rollout. At `(h(s),U(s))`, let

\[
A=\partial_h\widehat\Phi_B,\qquad
D=\partial_U\widehat\Phi_B,\qquad v=A\dot h.
\]

Compute v by another JVP without materializing A. Materializing D is acceptable for the small action chunks in these experiments. Add independently checked finite-difference tests for source and endpoint derivatives, including normalization and the terminal previous-command slots.

Use the deterministic state MLP as the primary learned teacher. Its current SiLU transition and orientation rotation are useful foundations. The existing visual models carry a separate recurrent latent `Context.z`; their future is not determined by h alone. An h-only geometric solver must not reinitialize or discard that latent state. A visual extension requires a separately specified complete state, source deformation, and terminal/splice constraint and is outside the initial primary implementation.

Smoothness enables differentiation; it does not ensure accurate off-demonstration derivatives or reversible endpoint effects. A generic next-observation predictor need not preserve all physical relations among observation and command histories. Prefix-generated histories are model-consistent, but their endpoint variations still need not be cancellable by B corrective actions. Preserve known representation constraints, measure compatibility, and keep model predictions distinct from physical recovery in the evaluation.

### 2.3. Weighted minimum-norm lift and compatibility

An endpoint-preserving tangent must satisfy

\[
D\dot U=-v.
\]

Choose the solution minimizing `0.5 * U_dot.T @ R @ U_dot`. Implement a rank-revealing weighted pseudoinverse using SVD or an equivalent stable factorization. Do not form an explicit inverse of `D R^{-1} D^T` or rely on normal equations. For example, with lower Cholesky `R=L L^T`, whiten with `M=D L^{-T}`, solve `w=-M^dagger v`, and return `U_dot=L^{-T}w`. The Cholesky transpose matters.

After the solve, explicitly calculate

\[
r_{\rm comp}=v+D\dot U.
\]

Exact transport requires this residual to vanish mathematically. Numerically use the declared combined absolute/relative condition `norm(r_comp) <= atol + rtol*norm(v)` and report both residual scales. Reducing the continuation step cannot be used to hide a nonzero directional incompatibility. If v is negligible, handle the absolute-tolerance case explicitly.

Record the output dimension, action dimension, numerical rank, retained singular values, rank threshold, and compatibility residual. Structural zero singular values are expected with redundant endpoint coordinates. Do not reject every rank-deficient matrix automatically, and do not infer compatibility merely from a well-conditioned thin SVD: a tall full-column-rank D can still fail to span the required v. Monitor rank and conditioning along the accepted path. Numerical checks provide evidence consistent with the smooth constant-rank assumptions, not a proof over all intermediate real values of s.

Preserve the complete terminal-history task. A pseudoinverse yielding a least-squares tangent is not an endpoint-preserving lift when `r_comp` is materially nonzero. Any relaxed-endpoint experiment must have a different method identifier and a declared changed objective.

### 2.4. Adaptive predictor–corrector continuation

Start at `s=0`, `U=UE`, and first verify the model-anchor residual. Implement an adaptive predictor–corrector procedure with bounded work:

1. Evaluate h(s), its derivative, the endpoint derivative, and compatibility.
2. Predict the actions at a trial `s+delta_s` by integrating the lift equation. A standard ODE method is acceptable; justify its error estimate and adaptive rule in implementation notes.
3. At the new fixed source history, evaluate `e=Phi_B(h,U)-yhatE`.
4. If needed, refine U by damped/trust-region weighted minimum-norm Newton or Gauss–Newton steps, recomputing the endpoint derivative. Keep h fixed during this refinement.
5. Accept the continuation step only after endpoint, compatibility, finite-value, bound, and declared path-admissibility checks pass. Otherwise reduce the step or terminate with a recorded reason.

A corrector may use a least-squares linearized residual step while it is off the nonlinear constraint surface. That is a numerical device; it does not authorize accepting a nonzero final endpoint residual as an exact solution. Keep solver endpoint tolerance much tighter than model-to-recording tolerances. The old teacher's approximate terminal RMS threshold is not a suitable numerical definition of endpoint preservation.

Do not silently clip a predicted or corrected U back into the action box/edit region: this changes the tangent rule and can destroy endpoint preservation. Use step rejection/backtracking or a separately documented constrained tangent method. Check native command limits and declared per-command deviation bounds consistently. If a valid continuation reaches a boundary and cannot proceed, preserve that failure instead of silently switching teachers.

Specify maximum steps, minimum/maximum step size, maximum correction iterations, maximum retries, and model-work limits. Handle NaN/Inf values, SVD failures, singularity approaches, lost compatibility, failed refinement, and exhausted budgets as explicit outcomes. Record the last valid point and never manufacture a target from the final unverified iterate.

Save enough trace to reconstruct the computation: accepted and rejected s steps, h and U, endpoint residuals, compatibility residuals, singular values/rank, bound margins, support distances, correction work, and selected physical-time model rollouts. At s=1, independently recompute the endpoint and all final acceptance checks. Define the accepted block as `U_corr`; use that name rather than overloading the pseudoinverse dagger.

### 2.5. Direct and one-shot controls

Implement distinct controls against the same immutable query bank, endpoint, model, metrics, and admissibility rules.

**Direct final-query root solve.** Start at UE with h fixed at `h_query`. Iterate the same weighted Newton/Gauss–Newton correction machinery to solve `Phi_B(h_query,U)=yhatE`, without traversing source histories. Use the same endpoint tolerance and the declared bounded-work settings. Compare coverage against measured computation; the iteration caps alone do not match compute. A transient Newton residual need not lie exactly in the current derivative range; permit local residual reduction, but require full final feasibility for acceptance. This is the primary comparison isolating the value of continuation.

**One-shot sensitivity.** Define this explicitly as one unit Euler prediction of the continuation equation at s=0:

\[
U_{\rm one}=U^E-D_{R,0}^{\#}A_0\dot h(0).
\]

The source derivative is taken through the same prefix-action homotopy. This makes the baseline a first-order response to the whole prefix deformation and avoids treating a finite chord between angle embeddings as an exact tangent. Evaluate the result at the actual final query and apply all shared acceptance rules. There is no relinearization, corrector, clipping shortcut, or fallback. A one-step Newton update evaluated at the final query would be a different control and must be named separately if added.

**Legacy J(U).** Preserve the existing projected-Adam/CEM teacher as a separately identified historical comparator. Its recorded-endpoint/follow-through/edit objective is not equivalent to the model-endpoint equation above. If an additional J(U) baseline uses the new predicted endpoint for a matched comparison, record that change explicitly. Never present the legacy solver as the direct endpoint-root control.

### 2.6. Genuine joint geodesic solver

Implement the paper's joint path selection, not another name for fixed-source continuation. Let `z_i=(h_i,U_i)` be mesh nodes at `s_i`, with positive spacings `delta_i=s_{i+1}-s_i`. Minimize the discrete deformation energy

\[
E_N=\frac12\sum_{i=0}^{N-1}
\frac{(h_{i+1}-h_i)^\top Q(h_{i+1}-h_i)
 +(U_{i+1}-U_i)^\top R(U_{i+1}-U_i)}{\delta_i},
\]

subject to

\[
\widehat\Phi_B(h_i,U_i)=\hat y^E,\quad
(h_0,U_0)=(\hat h^E,U^E),\quad h_N=\hat h_q,
\quad(h_i,U_i)\in\mathcal A.
\]

**The final action sequence U_N is free.** Do not fix it to continuation's output or to a previously optimized target. Intermediate histories are optimization variables. The parameter s describes deformation across candidate solutions, not elapsed robot time; every U_i still contains B actions.

Use a suitable constrained optimizer, augmented-Lagrangian method with feasibility restoration, or manifold method. Let implementation evidence determine the low-level choice. Record feasibility, stationarity/convergence diagnostics, iterations, timing, and termination status. A low penalized objective with a material endpoint residual is not a successful geodesic solve. Claim a numerical local solution, not a globally shortest path.

Use valid history coordinates. For Push-T, optimize angle coordinates in consistent local/unwrapped charts and map them to unit sine/cosine features. Do not let the optimizer exploit off-circle observations. Remove only genuinely redundant constraint coordinates or use rank-aware constraint handling; never drop meaningful history components merely to obtain a square system. The chosen history admissibility checks and model-support domain must be explicit. Membership near demonstrations is a practical support criterion, not proof that every intermediate history occurs in the real environment.

Evaluate the stated energy on decoded normalized features, or transform the metric consistently into the chosen chart. Replacing the metric with an identity in raw angle coordinates silently changes the geometric objective. Enforce any additional history consistency conditions declared in the admissible set, beyond unit-circle constraints.

If histories are instead parameterized through variable prefixes, `h_i=Phi_K(h_t^E,P_i)`, this restricts the optimization to the prefix-reachable set. Such a variant may be useful but must be labeled as restricted; it is not automatically equivalent to the full joint-history problem. Its deformation metric must still be evaluated on h and U unless a different objective is explicitly declared.

A successful continuation can initialize the node path. Include its cost in geodesic end-to-end resource accounting and report the resulting refinement comparison on the common-success subset. Independently initialized geodesic attempts are a separate cohort; do not make geodesic coverage conditional on continuation success without saying so.

Refine the mesh and densely check the reconstructed path between nodes. Interpolate angle charts appropriately. Verify endpoint residuals, action/admissibility margins, and energy stability under refinement; node feasibility alone is insufficient. A chord between feasible nodes generally leaves the nonlinear manifold. Use a projected reconstruction or a separately measured interpolation defect that decreases under refinement, as specified in the operational defaults; do not confuse this discretization defect with the tight final-target equality tolerance. Support uses a non-differentiable nearest-neighbor index in the current repo. Treat it as a trust-domain/acceptance check or document a smooth optimization surrogate followed by the exact check. Do not assume NumPy/cKDTree operations support autograd.

### 2.7. Push-T feasibility gate and horizon selection

For the current L=2 Push-T encoding, the terminal history has 14 continuous coordinates (history-validity masks are fixed bookkeeping, not endpoint coordinates): two six-dimensional poses and one two-dimensional previous command. At B=4, D is 14 by 8. Two unit-circle redundancies reduce the intrinsic history dimension to 12, still exceeding the action dimension. Full row rank is therefore unavailable; compatibility must be established for the actual source directions.

Before training augmented students, run a fixed validation-bank teacher diagnostic at the predeclared `B in {4,8,12,16}`, with H=16 and K=4. Keep B=4 as the paper-prescribed first condition. Fit/calibrate the necessary model forecast checks for each horizon and use a declared validation rule to choose the smallest B with adequate feasible-label coverage and model replay reliability. Freeze that choice before final evaluation. Publish the entire coverage/rejection panel, including B=4 failures. Do not tune the choice using held-out policy success or silently reduce the terminal target dimension.

Use the same selected B across the primary matched teacher comparisons. Changing B changes the endpoint time and expert block, so comparisons across horizons must retain that distinction. If no horizon meets the declared gate, report the limitation and retain the evidence; do not fabricate augmentation targets. Longer B also increases model extrapolation and delays completion beyond the student's execution interval, which must be exposed by physical teacher and closed-loop student evaluation.

### 2.8. Shared acceptance and artifact records

Apply shared final checks to every **corrective** target generator (the paired unchanged-label control is deliberately exempt from endpoint/improvement gates): finite values; legal native actions and edit bounds; complete target shape; model-expert replay discrepancies at q and q+B; numerical endpoint accuracy; calibrated joint history–action support; recorded-suffix follow-through from the candidate's actual model endpoint; and predicted improvement over replaying UE unchanged from the query. Record each failure independently as well as a fixed-order funnel.

Separate `already_adequate` queries from numerical failure and useful corrections. Do not inflate correction coverage using zero-change cases. Preserve every proposed query and every unsuccessful attempt. Teacher-specific internal-path checks are additionally required for continuation/geodesics and should be reported as such, rather than pretending a direct solver has a source-deformation path.

Use original training transitions to build the support index and original validation episodes to set calibration thresholds. Do not loosen a threshold after examining final test outcomes. Learned-model production labeling may not use simulator errors, oracle gradients, or expert recovery actions to accept examples. Simulator execution evaluates frozen targets separately. The pendulum oracle condition is explicitly separate, with its own model-source provenance; it must never be serialized as learned-only data.

For accepted corrections, construct the H-action target

\[
C_q^{\rm corr}=(U_{\rm corr},a^E_{q+B:q+H}).
\]

Store the original source episode/anchor, policy checkpoint and sampling seed, full proposed chunk, both prefixes, model/normalizer/code/config hashes, predicted and recorded references, solver and calibration settings, target, acceptance diagnostics, numerical precision, and resource counts. Store model forwards, derivative calls, and wall time separately; batching/JVP/VJP costs must not be hidden behind a misleading common iteration count.

### 2.9. Required independent solver verification

Run the following before the full experiments. Tests must verify mathematical behavior, not merely reproduce implementation formulas:

1. **Affine endpoint:** compare continuation and direct solve against an independently derived constrained weighted projection, including nonidentity/off-diagonal R. Test the affine geodesic's straight path, minimum energy, and final free-action solution.
2. **Rank and compatibility:** include a compatible rank-deficient system, an incompatible direction, and a tall full-column-rank D with healthy nonzero singular values but nonzero compatibility residual.
3. **Coordinate changes:** rescale action/history coordinates with corresponding metric changes and verify equivalent native actions and objective values. Check Cholesky transpose conventions.
4. **Model anchor:** deliberately introduce model replay error. Confirm zero initial residual to yhatE, nonzero error to recorded endpoints, separate acceptance gates, and no mixing of the two targets.
5. **Independent derivatives:** finite-difference source JVPs and endpoint Jacobians; verify all relevant actions/history slots influence the graph and frozen parameters remain unchanged.
6. **Nonlinear pendulum oracle:** verify full-history endpoint recovery, terminal velocity and last torque, action limits, and convergence with tighter solver tolerances. In the proposed three-coordinate history, verify generic endpoint rank three for B>=3 at appropriate nonsingular states. Confirm one-shot and continuation are not silently the same algorithm.
7. **Geodesic boundary:** verify that U_N can move. In an interior solution, the terminal action tangent must be R-orthogonal to the endpoint fiber directions `ker D_N`; do not impose horizontality on every interior node as a substitute for geodesic optimization.
8. **Geodesic discretization:** check mesh refinement, dense between-node feasibility, valid angle charts, and energy comparison against its feasible initialization on common successful cases.
9. **Failures and bounds:** nonfinite outputs/derivatives, singularity approaches, budget exhaustion, and boundary encounters must preserve rejected records and never emit an unverified target.
10. **Data and timing:** test scalar action dimensions, B>K and B=H splices, causal histories, zero perturbations, train-only support/model fitting, explicitly separated oracle mode, and absence of simulator calls during learned-only labeling.

These gates establish implementation correctness within the tested regimes. Improved recovery, sample efficiency, and superiority over direct optimization remain empirical outcomes to measure honestly.

## 3. Experiment specification: pendulum recovery and Push-T

Implement both experiments below. They test the same offline corrective-target mechanism at different levels of difficulty: an exactly specified smooth pendulum diagnostic, then contact-rich Push-T with learned dynamics. The existing `single_route` and `two_routes` navigation environments are not the paper's pendulum. Add a separate `pendulum_recovery` task; retain the navigation tasks only if useful for legacy tests. Neither experiment requires a revision policy. Ordinary FM is the primary student, with a matched diffusion-policy replication. Keep the teacher interface compatible with a later revision-policy experiment.

### 3.1. Shared protocol and scientific question

First train a demonstration-only proposer and freeze it. Sample its action chunks at recorded **training** histories, save their random draws, and execute their first K commands in the selected world model. These model-predicted histories are the primary augmentation queries. The prescribed-query teachers—one-shot sensitivity, direct root, continuation and geodesic refinement—receive the same prefix, demonstrated B-action seed, fixed model-predicted expert endpoint, action restrictions, and acceptance settings for that model/proposer seed. The CCIL-style generator has its own expert-centered history-generation bank, specified in Section 4. The correction is followed by the recorded expert suffix to form an H-action target.

Use the frozen FM proposer for the primary comparison. A DP replication uses a frozen demonstration-only DP proposer and a separately identified candidate bank; teachers within that family still receive identical prefixes. Do not mix the effect of changing the proposer with the effect of changing the teacher. Persist all attempted candidates, including model-invalid prefixes, empty/failed lifts, and rejected labels. Record both intended and actually issued/projected commands.

Separate the following claims: the teacher can solve its model endpoint equation; its corrections improve actual physical rejoining; and students trained on those corrections recover better. Evaluate them in that order. True simulator states, derivatives, and rewards may be measured in evaluation, but may not silently supply labels or acceptance decisions in a learned-model-only augmentation condition.

### 3.2. Exact torque-limited inverted pendulum

#### Plant, observations, and action clocks

Implement this discrete plant, with theta=0 the unstable upright position:

```text
omega[k+1] = omega[k] + dt * (g0*sin(theta[k]) - gamma*omega[k] + u[k])
theta[k+1] = theta[k] + dt * omega[k+1]
dt = 0.1 seconds; g0 = 9.81; gamma = 0.15; unit rotational inertia
-8 <= u[k] <= 8
```

These semi-implicit Euler equations define the experiment. Do not substitute Gymnasium Pendulum, RK4, explicit Euler, a downward equilibrium, or a different actuator limit. A small NumPy simulator is sufficient; implement the differentiable oracle independently enough that parity tests can expose implementation errors. Keep theta unwrapped in the upright operating region.

The student observes only theta. Its history is `h[k]=(theta[k-1],theta[k],u[k-1])`. Under this plant, the **current** velocity is exactly `(theta[k]-theta[k-1])/dt`; therefore the diagnostic tests missing corrective supervision without requiring hidden velocity as a policy input. Set H=16, K=4, B=4, observation-history length L=2, and follow-through length L_f=8. All teacher and policy coordinates use the same frozen training-derived normalizers; physical metrics retain radians, radians/second, and native torque units.

A command u[k] causes observation theta[k+1]. The preceding action in h[k] is u[k-1], while the target action chunk begins at k. Collect 80 transitions per episode and retain the terminal observation explicitly. The new data adapter must distinguish N actions/N+1 observations from the original Push-T archive's pre-command rows, whose final action lacks a recorded successor. Never invent that missing Push-T successor.

Use fully observed histories for augmentation. Start each closed-loop policy from the first recorded history h[1], after the episode's recorded first command. Restore that physical state and execute three startup commands before switching to regular K=4 execution at physical times 4,8,12,... . Count the shared bootstrap in the original 80-step clock and apply this convention to every method. This uses a recorded initial condition, not an online expert correction. Do not duplicate theta[0] and mark it as a measured previous observation. A separate cold-start/masked-history condition is permissible only if its training and evaluation semantics are implemented and reported consistently.

#### Original demonstrations and splits

Use the expert only to collect the original episodes:

```text
u_E = clip(-g0*sin(theta) + gamma*omega - kp*theta - kd*omega, -8, 8)
(kp,kd) in {(4,4),(6,5)}
theta_initial ~ Uniform(0.35,0.45); omega_initial = 0
```

Generate both controller trajectories for each initial-angle draw. Split by that initial-angle **group**, before extracting windows: 20 training groups, 5 validation groups, and 20 test groups, giving 40/10/40 episodes. Both trajectories from one initial angle must remain in the same split. Save seeds, group IDs, gains used for collection, and native trajectories; gains are collection metadata and are never policy or world-model inputs. Do not call either expert to label a queried off-policy history.

The paired controllers provide different valid action examples near shared states and help identify action effects. Measure this excitation rather than assuming it. Avoid inadvertently changing the demonstration budget with the old generic 90/5/5 splitter. Use the same distribution of training-window phases and the same original/synthetic mixture for all student conditions; near-equilibrium windows must not dominate one method disproportionately. K-aligned anchors t=4,8,...,60 are valid for the stated 80-transition/H16/K4/B4/L_f8 setup when all required successors are present.

#### Endpoint, oracle model, and numerical checks

Match the complete terminal history `(theta[B-1],theta[B],u[B-1])`, not angle alone. In this oracle plant it matches terminal angle, terminal velocity, and final issued torque, giving the recorded continuation a consistent starting condition.

With `a=1-dt*gamma`, the exact one-step history map is

```text
Phi_1([theta_prev,theta,u_prev],u)
  = [theta,
     theta + a*(theta-theta_prev) + dt**2*(g0*sin(theta)+u),
     u]
```

Its history Jacobian has rows `[0,1,0]`, `[-a,1+a+dt**2*g0*cos(theta),0]`, and `[0,0,0]`; its action Jacobian is `[0,dt**2,1]^T`. For B>=3, the terminal-history minor for the last three controls has determinant `dt**4*(1-dt*gamma)`. This establishes row rank three for the unconstrained oracle; torque bounds can still prevent a feasible correction. Test the determinant in identity/native coordinates, since normalization rescales it.

Use the paper's prefix-action homotopy: `P(s)=P_E+s*(P_pi-P_E)` and `h(s)=Phi_K(h_t_E,P(s))`. Differentiate this rollout to obtain the source direction. Do not replace it by independently blending history entries. The fixed endpoint, anchor, source path, Jacobians, and corrector residual must use the same model. Keep numerical solver tests separate from trained-policy results.

Reproduce the following oracle regression independently: 11 initial angles evenly spaced over [.35,.45], both expert gains, pulse starts {4,8,12}, and biases {-0.5,+0.5} applied to recorded four-command prefixes. There are 132 cases. An independent native-coordinate continuation calculation with rtol=1e-9, atol=1e-10, and maximum s-step .05 gave maximum sampled |u|=7.2345319794 and maximum terminal-history residual below 3e-15. These establish useful regression targets, not a proof of feasibility for arbitrary policy prefixes or between all sampled integration nodes.

For theta0=.4, gains(4,4), t=8, beta=+.5, the query state is approximately `(0.1686196129,0.0881408234)` versus recorded `(0.1118478073,-0.1580279508)`. A corrective chunk is `[-6.3687797796,-1.9233939473,2.4621740549,-0.6166756634]`, with terminal history `[0.0748056232,0.0653348668,-0.6166756634]`. Unchanged actions reach approximately `[0.2482555722,0.3040193656,-0.6166756634]`. Compare sufficiently precise values, using tolerances appropriate to the implementation's precision; do not make a test fail merely because a different valid minimum-norm integrator differs below its declared tolerance.

#### Three clearly identified model conditions

1. **Oracle dynamics:** the exact differentiable plant, used to isolate the target-generation mechanism. Physical bounds and endpoint feasibility apply. A demonstration-support filter is unnecessary for oracle predictive validity; label that difference explicitly.
2. **Structured learned dynamics:** fit all three coefficients in `omega_next=a_hat*omega+b_hat*sin(theta)+c_hat*u`, followed by `theta_next=theta+dt*omega_next`, using original training observations/actions only. Infer velocities from consecutive recorded angles. Known dt and functional form are declared physical assumptions. Do not supply true coefficients or expert gains to fitting. Report the rank and singular values of the column-normalized design matrix `(omega,sin(theta),u)`, fitted coefficients, and held-out predictions. A noiseless independent paired-controller check recovered `[.985,.981,.1]` with rank three; use this as a test of the stated setup, not a universal identification claim.
3. **Generic learned dynamics:** a smooth neural next-observation predictor trained on exactly the same expert transitions. Use train/validation calibration and demonstration-support checks as specified in the method section. No additional off-policy transitions or oracle gradients enter fitting.

Measure prediction and action-Jacobian errors against the simulator as **post-training diagnostics**. Those values may not choose individual learned-model labels or thresholds. Save model-consistent expert-anchor errors separately from numerical endpoint errors. Success in matching the model endpoint is not a claim of exact physical return to the recorded endpoint.

#### Frozen perturbation banks and two evaluation modes

The primary augmentation bank contains actual frozen-policy prefixes without injected disturbance. A separate robustness evaluation applies a constant torque bias beta in `{-0.5,-0.25,0,+0.25,+0.5}` over exactly K=4 commands beginning at t in `{4,8,12}`, then removes it:

```text
u_applied[t+j] = clip(u_policy[t+j] + beta, -8, 8), j=0,...,K-1
```

Store applied torque in history. If disturbed prefixes are also used for training, expose them as a separate **disturbance-matched augmentation** condition with independent training/test draws and a shared candidate bank across teachers. Do not silently replace inconvenient natural policy errors with hand-picked disturbances.

**Matched-history recovery:** replay a held-out episode to t, execute a saved frozen-base prefix with the declared bias, and restore every compared student to that identical physical query at q=t+K. Keep previous issued actions, physical velocity, clock, and simulator bookkeeping consistent. With 40 test episodes, three phases, and five biases, this bank contains 600 predefined cases per proposer seed. Expose unavailable source reconstructions separately; teacher rejection is never grounds to remove a student test case.

**Closed-loop recovery:** start every student from the same valid initial histories, let each generate its own prefixes, and apply the same scheduled bias/time. Their pre-pulse states may differ; report this as closed-loop robustness rather than a matched-state comparison. Include undisturbed beta0 rollouts in both modes and record pulse exposure and remaining episode budget.

Success means |theta|<=.02 rad and |omega|<=.05 rad/s for ten consecutive steps within the original 80-step clock. Treat success as a measurement, not early termination that could prevent a scheduled disturbance. For recovery evaluation the ten-step hold must occur after the disturbance; a success flag cached before it is insufficient. Crossing |theta|=pi/2 leaves the intended upright region and is a failure. Record first entry, confirmed hold time, maximum deviation, and censored failures. Do not enlarge pulse strengths, choose only one sign/phase, or change success criteria after inspecting a final performance gap. A strong demonstration-only policy may already recover; that is a valid result.

### 3.3. Push-T experiment

Reuse the original Push-T environment, dataset preparation, and replay checks. Preserve the archive hash and pinned simulator provenance in `configs/data/pusht.yaml`: original 206-episode release, 185 training/10 validation/11 test episodes, absolute pusher targets in [0,512]^2, 0.1-second command ticks with ten 0.01-second physics substeps, native success coverage>0.95, and 300-command timeout. Do not substitute a different T geometry, reward, action convention, or reset ordering while claiming the same benchmark.

The primary solver study uses the repository's state representation and a smooth state world model trained from original training transitions only. Preserve the policy/world-model observation contract: pusher position, block position and orientation, represented consistently with the existing sine/cosine orientation encoding and training-only normalization. Hidden velocities and simulator contact states are evaluation diagnostics, not extra policy inputs. Angle errors use wrapped differences; do not independently interpolate inconsistent sine/cosine coordinates.

Use H=16 and K=4. Declare B and follow-through length explicitly in every run; retain B4 as the initial feasibility screen, while following the method section's prescribed validation-only horizon-selection rules if the full-history constraint requires a longer horizon. Do not call a pseudoinverse least-squares compromise exact endpoint preservation when compensation is incompatible. If B>K, explicitly distinguish completion of a teacher's open-loop B-action correction from a student's replanning after K actions. Do not silently weaken the terminal constraint to improve acceptance.

For physical teacher audits and matched-history tests, restore the actual mid-episode simulator state through the existing verified full-prefix replay procedure. Pose-only reset loses velocities and contact evolution. Verify replay against recorded poses, then perform independent disposable continuation checks, including rendering-on/off invariance. Keep existing native tolerances unless a documented numerical change requires revalidation. Terminal observation-history matching is evaluated for usefulness; it does not prove that all hidden contact state is matched.

Build new versioned train/validation/test query manifests for this method. Reuse demonstrations and verified infrastructure, not stale corrective labels or old result reports. Evaluate the prescribed-query teachers on a common saved proposer-prefix bank and retain rejected/incompatible cases in coverage denominators. CCIL-style model-label diagnostics use its separate bank; its downstream students can still be evaluated on the common physical policy test bank. Stratify audits by free motion, sustained contact, rotation, and contact changes when measured labels are available. The archive contact proxy is not exact onset ground truth; distinguish it from verified simulator contacts.

Report nominal task score/success and robustness under a frozen command-disturbance protocol. Reuse the repository's declared magnitude-ten, four-command contact-triggered perturbation as a named condition if retained; save the exact direction, trigger, issued commands, clipping, and actual exposure. A matched-query bank must use the frozen base's trigger/prefix, whereas a closed-loop test may trigger separately for each student. Never average unexposed cases into a quantity labeled post-disturbance recovery without reporting exposure counts. Additional magnitudes or fixed-clock conditions must be declared in validation configuration before final evaluation.

### 3.4. Comparisons, metrics, and execution stages

Implement FM conditions for demonstration-only training, unchanged expert chunks at the same synthetic histories, one-shot endpoint sensitivity, direct terminal root solving initialized at U_E, homotopy continuation, and the joint geodesic method. The unchanged-label condition is the required noninformative augmentation control. Include the separately specified CCIL-style baseline promised by the paper. Ordinary DP must support demonstration-only, continuation and paired unchanged-label students on **both** tasks. All teacher datasets must remain compatible with DP, but the exhaustive DP-by-teacher-by-model grid is optional. Apply the same matching rules within its separately identified proposer bank. Revision-policy training is optional and is not a prerequisite for completing these experiments.

Avoid an unnecessarily large Cartesian product. First verify the prescribed-query teachers on shared candidate banks and all three pendulum model conditions; screen the CCIL-style generator on its separately declared bank. Run a one-seed pilot to expose pipeline/coverage failures. The full paper recipe uses five independent pipeline-training seeds for the primary contrasts, while reusing each seed's common proposer and world model across teacher comparisons. The baseline student need not be retrained for every teacher/model condition. Teacher screening may cover more conditions than the downstream policy grid, but every reported method must have its declared validation and evaluation evidence.

Match original data, candidate draws, constraints, normalized endpoint tolerances, architecture and inference evaluation counts within each declared comparison. Match total student updates and the synthetic fraction across augmented variants; report the different original-example exposure of demo-only training. Compare continuation/direct coverage and quality against measured computation, and explicitly account for the geodesic solver's additional work. Report full-bank teacher coverage and pairwise common-success comparisons; do not intersect all teachers, since one-shot acceptance may be empty. Empty label sets produce explicit unavailable augmented conditions, not silent fallback or a denominator change. Separate seed-level uncertainty from within-episode repeated cases; initial-angle pairs, multiple phases, and repeated biases are correlated.

Teacher metrics: acceptance fraction over all attempts; rejection reasons; numerical residual; expert-anchor prediction error; actual terminal-history error against the recorded reference; recorded-suffix follow-through error; action-bound violations; and total model/Jacobian evaluations and wall time, including failed attempts and geodesic initialization. Pendulum reports angle and velocity errors separately. Push-T reports pusher/block position, wrapped orientation, raw overlap, and evaluation-only velocity/contact diagnostics where useful. Record improvement against unchanged actions on the same physical query. These paired physical teacher metrics apply to the prescribed-query teachers. Do not initialize Push-T at an optimized CCIL history by pose-only reset and call it a valid physical audit; report CCIL's model-label diagnostics and downstream student evaluations, or a separately justified physical reconstruction protocol.

Student metrics: nominal success, task score, matched-history recovery, closed-loop recovery, recovery time with failures censored, and task-specific maximum deviation. Report uncertainty across independent training seeds. The near-upright pendulum is mildly nonlinear; direct solving can match continuation, and continuation need not beat the one-shot control everywhere. Report that outcome rather than changing the final benchmark.

Require Codex to run numerical/data tests and short end-to-end train/generate/train/evaluate/render smoke workflows for **both** tasks. Smoke outputs must be labeled as smoke. Full pilot/paper training remains for the user to launch using the final commands. Every metric and plot must be regenerable from saved numerical records without refitting. The report must make source privilege, model condition, proposer family, solver, seed, horizon, acceptance denominator, and physical-versus-model evaluation explicit.

## 4. CCIL-style block DisturbedAction baseline

Implement `ccil_block_disturbed_action` as a separate augmentation generator. CCIL's DisturbedAction construction fixes a slightly perturbed demonstrated action and solves for a nearby starting state that returns to the reference successor. Its BackTrack construction instead fixes the expert action and searches for a predecessor of the expert state. The original implementation contains both root-based and explicit backward-Euler variants. Use the root-based DisturbedAction principle here, with the following declared adaptations.

**Why a block adaptation is necessary.** For our two-observation history,

\[
\widehat\Phi_1((o_-,o,a_-),a)=(o,f_\phi(h,a),a).
\]

Matching the complete recorded next history fixes the last component to the recorded action, so one-step DisturbedAction cannot perturb that action. Literal BackTrack to the current recorded history also conflicts with the command slot when the current expert command differs from the preceding one. Do not ignore these coordinates or run backward Euler independently on raw history entries.

**Reference and proposals.** Use the same demonstrated source windows, trained model, normalization, B, and model replay references as the geometric teachers: `hhatE=Phi_K(h_t^E,P^E)` and `yhatE=Phi_B(hhatE,UE)`. Generate an independent, seeded candidate bank around these anchors. Sample a small normalized action perturbation and set

\[
U^G_j=U^E_j+\xi_j\ (j=0,\ldots,B-2),\qquad
U^G_{B-1}=U^E_{B-1}.
\]

The final action must remain fixed because it appears explicitly in the terminal history. For longer history windows, fix every action slot copied into that terminal history. Reject out-of-bound proposals instead of silently changing their distribution by clipping. Select noise scales, proposals per anchor, and the history trust radius using validation data only; preserve all failed proposals.

**Generate the input history, keeping the proposed actions fixed.** Solve

\[
\widehat\Phi_B(h^G,U^G)=\hat y^E,
\qquad \|h^G-\hat h^E\|_Q\leq\rho,
\]

starting at `hhatE`. Use damped minimum-change Newton/Gauss–Newton steps in the history variables, with a rank-aware Jacobian solve and finite work limits. Prefer the nearby root reached by these steps; do not claim a unique or globally closest solution. Reuse numerical infrastructure, but differentiate with respect to the generated starting history, **not** the corrective actions. Keep `UG` unchanged throughout this solve. This distinction is the baseline's mechanism: sample actions, infer their suitable starting histories; our teacher prescribes a learner-generated history and adjusts actions.

Use a valid local history chart. Push-T variables are the four position coordinates and one unwrapped angle for each of the two observations, plus the two preceding-command coordinates: 12 independent variables, decoded to the existing 14-feature history. Pendulum variables are its two angle observations and preceding torque. Evaluate distances and constraints in the declared normalized feature coordinates, with the metric transformed consistently when needed. Preserve unit-circle, native-action, and declared history-admissibility constraints. These optimized histories are synthetic model inputs; proximity and support tests do not certify physical realizability. Do not describe them as actual policy rollouts.

**Acceptance and chunk target.** Require the same numerical endpoint tolerance, expert-replay accuracy, model-support checks, valid coordinates, action/edit limits, and suffix consistency as the other generators. Check the source-history trust radius and the entire predicted recovery rollout. Evaluate the recorded continuation from the candidate's actual predicted endpoint. Separate already-adequate cases and require useful corrections to improve predicted rejoining over unchanged UE. Accepted training examples are

\[
\bigl(h^G,\ [U^G,a^E_{q+B:q+H}]\bigr).
\]

Keep this bank separate from the learner-prefix query bank: there is no same-query teacher comparison. Compare downstream students with matched training updates and synthetic exposure, and report proposal/acceptance counts, source displacement, endpoint residuals, and support distances. Do not use true-simulator outcomes or oracle corrections to generate, repair, or filter learned-model labels.

**Scope and attribution.** This is a shared-world-model, multi-step, history-conditioned adaptation, using a predicted replay endpoint and a chunked FM/DM student. It does not reproduce CCIL's complete original model-training pipeline, and it does not inherit the original theorem automatically. Record these deviations; call it “CCIL-style block DisturbedAction,” not an exact CCIL reproduction. Add tests for fixed terminal command slots, unchanged proposed actions during the history solve, valid angular coordinates, feasible zero-noise reference, and rejection of incompatible roots.

Primary sources: [CCIL paper, §4.3 and Appendix C](https://arxiv.org/html/2310.12972v2); [project](https://personalrobotics.cs.washington.edu/CCIL/); paper-era code pinned to [f656990a4cb9e94cee9726e19a20a7deef918002](https://github.com/personalrobotics/CCIL/tree/f656990a4cb9e94cee9726e19a20a7deef918002), especially `correct_il/gen_aug_label.py::gen_noisy_action_fe`, `correct_il/utils.py::root_finder_s`, and `correct_il/models/nn_dynamics.py`. Do not silently substitute the substantially redesigned current main branch.

## 5. Repository refactoring and shared experiment infrastructure

Implement this study in the existing repository. Substantial refactoring, replacement of old orchestration, and breaking changes to internal APIs/checkpoint schemas are authorized. Do not spend effort maintaining compatibility with the earlier revision-policy experiment. Preserve original demonstration files and existing experiment artifacts; use a distinct experiment namespace so old measurements cannot be mistaken for new ones. Record the inspected base commit and the implementation commit in the new run records.

The repository already contains useful components. Reuse them selectively, with the following concrete changes:

| Existing component | Reuse | Required changes |
| --- | --- | --- |
| `src/rechunk/data/prepare.py`, `data/core.py` | Pinned original Push-T import, checksums, normalization provenance, immutable episode views | Add the pendulum dataset and grouped split protocol; generalize observation/action shapes and episode lengths |
| `src/rechunk/histories/__init__.py` | Causal history construction, issued-command history updates, complete-window checks | Remove two-action-coordinate assumptions; expose history layout metadata; support the correction horizons specified in this addendum |
| `src/rechunk/policies/network.py`, `sampling.py`, `training.py`, `records.py` | Temporal U-Net, flow-matching and diffusion losses/samplers, EMA, optimizer/RNG resume, exact mixture accounting | Separate policy family, revision mode, and training-data condition; support scalar actions and augmented diffusion; remove the compulsory reviser proposer |
| `src/rechunk/environments/__init__.py`, `environments/pusht.py` | Original Push-T physics, deterministic full-prefix replay, disposable branch verification | Add pendulum task metadata and correct disturbance semantics; expose the same verified query branch to every compared method |
| `src/rechunk/evaluation/common.py`, `audit.py`, `policy.py` | Native-coordinate errors, issued versus intended commands, independent physical branches, paired evaluation | Remove old navigation metrics and 2D pulse assumptions from generic code; distinguish teacher, common-history student, and closed-loop student evaluations |
| `src/rechunk/artifacts.py`, `planning.py`, `runner.py` | Atomic records, parent hashes, resumable stages and dependency graphs | Replace old fixed R/F stage lists, primary contrasts, profile-name semantics and stale cost estimates with the new study specification |
| `src/rechunk/visualization/`, `src/rechunk/reporting/` | Video encoders, plotting utilities and portable HTML reports | Generate plots and prose from the new saved records; replace hardcoded old method labels, navigation semantics and numerical conclusions |

### Make task dimensions and temporal contracts explicit

Introduce one task specification that identifies native action dimension, native and encoded observation representations, history layout, action bounds, command interval, environment termination, and task metrics. Propagate it through models, policies, storage, evaluation and plotting. Store its identity/version in checkpoints and label manifests and reject incompatible combinations.

The present code assumes two-dimensional actions in `TemporalUNet` (five input channels and two outputs), policy noise/cache arrays, history packing and shifting, synthetic-label checks, physical evaluation, and media code. The pendulum has one scalar torque. Parameterize these dimensions throughout; do not simulate compatibility by duplicating torque into two channels. For revision-capable networks, the input channel count is determined by noisy actions, cached actions and their mask. Ordinary policies must operate with revision disabled and no required cache.

History masks describe whether observations and past commands actually exist. They are bookkeeping features, not continuous coordinates that the geometric teacher is allowed to deform. The teacher uses complete histories, while policy initialization may use explicitly masked partial histories according to the agreed task protocol. Never synthesize future commands to fill a history.

Specify observations and actions by their temporal meaning. The new pendulum collection has 80 transitions, hence 81 observations and 80 applied actions. The original Push-T release has an action at its final stored observation without a recorded successor; that action can remain an action target but cannot create a supervised dynamics transition. Adapt storage/window construction to these facts rather than inventing an endpoint observation or padding a fake measured transition. Test the final valid policy, dynamics, correction and suffix windows independently.

The existing dataset loader enforces a 90/5/5 episode split through `split_ids`. Replace that universal rule with explicit, checksum-bound split manifests. Preserve the declared Push-T split. For pendulum, group the two controller demonstrations sharing an initial angle before assigning groups to training, validation and test. Fit normalization and every learned support statistic only from the training groups. Overlapping windows must never cross split or episode boundaries.

### Separate the policy family from the augmentation condition

Represent at least these independent choices explicitly:

- Policy family: flow matching or diffusion.
- Revision conditioning: disabled for the main study, optionally enabled for the revision extension.
- Training data: original demonstrations alone, or demonstrations mixed with a named augmentation dataset.
- Frozen proposer: the completed demonstration-only policy whose prefixes define the candidate bank.
- Teacher: the specified target-generation method and its model/solver configuration.

Do not extend the current method-name string logic with `DP+C` alone. Currently the diffusion loss and sampler are selected only by the exact string `DP`; a superficial new label would silently select flow matching. The loss and sampler must depend on policy family, independently of augmentation. Similarly, unchanged-expert labels must be available to ordinary FM and diffusion policies, rather than only the current `R+E` reviser control.

Remove `generate_proposals`' restriction that production proposals require method `R`, and remove the R prerequisite from the experiment graph. For the main FM study, fit and freeze the demonstration-only FM proposer; for the diffusion replication, use a corresponding frozen diffusion proposer. Within a policy family and seed, the prescribed-query teachers receive exactly the same saved proposal bank. CCIL-style action proposals and generated histories form a separately identified bank. An optional shared-bank experiment for comparing fresh and revision policies must be explicitly identified as such; any revision buffer comes from the same sampled chunk that produced the executed prefix.

Preserve the useful training implementation: EMA, explicit random generators, exact original/synthetic draw counts, deterministic resume at optimizer boundaries, atomic checkpoints and source checksums. Train final student variants from identical random initialization within each family and seed, or use an explicitly declared family-specific common warm start with identical inherited updates. Do not mix these conventions across augmentation variants. Count all inherited and subsequent optimizer updates, and keep proposer/world-model/teacher computation separately identifiable.

Use the same training-update and data-mixture plan for compared students. When accepted-label sets differ, report both natural method-specific coverage and the prescribed common-query comparison. Repeated sampling of a small label set is not additional distinct supervision. Preserve exact draw counts, unique labels and unique source episodes. An empty accepted dataset must produce a declared unavailable augmentation condition or an explicitly named demonstration-only fallback; it must never silently become a successful augmented run.

### Freeze candidate banks and make stage dependencies explicit

Create immutable candidate records containing source episode and decision time, original complete history, sampled chunk and actually applied prefix, prefix length, expert prefix and correction seed, model anchor and target, proposer/model/normalizer identities, random seeds, and optional retained buffer. Keep native and normalized quantities distinguishable. Use stable candidate IDs across teachers.

Store every attempted candidate and its outcome, including prescreen failures, solver failures, incompatible directions, bound/support rejection and missing physical audit branches. Retain all applicable rejection flags as well as a readable primary reason. A method that solves fewer candidates must not appear better merely because its difficult cases disappeared from the denominator.

Replace the old fixed experimental contrast `R+C minus F+C` and its compulsory warm/F/R/DP/F+C/R+C graph. The new graph must expose preparation, model fitting, frozen proposer fitting, candidate generation, each teacher, acceptance/export, student fitting, evaluation, and report rebuilding as distinct stages. Scientific scope must be an explicit development/test field, not inferred from whether the profile is literally named `confirmation`. Content-hash the resolved configuration and parents; completed stages are reusable only when their inputs match.

Remove hardcoded four-command disturbances, 2D random directions, old navigation triggers, and fixed perturbation magnitudes from task-independent code. Obtain them from the declared task protocol. Histories must contain the commands actually applied after disturbance and clipping. Report partial exposure, early termination, and remaining recovery budget. The main learned-model augmentation pipeline must not consume off-policy simulator transitions or true audit outcomes as fitting/acceptance information.

### Preserve physically valid Push-T branching

Reuse the existing full-prefix replay and verification machinery. It checks recorded poses, independent replay states, hidden velocities, rewards, and rendering/nonrendering equivalence. Preserve these safeguards when refactoring.

For a matched query, reconstruct the verified pre-prefix physical state and execute the exact saved applied prefix. Recreate that process independently for each teacher/policy branch. `PushT.reset_to` is an initial-pose reconstruction helper and is explicitly unsuitable for a mid-episode branch: pose alone omits velocities and contact state. Do not use a model-predicted history to manufacture a supposedly equivalent simulator state.

The existing audit can replace unavailable exact replay with a measured development rollout aligned to another demonstration. If retained, this fallback must be a separately identified cohort with a common reference alignment for all methods. It must not silently change a failed case into a different successful query. Record unavailable cases, and distinguish physical time from reference-demonstration time whenever they differ.

## 6. Operational defaults, matched comparisons, and bounded scope

The numbers in this section are **initial experimental settings**, not measured optimal hyperparameters or promised runtimes. Implement them as versioned configuration, expose them in every run manifest, and use development/validation data for any justified revision. Freeze the resulting protocol before the final test runs. A scientific gate may fail; save and report that outcome.

### Paired controls and acceptance denominators

The shared corrective-target acceptance rules apply to corrective generators. They do **not** apply to the deliberately unchanged-label control:

- Create `unchanged_at_continuation` by taking exactly the query IDs accepted by continuation and replacing each corrective block with `U^E`, retaining the identical recorded suffix. Inputs, source episodes, label count, sampling order, synthetic fraction, and student initialization/update budget are matched.
- Compute this control's endpoint and follow-through errors, but do not require endpoint equality or improvement over itself. Its purpose is to isolate the value of the corrective label at the same input.
- For direct solving versus continuation, report full-bank outcomes and a **pairwise** common-accepted subset. Train the paired-subset students when making a claim about label quality independent of coverage.
- For geodesic refinement versus continuation, use their pairwise common-success cohort, with a matched unchanged-label control. Also report the entire preselected cohort, including continuation-initialization failures and failed refinements.
- Do not intersect every method's accepted set. Strict one-shot feasibility can make such an intersection empty. One-shot is a required numerical/coverage diagnostic; train a student from it only if it yields a nonempty dataset under its declared rules.
- A separate approximate one-shot experiment may be added with an explicitly changed acceptance policy. It must not be mixed into exact endpoint-preserving results.
- Demonstration-only and augmented students have equal **total** updates and batch size. They necessarily receive different numbers of original-example presentations. Log those counts accurately. An optional duplicate-original control may match source/phase sampling, but duplicates are not new observations.

For the default geodesic experiment, implement continuation-initialized refinement on a preselected subset. A failed initialization is a recorded upstream failure; a failed refinement is not replaced by a continuation label under the geodesic method name. An independently initialized geodesic search is an additional named condition, not required to obtain the initial result.

### Coordinate, solver, and calibration defaults

Use H=16, K=4, L=2, and **L_f=8 for both tasks**. Pendulum uses B=4. Push-T begins with the B=4 screen and the predeclared B in {4,8,12,16} selection panel. Use identity Q/R in fixed training-normalized encoded coordinates unless a run explicitly declares another metric.

Start with these float64 solver settings, then confirm that the independent numerical tests support them:

| Setting | Initial value / rule |
| --- | --- |
| Endpoint accuracy | `norm_inf(Phi_B(h,U)-y) <= 1e-8 + 1e-7*max(1,norm_inf(y))` in normalized coordinates; also report native component errors |
| Directional compatibility | `norm_2(v+D@U_dot) <= 1e-9 + 1e-7*norm_2(v)`; this is a combined absolute/relative test |
| Numerical singular-value retention | `sigma > max(1e-12, 1e-8*sigma_max)`; log the complete spectrum and threshold |
| Retained-spectrum conditioning limit | 1e8, with structural zero singular values treated separately |
| Continuation integration | Adaptive Heun/Euler embedded pair or another verified ODE integrator; initial ds=.05, maximum ds=.1, minimum ds=1e-5 |
| Integration error | Relative 1e-5, absolute 1e-7 in normalized action coordinates; independently enforce the tighter endpoint condition |
| Continuation work | At most 512 accepted steps, 512 rejected trials, 8 corrector iterations per trial, and 12 backtracking attempts per corrector |
| Direct root solve | At most 100 outer iterations and 12 backtracking trials per iteration; same final accuracy, bounds and support rules |
| Corrector damping | Exposed, documented and logged; use residual reduction/trust-region checks, never damping as evidence of exact compatibility |
| Support index | Joint normalized history/action features, training transitions only; k=5 nearest neighbor distance, divided by square root of feature count |
| Support threshold | 99th percentile of the corresponding distances on complete original validation histories/actions |
| Model replay thresholds | Separate 99th-percentile validation calibration at q, q+B and follow-through horizons, with recorded native error summaries and the reliability gate below |
| Already adequate | Unchanged UE already satisfies the numerical endpoint tolerance; preserve this outcome separately |
| Useful predicted improvement | Corrected endpoint error satisfies numerical tolerance and reduces the unchanged normalized endpoint norm by at least 5%; no extra cost-objective surrogate |

The iteration limits above are safeguards, **not matched compute budgets**. Make coverage-versus-work and error-versus-work curves the primary computational comparison, using all-attempt wall time and separately recorded endpoint/source JVPs, Jacobians, correctors and model transitions. Include source-path differentiation and failures in continuation cost. Do not infer a computational advantage by comparing success after unequal iteration limits. Before making a fixed-budget claim, enforce the same per-candidate measured time budget for both methods on the same host, selected once from validation timing, and report cap hits/censored runs. Keep deterministic numerical results and hardware-dependent timing results separately identifiable.

The endpoint, compatibility, ODE integration and model-accuracy tolerances are different objects. Give them different configuration names. If a dtype/backend requires other numerical tolerances, verify them independently and record the changed condition. Do not copy a physical/model RMS error threshold into the endpoint root solver.

Apply the native action box in every condition. For the primary pendulum diagnostic use an explicit edit radius of 16 torque units per action, so this extra constraint adds no restriction beyond the [-8,8] action box. This avoids inheriting the navigation toy's unrelated .625 radius. For initial Push-T development, use a per-command Euclidean edit radius of 25 pixels around the demonstrated correction, with a prespecified validation sensitivity panel at {10,25,50} pixels if the initial setting prevents useful coverage. Publish the choice and panel; never change it after test outcomes. These radii are experimental trust choices, not consequences of the geometry.

Admissibility must also bound previous-command entries in optimized histories, constrain pendulum histories to the upright region, enforce valid Push-T position/orientation representations, and apply the declared support domain. Smooth world-model outputs alone do not make a history admissible.

The following native error caps are starting **model-replay reliability** criteria, not numerical endpoint tolerances: pendulum angle .02 rad and inferred velocity .05 rad/s; Push-T Euclidean pusher/block position 10 pixels each and wrapped block angle 5 degrees. Check every relevant observation in a history. Last-action components on an expert replay should agree by construction. If these caps are unsuitable, revise them only through an explicitly recorded development decision with physical interpretation; do not make an inaccurate model pass by increasing a quantile automatically.

For Push-T horizon selection, use a fixed bank of 256 validation proposals, each with enough recorded successors for the **largest** screened B and L_f. At least 90% of these expert replay anchors must satisfy the native reliability caps at q and q+B. Continuation must accept at least 10% of the entire proposal bank as useful corrections, under all endpoint/support/bound checks. Choose the smallest B meeting both conditions. All proposed cases—including unsupported, incompatible and failed cases—remain in the coverage denominator. Record already-adequate cases separately. These are development viability criteria, not statistical guarantees. If no B passes, produce the full screen and an explicit `no_eligible_horizon` result; the ordinary baseline and diagnostic reports must still be runnable.

Freeze the B/edit-radius/model-architecture and calibration **rules** before final runs. Each independent pipeline seed refits its model and recalibrates thresholds using only the allowed original validation episodes. Do not reuse a pilot normalizer's numerical threshold with another seed/model without checking its provenance. A final seed with poor coverage remains a poor-coverage result; do not choose a different B after viewing its test outcomes.

### Geodesic numerical defaults

Use mesh interval counts N=8,16,32 for development/paper refinement, and N=4,8 for a small smoke check. Initialize with the saved continuation path resampled in s. Eliminate fixed variables and identically satisfied anchor constraints before invoking a constrained optimizer; keep final U_N free. Handle dependent angle-embedding constraints through a valid local chart or a genuinely rank-aware solver.

Use at most 200 constrained outer iterations per mesh initially, with a separately declared derivative/model-work cap. Compare node equality errors, constrained objective, stationarity diagnostics and energy changes across meshes. Start with a 2% relative energy-stability criterion between the last two successful meshes, with an absolute scale floor for near-zero energies. Record the numerical approximation if the limit is reached before convergence.

Do not demand that a coarse straight line between feasible nodes meet the node equality tolerance: a curved manifold generally has a nonzero chord defect. Implement one of these honest checks:

1. Reconstruct the path using local manifold projections and verify its endpoint/admissibility error at dense samples, recomputing energy for that reconstructed path; or
2. Treat the optimizer as a discrete approximation, measure interpolation defect at at least three interior points per segment, and show that the maximum defect decreases with mesh refinement. Use a separate declared interpolation tolerance, initially 1e-3 in normalized endpoint infinity norm. Report the defect and approximation status explicitly.

For the second option, a numerically accepted corrective target still needs the tight **final** endpoint check. A target can be feasible while the proposed joint path remains insufficiently resolved. Store those two statuses separately. A failed or unconverged geodesic approximation must not support a claim about lower feasible-path energy. Admission to the **primary geodesic training bank requires both final-target feasibility and successful constrained/path-resolution status**. Feasible-but-unconverged targets remain diagnostics or a separately named anytime ablation; they cannot silently become geodesic labels by returning the continuation initialization.

Account for continuation initialization, all mesh levels, rejected candidates, objective/constraint derivative calls and final verification. A finite-dimensional local constrained solve cannot establish global geodesic minimality or discover every contact/motion class.

### Candidate budgets and training presets

Use fixed original data splits. For pendulum, set a documented data seed (initially 20261120), independent of the pipeline-training seeds. Use the same valid one-step transitions for structured and neural fitting: k=1,...,79 under the recorded-h[1] initialization convention. Complete four-step neural-loss windows can start only at k=1,...,76; do not invent observations beyond index 80. The oracle evaluates the same transition pool for comparison; it is not fitted. No model gets an extra reset-padded transition.

For closed-loop pendulum execution, start at the genuine recorded h[1], execute **three startup commands**, and then replan every K=4 commands at physical times 4,8,12,... . Apply this one-time startup convention to every policy. It aligns the prescribed four-command pulses with executed prefixes while preserving the original 80-step physical clock. The matched-history tests start directly at their prescribed query times. Success is a metric; do not terminate at an early success before a scheduled disturbance. Leaving the upright region or exhausting the 80-step clock can terminate the episode.

Use equal per-episode/phase sampling rules. Training proposals may be generated at every permitted anchor with multiple saved policy noise draws; repeated draws are distinct proposals, not new demonstrations. For pendulum, use anchors t=4,8,...,60. For Push-T, use K-aligned complete histories with enough remaining recorded data for q+max(H,B+L_f); screen-bank eligibility uses maximum B across the whole panel.

| Preset | Seeds | Neural WM updates | FM / DP updates per proposer or student | Training proposals | Validation screen / physical audit |
| --- | --- | --- | --- | --- | --- |
| Smoke | [17] | 50–200 | 50–200 / 50–200 | 16–32 | 8 proposals / up to 4 available physical branches |
| Pilot | [17] | 5,000 maximum | 5,000 / 5,000 | Pendulum: 600; Push-T: 1,024 | Push-T horizon screen: 256; teacher audit: 64 per task |
| Paper | [17,43,89,113,157] | 20,000 maximum | 40,000 / 50,000 | Pendulum: 2,400; Push-T: 8,192 | Teacher audit: 256 per seed; fixed final policy banks below |

Choose and save exact counts within the smoke ranges in its committed configs; the ranges permit fitting the smoke to the available host. Smoke is a functional check, not a smaller paper result. All oracle and structured-model diagnostics remain available without neural training.

Use the existing temporal U-Net width 64, batch size 64, learning rate 3e-4, EMA .995, and eight sampling network evaluations as starting policy settings. Keep the existing documented family-specific diffusion schedule; verify the relation between diffusion training timesteps and actual inference network evaluations rather than calling both “steps.” Compare teacher effects within a fixed family/sampler budget. Across FM and DP, report actual evaluations and measured latency.

For the neural world model start with width 256, batch size 256, learning rate 3e-4 and a loss equal to .5 times the one-step observation MSE plus .5 times the mean observation MSE over a complete four-step rollout. Sample the one-step and four-step pools with their own valid boundaries, using original transitions only; save the exact loss weighting and feature averaging. Validate one-step, K-step, K+B-step and K+B+L_f forecasts. For Push-T this requires diagnostic horizons through 28 steps in the B=16 panel. Reuse an existing model architecture/loss only after confirming its observation/action contract; record every change. Checkpoint selection uses original validation forecast errors with a frozen rule.

Default augmented-student synthetic fraction is .25; track exact counts. Train from identical random initialization within each family/seed, with all variants receiving their declared full update budget. A demo-only checkpoint can also serve as the frozen proposer if its training recipe matches exactly; record that reuse.

Use independently derived RNG streams for data split, model fit, proposer fit, proposal noise, each teacher's randomness, student fit and evaluation. Deterministic teachers should be deterministic for a fixed numerical environment/configuration. Paired comparisons share the appropriate noise draws and original example order without accidentally sharing mutable RNG objects. Save checkpoint and environment versions.

Initial downstream scope:

| Study | Required conditions |
| --- | --- |
| Main FM, both tasks, neural WM | Demo-only; continuation; unchanged-at-continuation; direct root; CCIL-style block DisturbedAction. One-shot student only if its strict dataset is nonempty |
| Paired label-quality FM | Continuation and direct-root students on their pairwise accepted intersection, if nonempty |
| Diffusion replication, both tasks, neural WM | Demo-only; continuation; unchanged-at-continuation. Other teachers must be compatible with DP data/model interfaces; an exhaustive DP teacher grid is optional |
| Pendulum model diagnostic | Teacher panels for oracle, structured fitted and generic neural dynamics; configurable matched FM continuation/unchanged students for the three conditions |
| Geodesic FM study, both tasks | Continuation, geodesic and matched unchanged-label students on a preselected candidate subset; report natural coverage and their pairwise common-success comparison |

For the geodesic study, initially select 64 training candidates per seed in pilot and 256 in paper, by a saved ID hash before seeing solver outcomes. Increase only as a declared development change. This focused comparison avoids requiring thousands of constrained joint-path solves before any result is inspectable. Do not compare its small-data student against a full-bank continuation student and attribute the difference solely to the path objective.

The paper recipe uses five pipeline seeds. The fixed pendulum matched-history evaluation has 600 cases per proposer seed as specified above; the full closed-loop disturbance grid uses the same held-out initial groups, gains-as-source-identifiers, pulse times and biases. For nominal rollouts, avoid counting repeated zero-bias schedules as independent starts. For Push-T, use all 11 held-out demonstration source episodes for a versioned matched-query bank, plus a fixed bank of 50 native evaluation reset seeds per training seed for nominal and contact-triggered closed-loop evaluation. Distinguish the benchmark reset distribution from held-out demonstration replay; neither is additional training data. Select complete matched-query anchors by a saved stratified rule, initially up to 256 per seed, and report availability/exposure.

Measure success and paired differences across independent training seeds; show each seed. If bootstrapping rollouts, cluster repeated pendulum starts/controllers/phases and Push-T source episodes correctly, and retain training-seed uncertainty. Do not count 600 correlated cases as 600 independently trained policies.

### CCIL-style configuration

Use the block DisturbedAction adaptation above. Initial normalized action-noise sigma is .05, with a validation-only panel {.02,.05,.1}; initial normalized history Q-radius is .5. The final B-th command stays fixed. Use the same source-window budget and predeclared proposals per anchor as the geometric bank, but keep independent CCIL proposal IDs and report its different query distribution. Impose a 100-iteration history-root limit and the same tight endpoint condition. Do not fill a failed CCIL dataset by copying demonstrations or switching to a different generator.

These are adaptation settings, not the original paper's reproduced hyperparameters. Log accepted distinct histories and synthetic exposure as well as model-work cost. Preserve all unsuccessful proposals.

## 7. Validation and implementation completion criteria

Implement meaningful tests for the mathematical and experimental contracts, and run them before declaring completion. Adapt existing tests that already cover useful behavior rather than preserving obsolete assertions for backward compatibility. Relevant starting points include:

- `tests/test_data_env.py`: temporal boundaries, causal issued-command histories, split isolation, angle/scaling conventions, verified prefix replay, and render-independent Push-T contact continuation.
- `tests/test_policy.py`: synthetic-label provenance, shared label draws, full optimizer/EMA/RNG/cache resume, paired sampling and generation traces.
- `tests/test_execution.py`: pulse persistence across replanning, applied commands becoming the next history, and native interaction accounting.
- The existing world-model and teacher tests, supplemented by the mathematical solver checks specified elsewhere in this addendum.

Add end-to-end coverage for scalar and two-dimensional actions; grouped pendulum splits; final observed versus unobserved transitions; augmented FM and augmented diffusion using their correct loss/sampler; ordinary policies ignoring revision buffers; prescribed-query teachers consuming the same candidate bank and CCIL retaining its separate bank; and failed teacher attempts remaining in outputs. Check that true simulator diagnostics and held-out labels cannot enter learned-model fitting or production augmentation through an artifact parent.

Verify that interruption/resume reproduces the intended data order, optimizer state and stochastic sampling. Validate missing-data, incompatible-checkpoint, stale-parent, zero-accepted-label and interrupted-report outcomes. Tests should exercise observable behavior or scientific invariants, not merely assert that configuration strings mirror implementation choices.

Distinguish engineering validation from scientific findings. A smoke run must demonstrate that the complete pipeline executes, records truthful outcomes and produces usable outputs. It need not show that augmentation improves policy performance. Never force acceptance, lower a benchmark threshold, change a held-out perturbation grid, or weaken a baseline merely to turn an unfavorable result into a passing test.

Run short pendulum and actual Push-T validation workflows, including model/proposer stages, candidate generation, teacher execution, evaluation and reporting. Exercise a real augmented student fit when valid labels exist. If the reduced learned-model screen yields none, complete the independent baseline/diagnostic/report stages, test the synthetic-training machinery with separately identified fixtures, and explicitly mark the real augmentation path unvalidated. Use reduced configurations for validation; leave the full training runs for the user. If original Push-T data or an essential runtime capability is unavailable, state the exact blocked stage and verified prerequisites. Do not replace the benchmark with fabricated records and label that an end-to-end success.

## 8. Required plots, videos and reports

Treat visualization as a required experimental output. Every figure must be regenerable from saved numerical records without refitting a model or rerunning a teacher. Save the underlying CSV/JSON alongside PNG and publication-friendly PDF or SVG exports. Build a standalone local HTML report using relative media links. Local outputs must work without a W&B account; W&B integration may mirror them optionally.

Required views are:

1. **Teacher coverage and failure accounting.** Plot acceptance against signed perturbation or deviation magnitude, with total candidate counts and rejection categories, including missing/unavailable cases. Show true terminal-history error and recorded-suffix error, both for natural accepted sets and the prescribed matched-query subsets. Include quality-versus-coverage views and compute per attempted and accepted label.
2. **Model error versus physical error.** Show predicted residual against true simulator residual for identical commands, with a diagonal reference and labeled failures. Report native coordinate components so a small normalized average cannot hide angle or velocity error. Distinguish expert replay error, correction endpoint error, and suffix error.
3. **Pendulum dynamics.** Show demonstrations, common query states, accepted/rejected queries, and executed recovery trajectories in the angle–angular-velocity plane. Add angle, angular velocity and applied torque traces with physical bounds, the correction endpoint, and replanning times. Diagnostic angular velocity must not become an extra policy input.
4. **Continuation traces.** Plot endpoint residual, compatibility residual, numerical rank/retained singular spectrum, action-bound margins, step sizes and corrector work against the artificial continuation parameter. Plot the deformation of the complete action sequence as a heatmap with separate axes for continuation parameter and physical action index. Make the distinction between those two clocks explicit.
5. **Geodesic diagnostics.** Show joint deformation paths, feasible objective values, endpoint residuals and numerical status, mesh-refinement effects, and time/derivative work. Compare energies using the same metric and discretization. A lower penalty objective with a larger constraint violation must not be reported as a better feasible geodesic.
6. **Student performance.** Plot nominal performance, common-history recovery and closed-loop recovery separately. Show signed disturbance and phase effects, paired differences and individual training-seed points. Construct uncertainty from the actual independent units; many rollouts from one trained policy do not constitute many independent training seeds. Annotate label amounts, sampler evaluations and training budgets.
7. **Synchronized case videos.** Show the same physical query and time axis for unchanged commands, competing corrective teachers and student actions. Distinguish model forecasts from physical execution visually. Include commanded/applied actions, endpoint target, splice/replan times, solver status and early termination. Preselect representative case IDs independently of outcomes; add clearly labeled diagnostic success and failure examples without presenting them as aggregate evidence.

Use consistent colors and method names across tables, plots and videos, readable native units, comparable axes, and equal aspect ratios for spatial geometry. Decode representative generated GIFs/MP4s, inspect frames, verify nonempty duration and image content, and check HTML links after copying the report directory. Include unresolved or negative results visibly. Existing report files contain old hardcoded numbers and narrative conclusions; replace those with calculations from this experiment's records.

## 9. Required command interface and runbook

The commands below are a **contract for the implementation to create and validate**. They are not claimed to exist in the audited repository. Codex must implement this interface or update this entire command block and `RUN_EXPERIMENTS.md` to an equally clear, fully exercised interface before finishing. Do not hand the user aspirational commands.

### Configurations and stages to provide

Create these complete, versioned profiles under `configs/geometric/`:

- `pendulum_smoke.yaml` and `pusht_smoke.yaml`.
- `pendulum_pilot.yaml` and `pusht_pilot.yaml`.
- `pendulum_paper.yaml` and `pusht_paper.yaml`.
- `pendulum_geodesic.yaml` and `pusht_geodesic.yaml`, for the focused matched geodesic student study.
- `pendulum_model_diagnostic.yaml`, for the oracle/structured/neural teacher and optional matched-student panel.

The presets must resolve into explicit stage dependencies and artifact paths. Set `scope=development` for smoke, pilot and model-selection diagnostics, using training/validation data only; set `scope=final` for frozen paper and paper-level geodesic evaluation. Scope is an explicit validated field, not a string inferred from the profile name. The diagnostic profile defaults to development; a final model-comparison variant requires its own frozen configuration. Use a new module entry point, initially `python -m rechunk.geometric`, with:

| Subcommand | Required behavior |
| --- | --- |
| `doctor` | Check supported Python/runtime, imports, CPU/CUDA, renderer/video codecs and data availability; no training |
| `prepare` | Deterministically prepare the specified task and immutable split/normalizer inputs |
| `plan` | Resolve a config and output namespace; print intended stage/model/student counts, data parents and measured/unknown cost estimates; do not fit |
| `run` | Execute/resume the dependency graph up to an explicit stage |
| `select` | After the validation screen, write a protocol-selection manifest with its rule, evidence and chosen settings, or a clear failed-gate result |
| `status` | Show completed/pending/failed stages, counts and paths |
| `report` | Rebuild tables/plots/HTML using existing numeric records only |
| `validate-artifacts` | Check schemas, hash lineage, complete records, media decoding and portable report links |

Expose ordered coarse stages `fit`, `screen`, `labels`, `students`, `evaluate`, `report`. The screen includes validation teacher diagnostics. Selection freezes the protocol for later label generation; `run --through report` may invoke the predeclared selection rule automatically once screening completes. Paper plans must import a hash-bound pilot `selection.json` and must not silently select on test performance. A successful selection enables its eligible augmentation branches. A failed selection is still a valid scientific record: the paper planner must allow a baseline/diagnostic-only graph with those augmentation descendants marked blocked, so no additional undocumented command is needed.

A paper selection manifest freezes hyperparameters and calibration rules, not pilot model weights. Each final training seed builds its required original-data model/proposer artifacts. Preserve per-seed validation diagnostics and retain the frozen B, including when a seed has poor coverage; do not rerun pilot horizon selection inside final evaluation.

`select` must be idempotent and hash-bound. Automatic pilot selection writes exactly `<run-dir>/selection.json`, the artifact used in the commands below. Creating this expected stage output is not a mutation of the resolved input configuration. Final runs import it; they do not overwrite or reselect it.

Treat `blocked_no_horizon`, `unavailable_no_labels`, empty paired intersections and upstream geodesic failures as terminal **scientific** statuses for the affected graph nodes. Independent baseline, diagnostic and report nodes continue under `run --through report`. A valid scientific-failure record is not a software exception or permission request. `select` can finish successfully as a command while reporting a failed viability result in its JSON and console summary. Reserve execution errors for corrupt inputs, implementation failures and unavailable runtime prerequisites, and report those separately.

Use one reliable `--run-dir` per planned run; store all resolved parent/artifact locations there. `--resume` must be idempotent and reject a changed parent/configuration rather than reusing stale outputs. A new condition gets a new directory. Report-only commands must not call training, sample new policies, refit thresholds, query the simulator, or require cloud credentials.

### Commands Codex must exercise on reduced configurations

From the repository root:

```bash
export RECHUNK_GEOMETRIC_ROOT="$PWD/artifacts/geometric"

uv sync --locked --python 3.11
uv run --locked python -m rechunk.geometric doctor
uv run --locked pytest -q

uv run --locked python -m rechunk.geometric prepare \
  --task pendulum_recovery --root "$RECHUNK_GEOMETRIC_ROOT"
uv run --locked python -m rechunk.geometric prepare \
  --task pusht --root "$RECHUNK_GEOMETRIC_ROOT"

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pendulum_smoke.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_smoke" --device cpu
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_smoke" \
  --through report --resume

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pusht_smoke.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_smoke" --device cpu
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_smoke" \
  --through report --resume

uv run --locked python -m rechunk.geometric validate-artifacts \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_smoke"
uv run --locked python -m rechunk.geometric validate-artifacts \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_smoke"
```

Update the environment lock reproducibly if required dependencies change; do not keep `--locked` in a runbook with a stale lock file. Respect the repo's supported Python range. Keep reports local and make W&B optional.

Exercise resume by interrupting a small controlled run at a checkpoint boundary and resuming it; compare its records against the uninterrupted reference. Repeating a finished run should reuse verified outputs. Exercise `report` after model objects have been unloaded to demonstrate that saved records suffice.

Both teachers need successful independent mathematical tests, including the actual joint geodesic optimizer. Both policy families need a real loss/sampler/augmentation smoke test. Run actual Push-T rather than a renamed toy. The short learned-model screen may produce no accepted labels; report that scientific/numerical outcome honestly. Use separately identified analytic/fixture cases to test serialization and synthetic training branches if necessary, never to fabricate accepted labels in the real benchmark. If a real Push-T augmented-student path could not be exercised, state that exact limitation in the completion report.

Do not launch the full pilot/paper grids merely to claim completion of implementation. Run enough reduced validation to expose indexing, gradient, family-dispatch, solver, rendering and resume failures. Continue fixing those issues, then provide the full-run commands.

### User-launched development runs

These are the initial command forms to implement. The final runbook must state actual supported device names and any host-specific setup.

```bash
export RECHUNK_GEOMETRIC_ROOT="$PWD/artifacts/geometric"

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pendulum_pilot.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_pilot" --device cuda
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_pilot" \
  --through report --resume

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pusht_pilot.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_pilot" --device cuda
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_pilot" \
  --through screen --resume
uv run --locked python -m rechunk.geometric select \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_pilot"
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_pilot" \
  --through report --resume
```

A `select` failure should explain which prespecified viability tests failed and where the diagnostic plots are. It must not demand that the user approve mislabeled data. Other independent diagnostics and the demonstration-only evaluations should remain runnable.

### User-launched paper and geodesic runs

After reviewing the pilot and freezing development choices, the following commands should launch the declared multi-seed studies. A failed horizon gate prevents that augmented condition from being claimed complete, while the independent baseline/diagnostic branches remain runnable.

```bash
export RECHUNK_GEOMETRIC_ROOT="$PWD/artifacts/geometric"

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pendulum_paper.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --selection "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_pilot/selection.json" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_paper" --device cuda
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_paper" \
  --through report --resume

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pusht_paper.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --selection "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_pilot/selection.json" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_paper" --device cuda
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_paper" \
  --through report --resume

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pendulum_geodesic.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --selection "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_pilot/selection.json" \
  --parent-run "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_paper" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_geodesic" --device cuda
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pendulum_geodesic" \
  --through report --resume

uv run --locked python -m rechunk.geometric plan \
  --config configs/geometric/pusht_geodesic.yaml \
  --root "$RECHUNK_GEOMETRIC_ROOT" \
  --selection "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_pilot/selection.json" \
  --parent-run "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_paper" \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_geodesic" --device cuda
uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_geodesic" \
  --through report --resume
```

A focused geodesic plan should reuse compatible model/proposer/query artifacts from `--parent-run`. It must train its properly matched subset students, not reuse an unmatched full-bank continuation student and call that a controlled comparison.

Provide an equally explicit command for `pendulum_model_diagnostic.yaml` in the final runbook. Do not force a new neural-model fit for an oracle-only diagnostic that does not need it.

### Status, resume, and plots without recomputation

```bash
export RECHUNK_GEOMETRIC_ROOT="$PWD/artifacts/geometric"

uv run --locked python -m rechunk.geometric status \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_paper"

uv run --locked python -m rechunk.geometric run \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_paper" \
  --through report --resume

uv run --locked python -m rechunk.geometric report \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_paper" --rebuild

uv run --locked python -m rechunk.geometric validate-artifacts \
  --run-dir "$RECHUNK_GEOMETRIC_ROOT/runs/pusht_paper"
```

Print the exact report location at the end, normally `<run-dir>/report/index.html`, and paths to the main figure PDFs and synchronized videos. A copied report directory must remain browsable with relative links. Provide a compact command to serve the report locally if a browser requires HTTP, but do not make external hosting necessary.

## 10. Required implementation order and final evidence

1. Inspect instructions, current branch and uncommitted changes. Record the diff from the audited base. Write a short implementation plan and test inventory.
2. Refactor task dimensions, episode/time indexing and family/augmentation dispatch. Add the pendulum environment/data protocol and protect Push-T replay.
3. Implement and independently test endpoint derivatives, weighted solves, continuation, direct root and the full joint geodesic optimizer. Resolve numerical failures before large data generation.
4. Add immutable proposer banks, learned-only filtering, the paired unchanged control, CCIL-style generation, and all-attempt artifacts.
5. Connect ordinary FM and DP students, teacher audits, both evaluation modes, plots and videos.
6. Exercise reduced workflows, numerical tests, resume and report-only rebuilding. Inspect the scientific plots and decoded videos; do not rely solely on exit codes.
7. Review the integrated changes for data leakage, action/history indexing, altered objectives, incomparable baselines, invalid physical branches and misleading reports. Use an independent reviewer if available, then address its concrete findings.
8. Deliver `IMPLEMENTATION_GEOMETRIC_CORRECTIONS.md` and `RUN_EXPERIMENTS.md`. Include every command actually run, test status, inspected artifacts, scientific/runtime limitations, and the final full-run commands.

Use existing dependencies where suitable and update the lock file for any added solver. Keep a clear distinction between model fitting, teacher selection and student training. Avoid broad unrelated refactoring. Do not publish, merge, or send messages as part of this assignment.

Completion is evidence-based: code, meaningful tests, short honest end-to-end records, inspected figures/videos, and verified instructions for the user's full experiments. A “method implemented” message without those outputs is incomplete.

## 11. Codex handoff requirements

At completion, provide an implementation summary, the exact commands actually exercised, test outcomes, and the paths of smoke-run plots/videos/reports inspected. List unresolved limitations precisely and distinguish implemented functionality from validated functionality. Provide a concise runbook with copy-paste commands for data preparation, tests, reduced end-to-end runs, teacher diagnostics, full user-launched experiments, status/resume, and plot-only rebuilding. The final commands must resolve the new run artifacts reliably rather than copying stale hash-derived paths from the old README. The runbook and plots must remain usable independently of the conversation.

## 12. Sources and provenance for implementation

The repository audit above used the following source paths at [the audited commit](https://github.com/Ricvalp/rechunk/tree/48215330cdbc68464cfaa6c7c7ced384f4d7e24b):

- `src/rechunk/histories/__init__.py`; `data/core.py`; `data/prepare.py`.
- `src/rechunk/models/dynamics.py`; `models/training.py`.
- `src/rechunk/policies/network.py`; `sampling.py`; `training.py`; `records.py`.
- `src/rechunk/teachers/candidates.py`; `optimization.py`; `calibration.py`.
- `src/rechunk/environments/pusht.py`; `evaluation/common.py`; `audit.py`; `policy.py`.
- `src/rechunk/planning.py`; `runner.py`; `reporting/`; `visualization/`; existing tests and configs.

The pendulum equations, data sizes, horizons, pulse grid and golden oracle example come from the project's extended-abstract experiment description and working toy appendix. The Push-T dimension/rank issue follows from the actual history encoding. The new implementation defaults and run interface above are proposed specifications; they are not results already obtained in this repository.

Relevant primary references:

- [Chitour, *A continuation method for motion-planning problems*, ESAIM COCV 12(1), 139–168, 2006](https://www.numdam.org/article/COCV_2006__12_1_139_0.pdf): background for lifting a source deformation through an endpoint map. The present teacher and its admissibility restrictions must be stated explicitly.
- [Whitney, *Resolved Motion Rate Control of Manipulators and Human Prostheses*, 1969](https://doi.org/10.1109/TMMS.1969.299896): classical differential inverse/pseudoinverse control context; the weighted endpoint-map construction is not a new matrix identity.
- [Krishnamoorthy, *An Improved Data Augmentation Scheme for Model Predictive Control Policy Approximation*, 2023](https://arxiv.org/abs/2303.05607): a relevant predictor–corrector augmentation comparison. Do not attribute its optimal-solution sensitivity guarantees to our demonstrated endpoint-preservation problem.
- [CCIL paper](https://arxiv.org/html/2310.12972v2) and the pinned paper-era code linked in the CCIL section: related corrective-data augmentation and the required explicitly adapted baseline.
- [Diffusion Policy project](https://diffusion-policy.cs.columbia.edu/) and [official implementation](https://github.com/real-stanford/diffusion_policy): Push-T benchmark/data provenance and diffusion-policy context.

Read source definitions before porting details; preserve applicable attribution and licenses. These references motivate careful comparisons. They are not evidence that the new pipeline is novel, globally optimal, or empirically successful before the experiments are run.
