# PROMPT.md — ReCHUNK corrective targets from a fixed offline dataset

## 0. Assignment and intended result

You are Codex. Build a **new, self-contained research repository from scratch** for the experiments specified here. A suitable repository name is `rechunk-corrective`. This is an implementation and experimental-validation assignment, not a request for another proposal.

The method under study is ReCHUNK with **world-model-generated corrective targets**. It learns to revise a previously generated action chunk. During offline training, a learned dynamics model predicts the consequences of executing part of that chunk, and a short action optimization constructs a corrective training target. At deployment, only the learned policy runs: there is no world-model planning or corrective optimization online.

The researcher's central hypothesis is:

> A useful dynamics model may only need to be accurate near demonstrated histories and commands. If the policy stays sufficiently close to that region, short model-generated corrections may improve imitation learning using the same original demonstrations.

Treat this as an empirical hypothesis. Measure where the model is accurate, whether actual policy proposals remain in that region, whether optimized corrections stay there, and whether the resulting labels improve behavior. Do not assume these conditions hold merely because expert-action prediction error is low.

Implement two environments:

1. A simple, fully observed 2D inertial-navigation toy, with interpretable momentum and obstacle-avoidance behavior.
2. The original simulated Push-T environment and approximately 200-trajectory demonstration release associated with Diffusion Policy [1].

The primary Push-T study must use **only that original demonstration dataset for task-specific fitting**. All policies and world models use the same training episodes. Do not introduce the approximately 18,500–20,000 additional replay trajectories used by some visual-world-model papers.

**Visualization is a first-class deliverable.** Produce synchronized videos, short GIF previews, and an indexed local HTML report linking each qualitative example to its numerical record. Show failed predictions and rejected corrections as well as successes.

Complete the end-to-end software, meaningful integrity checks, and small executable pilots. Progress to the staged experiments below within available compute. If full runs require unavailable hardware, finish the runnable configurations and job manifests, run what is feasible, and identify exactly what has and has not executed. Never report configured experiments as completed results.

### 0.1 Priorities

In order:

1. Correct data semantics and an enforceable boundary between training and simulator evaluation.
2. World-model prediction quality, especially on policy-generated and locally perturbed commands.
3. Physical validity and coverage of corrective labels.
4. Matched policy comparisons.
5. Carefully bounded sweeps and confirmation runs.

A disappointing scientific result must not leave the rest of the implementation missing. Incorrect indexing or data leakage must stop affected computations until fixed. Low prediction quality, low label acceptance, and negative policy gains must be preserved and explained.

### 0.2 Scope and autonomy

- Create a new repository; do not modify or depend on a legacy ReCHUNK implementation, its caches, checkpoints, normalizers, or experiment outputs.
- If the current directory contains an unrelated repository, create a separate directory.
- Use Python and PyTorch unless the execution environment makes this impractical. Prefer a small, readable implementation over a large framework.
- Reuse appropriately licensed reference components where useful, with provenance and pinned revisions. Starting from scratch does not mean reimplementing Pymunk or a standard U-Net unnecessarily.
- Resolve routine engineering choices autonomously and document them.
- Do not add geometric source retrieval, Riemannian/Finsler metrics, online RL, DAgger, or an online MPC controller to the primary method.
- Do not introduce contraction constraints or claim stability guarantees. The current task is to evaluate the stated corrective-target method.
- Do not publish a remote repository, purchase compute, or assume cluster credentials/account names.
- Maintain `IMPLEMENTATION_NOTES.md` recording choices, deviations, unresolved blockers, and results actually obtained.

## 1. Non-negotiable experimental contract

### 1.1 Permitted information and data

For Push-T, all task-specific training must derive from:

- Original training-split observations and commands.
- Synthetic predictions and targets produced by models fitted to those training episodes.
- Environment interface information needed to interpret commands, timestamps, legal action ranges, and task geometry.

Validation episodes may be used for model selection and prespecified calibration. Test episodes and final evaluation conditions must remain untouched until configurations are frozen.

Do not use:

- Additional simulator transitions as world-model training data.
- Noisy replays, random exploration datasets, recovery demonstrations, or extra expert queries.
- Simulator-generated next states to repair or augment the original dataset.
- Actual simulator outcomes to accept/reject individual synthetic training examples.
- Pretrained Push-T dynamics, policy, LeWM, JEPA-WM, or corrective-teacher checkpoints.
- Full simulator velocities, contact impulses, or hidden engine state as extra Push-T policy/world-model inputs.
- Future expert observations as inputs to a forecast.
- Demonstration validation/test statistics in normalization or learned representations.

The simulator is allowed for **evaluation and diagnostics**: forecast evaluation, verified branching, executing fixed candidate corrections, policy rollouts, and visualization. Store these outputs outside every fitting-data namespace.

The toy is an exception only for its **initial, fixed demonstration collection**. Generate and freeze its original dataset once, as specified below. Subsequent simulator evaluations and exact-dynamics reference corrections remain evaluation-only.

### 1.2 Generic visual pretraining

The strict primary models are trained from scratch on the permitted task data: state MLP, state ensemble, and a LeWM-style visual model.

Also implement a separate frozen-DINO-feature JEPA-WM comparison. A generic pretrained DINO encoder contains external image pretraining. This is allowed only as an explicitly named **generic-image-pretraining comparator**, never described as learned entirely from the 200 demonstrations. Its dynamics predictor, pose readout, and any task-specific decoder must train only on the shared Push-T training split. No pretrained Push-T components may be loaded.

Keep this comparator in a separate configuration group and outside the default strict-from-scratch confirmation table. It must be runnable, with the encoder checkpoint and pretraining provenance recorded. If its corrective labels are used in a secondary policy comparison, both fresh and revision students receive exactly the same labels. Do not attribute a gain over a scratch baseline solely to action-chunk revision.

### 1.3 Fair policy comparisons

The essential internal methods are:

| ID | Previous chunk used as input/source? | Corrective examples? |
|---|---|---|
| `F` | No | No |
| `R` | Yes | No |
| `F+C` | No | Yes |
| `R+C` | Yes | Yes |

`F+C` and `R+C` must receive **the exact same synthetic input histories and target chunks**, with the cache omitted only for `F+C`. They must not receive independently generated datasets.

Match original episodes, observable history, policy backbone scale, horizon, executed commands per call, supervised-target budget, and inference network evaluations. Report actual wall-clock costs as well.

Include a matched-input Diffusion Policy baseline as the external IL reference. Its diffusion objective and sampler differ legitimately; clearly identify the observation/action adapter and avoid presenting its score as a reproduction of a published number.

## 2. Repository, configuration, and reproducibility

Use a clean package structure. Exact names can differ, but keep these responsibilities separate:

~~~text
README.md
PROMPT.md
IMPLEMENTATION_NOTES.md
pyproject.toml
dependency lock file
configs/
  data/
  env/
  world_model/
  policy/
  teacher/
  experiments/
src/rechunk/
  data/
  environments/
  histories/
  models/
  policies/
  teachers/
  evaluation/
  visualization/
  reporting/
  cli.py
scripts/
  local/
  slurm/
tests/
artifacts/                 # ignored by git; configurable storage root
~~~

Provide documented commands for:

- Data download/inspection, splitting, normalization, and dataset reports.
- Toy demonstration generation and freezing.
- Replay/branching verification.
- World-model training and offline forecast evaluation.
- Fresh-policy and generated-cache-reviser training.
- Frozen proposal generation.
- Corrective-label optimization and acceptance.
- Independent physical audits.
- Corrective-student training.
- Full policy evaluation.
- Video/GIF rendering, aggregation, and report generation.
- A bounded `smoke` workflow and a `plan --dry-run` equivalent.

Each run must record:

- Resolved configuration and its hash.
- Git revision and whether the working tree was dirty.
- Dataset checksum, episode-split checksum, normalization checksum.
- Dependency versions, hardware, precision, seeds, and RNG states.
- Parent checkpoint IDs and label-dataset IDs.
- Observations, command units, action projection, physical time interval, and horizons.
- Status: planned, running, completed, invalid, failed, scientifically-unpromising, or not-run, with reasons.

Save training state atomically: model, optimizer, scheduler, EMA where used, step/target counters, and RNG state. Resume must preserve the trajectory sampling and cache-bank state or explicitly rebuild a versioned bank from the stored producer.

Do not commit datasets, checkpoint weights, credentials, or videos. Provide portable artifact paths, content hashes, and manifests. Rendering/aggregation must not require retraining.

## 3. Push-T dataset and environment

### 3.1 Use the original release faithfully

Start from the official Diffusion Policy release and documentation [1], including the `pusht_cchi_v7_replay.zarr` dataset supplied in its Push-T archive.

The release is commonly described as approximately 200 trajectories; the official repository documents **206 episodes and 25,650 rows**. Inspect the actual downloaded artifact. Do not discard six episodes merely to make the count exactly 200.

Write `DATASET_CARD.md` with:

- Download source, license, checksum, array schema, actual counts, and frame/action rate.
- Per-episode lengths and available fields.
- Counts of valid transitions and valid chunk/teacher windows.
- Missing/corrupt data, duplicate episodes if detected, and any objective exclusion rule.
- Distinction between original trajectories, overlapping windows, and generated labels.

Do not import a reference loader's default `max_train_episodes=90` cap. Do not copy a normalizer that fits the entire replay buffer before applying episode masks. Inspect all reused loaders.

### 3.2 Fixed episode split

Use a seeded permutation of complete episode IDs, with seed `20261120`, and:

~~~text
n_train = floor(0.90 * N)
n_validation = floor(0.05 * N)
n_test = N - n_train - n_validation
~~~

For 206 valid episodes this is **185 train / 10 validation / 11 test**. For exactly 200 it is 180 / 10 / 10. Save the actual IDs, not just the seed. Use the same split for every world model, policy, probe, decoder, and teacher.

This maximizes the training data while preserving separate model-selection and final prediction checks. The small validation/test episode counts limit statistical precision: do not treat thousands of overlapping windows as thousands of independent test episodes.

Fit every normalization, learned feature transform, and support-search index on the training episodes only. Calibrate thresholds on validation episodes or episode-disjoint cross-validation within training, as explicitly specified. Do not tune on the test episodes.

For data-efficiency runs, use nested training subsets of 40, 90, and all training episodes, sampled from the same fixed training ordering. Refit all task-specific components on the corresponding subset; a 40-demo student must not quietly use a world model trained on all 185 demos.

### 3.3 Verify observation/action indexing

The intended convention is:

- `o_t` is observed first.
- Command `a_t` is issued next.
- Its result is `o_{t+1}`.

Inspect the actual collection code and artifact to verify this. The original collector appends the observation and action before stepping the environment. An episode with N stored observation/action rows therefore normally supplies N−1 measured one-step transitions. Its final action does not automatically have a stored successor observation.

Do not cross episode boundaries, synthesize a measured terminal successor, or use repeated terminal padding as a world-model target.

Use distinct timestamp-labelled fixture values to verify every history, target, successor, cache shift, and follow-through slice before training.

### 3.4 Native command and physics interface

Use the original Push-T command convention: a two-dimensional **absolute pusher target**, followed by the environment's low-level controller. A command is not the pusher's realized position and does not specify the block's state.

Pin a compatible original environment revision and physics dependencies. Verify and record the original timing (nominally 10 Hz command updates and 100 Hz physics), action limits, reset semantics, termination criterion, rendering settings, and score definition. Do not silently substitute a gym-pusht or world-model fork with different reset/action/physics semantics.

Increasing K changes how often the policy receives new feedback; it must not also change physics time step, low-level controller gains, or how long each native command is held.

Use the recorded RGB observations for visual fitting. Display frames with overlaid future commands or action markers must never become training observations. Inspect actual image dtype/range rather than assuming the README's example schema.

If recorded contact counts are used only to stratify diagnostics, verify their temporal meaning. In the original collector the contact count stored alongside row t reflects the preceding environment step; a transition under a_t may need the contact information at t+1. Do not blindly use an unverified contact field.

## 4. Histories, normalization, and causal updates

### 4.1 Definitions

Let:

- `o_t`: currently available observation.
- `a_t`: command issued after observing `o_t`.
- `L`: number of observation time points in the history.
- `H`: number of future commands in a generated chunk.
- `K`: number of those commands executed before observing and replanning.
- `B`: number of corrective commands optimized by the offline teacher.
- `L_f`: number of recorded commands used to check follow-through after correction.
- `M`: policy-network evaluations used to generate a chunk.

Use 0-based, half-open slicing throughout: `x[i:j]` includes i and excludes j.

Define:

\[
h_t=(o_{t-L+1},\ldots,o_t,\ a_{t-L+1},\ldots,a_{t-1}).
\]

The primary setting is `L=2, H=16, K=4, B=4, L_f=2, M=8`.

For Push-T, encode a pose as:

\[
e(o_t)=(\widetilde p_x,\widetilde p_y,\widetilde b_x,
        \widetilde b_y,\sin\theta,\cos\theta).
\]

Positions and commands use fixed scales fitted from the training split. With L=2, the history contains two six-dimensional pose encodings and one two-dimensional previous command: **14 measured features**. Validity masks for padding may be supplied separately and must be identical across policy variants.

Do not call this history a fully observed Markov state. Hidden physical quantities can still affect contact dynamics.

### 4.2 Beginning and end of episodes

Define one causal initialization convention and use it during training, proposal generation, and deployment:

- Repeat the available initial observation into missing observation slots.
- Fill missing command slots with a documented neutral placeholder and mark them invalid.
- Do not fill a missing previous command with the future expert target a_0.
- Start with an empty action cache.

For the initial implementation, skip policy/teacher anchors whose required target or follow-through extends beyond available data. Keep original episode-start policy examples, with the causal padding above. Teacher construction may skip anchors with incomplete real history, but must report this.

### 4.3 World-model rollout

A next-observation predictor takes `(h_t,a_t)` and predicts `o_{t+1}`. Its recursive update inserts the supplied command:

\[
\hat o_{t+1}=f_\phi(h_t,a_t),\qquad
\hat h_{t+1}=\operatorname{shift}(h_t,\hat o_{t+1},a_t).
\]

For L=2, this becomes `(o_t, o_hat[t+1], a_t)`. Later predictions must use earlier predictions, not future expert observations.

Record the command actually issued after action projection and any evaluation disturbance. This is also the previous-command feature supplied at the next policy call.

Handle angles with circular arithmetic. A scalar angular increment followed by reconstruction of sine/cosine is acceptable. Unrestricted predicted sine/cosine vectors must not drift off the unit circle. Report angular errors in degrees using the wrapped angular difference.

### 4.4 Comparable histories

The primary state-model and student setting uses L=2. Longer histories are prespecified ablations. Keep histories matched across methods within a comparison.

If a visual-model recipe uses a different history length, either adapt it to the common L or compare it with a state model using the same additional history. Identify the adaptation explicitly; do not call an L=2, native-step implementation an exact reproduction of a paper using three frames and five-command action blocks.

## 5. Toy environment and fixed demonstrations

### 5.1 Dynamics and observation

Implement a planar point mass with state `s=(p_x,p_y,v_x,v_y)`:

\[
v_{t+1}=(1-\gamma\Delta t)v_t+\Delta t\,u_t,\qquad
p_{t+1}=p_t+\Delta t\,v_{t+1}.
\]

Suggested default physical parameters:

| Quantity | Default |
|---|---|
| Native command interval | 0.1 s |
| Damping gamma | 0.6 per second |
| Acceleration limit | Euclidean norm at most 2.5 |
| Workspace | [-1.5,1.5] × [-1.0,1.0] |
| Robot radius | 0.035 |
| Circular obstacle | Center (0,0), radius 0.25 |
| Start | Near (-1.1,0), with small predefined position/velocity variation |
| Goal | (1.1,0) |
| Goal condition | Position error ≤0.08 and speed ≤0.10 for five native steps |
| Maximum episode length | 100 native commands |

These are proposed defaults, not validated results. Check demonstration feasibility before freezing the dataset; log any necessary parameter adjustment made at that point.

Commands are accelerations, not positions. All policies receive the same full p,v observation and causal command history. The goal is fixed; if a variable-goal extension is implemented, provide the goal to every policy.

Use swept-segment collision checks against the obstacle enlarged by the robot radius. Terminate on collision or leaving the workspace. Do not introduce unseen bounce/contact dynamics into a toy trained only on successful navigation trajectories.

### 5.2 Two stages of toy difficulty

Implement two named variants:

1. `single_route`: all demonstrations pass above the obstacle. Use this first to debug prediction and unambiguous corrections.
2. `two_routes`: upper and lower routes occur with equal frequency. Use this to examine plan continuity and unnecessary route changes.

Each variant has its own fixed dataset of 200 demonstrations with the same split rule as Push-T. Each is a separate task condition, not extra data available only to one method. Group related generated trajectories together during splitting if a generation procedure shares the same initial condition/trajectory template across variants or episodes.

Generate smooth expert paths with varied route clearance, starts, initial motion, and duration. Realize them using a feedback tracking controller or discrete inverse dynamics with feasibility checks. Record the states actually produced by the toy integrator and the commands actually applied. Expert motions must stop at the goal.

Document the teacher, parameter ranges, all attempted seeds, and any rejected demonstration generation. After the datasets are frozen, no new demonstrations may be generated because a learned model or policy fails.

Varying successful trajectories is allowed during this initial collection. Do not add arbitrary noise to stored commands while keeping the old successor states as if they were valid new transitions.

### 5.3 Exact dynamics and local feasibility

The analytic dynamics are available only for:

- Initial toy demonstration collection.
- Environment execution.
- Explicitly labelled exact-dynamics diagnostic corrections.
- Integrity checks and diagnostic comparisons of local action responses.

Fit a learned linear transition model as a simple additional toy reference; fit its coefficients from training transitions. Report rank/conditioning of its regression design, because near-deterministic demonstration actions can make counterfactual dynamics poorly identified.

Do not inject the true coefficients into a learned baseline or use exact-model corrective labels for primary policy training.

Use an exact-dynamics reference with the same objective and action/edit bounds to separate learned-model error from optimization and horizon effects. A returned feasible correction establishes that such a correction exists; failure to find one does not certify infeasibility. If testing whether acceptance tolerances are attainable, solve a separately identified feasibility or minimum-rejoining-cost problem: minimizing the edit-penalized J alone does not establish the best achievable rejoining cost G. Obstacle avoidance makes the unrestricted problem nonconvex. A fixed-route convex corridor supports a diagnostic convex QCQP/SOCP with the stated Euclidean action/edit balls; it becomes a QP only with a separately declared polyhedral constraint formulation. Label this as a more restricted reference problem.

Known obstacle geometry may be used to reject predicted collisions if explicitly declared as common task information. Evaluate collisions along model-predicted motion, not by secretly querying the true dynamics in target generation.

For `two_routes`, inspect anchors after route commitment as well as before the fork. A generated prefix choosing a different valid route is not automatically a bad action. Preserve these cases and their rejection/continuation behavior; do not force a cross-obstacle return merely to match a reference route.


## 6. World-model implementations

Expose a common interface for initialization from a real observed history, one native-command prediction, differentiable rollout, uncertainty output where available, and state/pose decoding. Keep model-state representation separate from the observable history provided to the student.

### 6.1 Required baseline and state ensemble

**Single residual MLP.** A reasonable initial configuration is three hidden layers of width 256 with SiLU activations. Predict observation increments rather than a freely generated complete history. For Push-T, predict four position increments and an angular increment. For the toy, predict p,v increments. History shifting and insertion of issued commands are deterministic.

A target-minus-current-pusher-position feature may be computed from permitted inputs. If used, give the single model and ensemble the identical feature mapping and record it. It does not imply that the pusher reaches the target.

**Five-member bootstrap ensemble.** Use the same base architecture, independent initialization, and bootstrap sampling by whole training episode. First implement deterministic members to isolate ensemble disagreement; additionally support probabilistic output heads as a clearly named variant. For probabilistic angular outputs, use a circular likelihood or a validated wrapped-error formulation rather than an ordinary unwrapped angle loss.

The ensemble is motivated by PETS [2], but is not a reproduction of PETS' online learning algorithm.

During uncertainty evaluation, keep a member's identity fixed throughout a rollout. Do not compute uncertainty solely by repeatedly averaging members and then evolving that average state. Retain member-specific trajectories and errors.

For the primary corrective teacher, use an explicitly selected **single deterministic predictor** as the central rollout model. This may be the single MLP or a validation-selected ensemble member. Its predicted history is the synthetic student input. Other ensemble members may evaluate the same proposed commands for disagreement and a robustness filter. This avoids silently making an ensemble-average contact configuration the teacher's physical starting state.

For an ensemble robustness filter, initialize every member from the same real pre-prefix history and roll the common generated prefix through that member. Retain its own resulting history h_hat_q[m]. Compare the optimized correction and unchanged expert continuation from that same member-specific history, with the same recorded follow-through. The student's saved synthetic input remains the central predictor's history. Do not discard prefix uncertainty by restarting every member from the central history or an ensemble average.

A full ensemble-objective teacher is an optional separate ablation: define how its synthetic history and member-specific rollouts are formed, compare each member's candidate against that same member's unchanged continuation, and record the difference from the central-predictor teacher.

### 6.2 Required visual adaptations

Implement:

- **LeWM adaptation trained from scratch**, following latent prediction plus the anti-collapse regularization of [3].
- **Frozen-feature JEPA-WM adaptation**, following [4,5], in the separately labelled generic-image-pretraining group.

Both must use:

- The same original Push-T train split.
- Native absolute commands.
- **One native command per predicted time step**.
- A declared observation-history length.
- Train-only preprocessing and no future-frame input.
- Checkpoint selection based on held-out forecasting relevant to correction.

Public configurations using five-command blocks, relative actions, extra proprioceptive velocities, or different simulators are not drop-in replacements. Adapt and retrain the task-specific dynamics. Record deviations from the source recipe.

Use the reference implementation's essential representation loss rather than replacing it with a generic autoencoder and retaining the paper's name. Pin the source revision. If dependencies conflict with the original simulator, isolate simulator evaluation in a compatible worker; do not change the benchmark physics to accommodate a visual-model package.

### 6.3 Visual-model outputs needed by ReCHUNK

The primary student consumes pose history. A visual latent predictor cannot simply replace that input with latent vectors.

Train a pose readout on **real training-split encoded frames**, then separately measure:

1. Pose-readout error from encoded held-out real frames.
2. Pose-readout error from autoregressively predicted held-out latents.

Use the same pose encoding, units, and angle handling as the state model. Reconstruct the synthetic student history from predicted poses and supplied commands. Save both latent and decoded trajectories for audits.

When optimizing commands with a visual teacher, initialize its latent context from the actual permitted starting image history and retain its predicted latent prefix context through correction and follow-through. Do not reinitialize it from future expert images or a rendering of the decoded mean pose.

A jointly trained pose-supervised representation is a distinct optional variant, motivated by [6]; do not confuse it with a frozen-representation diagnostic readout.

A lightweight image decoder may be trained for visualization using training images. Its reconstruction error must be visible separately. A visually plausible decoded video is not a sufficient dynamics metric.

### 6.4 Losses and training horizon

For the state models:

- Implement one-step supervised prediction.
- Implement short autoregressive rollout training using recorded future commands and the model's own intermediate predictions.
- Compare training rollout lengths `1, 2, 4` initially.
- Allow a one-step warm-up followed by a fixed short-rollout schedule, recorded in the config.
- Differentiate through the declared rollout or explicitly document truncation. Do not silently insert true observations between predicted steps.

For visual models, preserve the chosen method's representation regularization while adding the declared short-rollout adaptation. Track embedding variance/collapse and action sensitivity.

Reasonable starting defaults for state-model pilots are batch size 256, AdamW learning rate 3e-4, a maximum of 20,000 updates, validation every 500 updates, and patience after a minimum training period. These are engineering defaults, not claims of sufficient convergence. Save learning curves and compare selected versus final checkpoints. Use measured convergence and a bounded validation procedure to choose an adequate budget.

Tune architecture/training on validation prediction, not on final policy success. Do not infer model quality from wall-clock training duration.

### 6.5 Baseline forecasts

Always include:

- Persistence: repeat the latest observed pose/state.
- Constant-velocity extrapolation where a causal velocity estimate is available.
- The learned linear model for the toy.

Where useful, include action ablation or shuffled-action diagnostics to determine whether a model genuinely predicts action-dependent changes. Use these only as diagnostic tests, never as falsely labelled physical training transitions.

Report one-step error and autoregressive error at native horizons `1, 2, 4, 8, 10, 16, 32` where episode length permits. Also include the exact `K+B+L_f` horizon for each teacher configuration. The default is 10 commands, not merely the four-command prefix.

## 7. Test local accuracy explicitly

### 7.1 Four command distributions

Use a fixed, versioned collection of cases and evaluate:

| Distribution | Construction | Purpose |
|---|---|---|
| Recorded commands | Held-out demonstration action windows | Ordinary generalization along expert behavior |
| Bounded perturbed commands | Change short action sequences around a replayable held-out history | Local counterfactual accuracy |
| Frozen-policy commands | Actual proposals from F and R, without selecting only nearby ones | Whether learned policies remain in the accurate region |
| Optimized corrections | Candidate commands returned by the frozen teacher optimizer | Whether optimization exploits model error |

The last three require real simulator execution for **evaluation only**. Exclude all resulting transitions from fitting, calibration datasets based on demonstrations, and production label acceptance.

Do not create physically inconsistent perturbed histories by changing stored positions while retaining unrelated velocity/contact history. Generate deviations by executing changed commands from a verified physical starting history.

### 7.2 Controlled perturbations

For Push-T, initially use per-command L2 perturbation magnitudes `0, 2, 5, 10, 20` in native target-coordinate units, over a short command sequence. Balance several fixed directions and include a temporally smooth correlated perturbation condition. Clip/project commands to legal actions and record the actual applied change.

For the toy, use analogous fractions of its acceleration limit, for example `0, 0.05, 0.10, 0.20` times the limit. Keep the chosen directions and physical duration shared across compared models.

These perturbations belong to evaluation. They are not an additional training dataset. Do not use the exact simulator successor of a perturbed command to teach the world model.

### 7.3 Define "near the expert" using histories and commands

Construct joint features from the normalized observable history and current command:

\[
x_t=[e(h_t),\widetilde a_t].
\]

Build a k-nearest-neighbor support index on original **training** history-command pairs. Start with k=5 and record both nearest-neighbor and k-neighbor distances. Use fixed train-only feature scaling and dimension-aware normalization.

Calibrate reference distance distributions with episode-disjoint queries: leave-one-episode-out training queries or validation queries against the training index. Do not calibrate using a window's distance to itself or its adjacent windows as though this measured generalization.

Keep histories and commands paired. A nearby history from one sample and a nearby command from an unrelated sample do not establish support for their combination.

For each case, record:

- Distance from the original history to the relevant expert history.
- Joint history-command support distance at every rollout step.
- Command deviation from the corresponding recorded command.
- World-model error at each horizon.
- Ensemble disagreement, if available.
- Whether the block moves, contact occurs, or rotation is substantial.

For simulator audits, also compute support distances along the **actual** reached history. A model can predict that a trajectory stays near the data while its true execution leaves that region.

Produce curves of error versus support distance and versus perturbation magnitude. Overlay the empirical distributions of actual F/R proposals and optimizer outputs. This is the direct test of the local-accuracy hypothesis.

### 7.4 Metrics in physical units

For Push-T, report separate errors for:

- Pusher position in native coordinate units.
- Block position in native coordinate units.
- Wrapped block angle in degrees.
- Complete observable history, in the declared normalized metric.
- Contact timing or missed/spurious predicted contact where a model-based contact diagnostic is implemented.

For the toy, report position, velocity, and collision/minimum-clearance errors.

Stratify at least into stationary or nearly stationary, free motion, contact onset, sustained contact, and significant rotation, where relevant. Derive evaluation strata using recorded or simulated diagnostic information, not extra training inputs.

Aggregate per episode and per physical case. Include median, 90th/95th percentile, and worst-case examples, not only a global mean over mostly static frames.

### 7.5 Uncertainty

Calibrate empirical relationships between ensemble spread and actual forecast error on validation demonstrations, then evaluate them on untouched test demonstrations and counterfactual audit cases.

Calibrate the error of the **central predictor actually used to generate labels**. Calibration of an ensemble mean is a separate result and must not be substituted for calibration of a selected member. Include uncertainty accumulated through the generated prefix, correction, and follow-through; label any diagnostic conditioned on a common central history separately.

Show reliability/coverage and error-versus-disagreement plots by horizon and contact stratum. Agreement between models is not a certificate: all members can share the same extrapolation error. Do not describe these empirical filters as distribution-free confidence bounds or guaranteed safe regions.

## 8. Fresh flow matching and generated-cache revision

### 8.1 Common backbone and source construction

Use a conditional temporal 1D U-Net or comparably compact temporal model that predicts all H action positions jointly. The state-history input, time conditioning, and backbone width must match between F and R. A practical initial U-Net has widths 128, 256, 512; keep this configurable.

At a decision time, let Z contain the H−K commands retained from the preceding chunk. Shift them to source positions `0:H-K` and pad the remaining K positions. Let m identify valid source commands.

With normalized commands, Gaussian noise epsilon, and default source-noise scale `sigma_c=0.1`:

\[
Y_0=m\odot(Z+\sigma_c\epsilon)+(1-m)\odot\epsilon.
\]

An empty cache has m=0 and therefore uses a fresh Gaussian source.

For target chunk C and computational time tau sampled uniformly from [0,1]:

\[
Y_\tau=(1-\tau)Y_0+\tau C,\qquad
\mathcal L_{\rm FM}
=\mathbb E\|v_\theta(\tau,Y_\tau\mid h,Z,m)-(C-Y_0)\|^2.
\]

At inference, integrate dY/dtau=v_theta from 0 to 1, initially with M Euler steps. Computational flow time is not environment time.

The network receives Z and m as conditioning as well as using them in the initial source. Every retained command is editable. Do not substitute frozen inpainting, copying, deterministic residual prediction, or post-generation blending for this action-to-action flow.

F uses an empty cache throughout. Preserve the same backbone scale; report any adapter/parameter-count differences.

### 8.2 Command emission and cache update

Define one action projection rule in physical command coordinates. Apply it to the emitted chunk consistently for simulation, teacher prediction, cache retention, and support checks.

Given a sampled chunk `C_t`:

1. Execute `C_t[0:K]`, one native command at a time.
2. Update the observed history using actual observations and issued commands.
3. Retain exactly `C_t[K:H]` as the next cache.
4. At the next call, revise all H future positions.

Reset the cache only at real episode initialization in deployment. Evaluation disturbances may change the commands actually issued; save those in history while retaining the planned unexecuted suffix. This deliberately tests whether revision handles a plan whose early execution was perturbed.

### 8.3 Generated-cache training

First train a fresh policy warm start. Then train R with caches generated by a lagged, detached copy/EMA of the policy.

Within a recorded training episode:

\[
C_t^\pi\sim\pi(\cdot\mid h_t^E,Z_t),\qquad
(h_{t+K}^E,C_t^\pi[K:H],C_{t+K}^E)
\]

is the next supervised example.

The next observed history and target remain recorded expert quantities. Generated commands are not executed during this training. Do not replace the history's previous expert command with a generated command while leaving the expert observations unchanged.

### 8.4 Avoid a short-cache training mismatch

Generate cache chains along **whole recorded episodes**, resetting only at their starts, or use a sufficiently long burn-in before sampling supervised windows. Every cache carries producer-checkpoint and episode/time provenance.

Do not train only three-decision chains that always start with an empty cache and then deploy a continuously recurrent cache for an entire episode without explicitly studying that mismatch.

A practical implementation may precompute detached cache banks using a lagged EMA producer, refresh them at declared checkpoints, and sample supervised decisions from those banks. Generate banks without simulator access. Preserve natural cache ages and the frequency of episode-start empty caches. Optional cache dropout must be a declared ablation, not a hidden remedy.

Count every supervised decision toward the training budget. Equal numbers of optimizer updates are not equivalent when one update supervises several decision boundaries.

Define one common original supervised-anchor population and sampling distribution for each matched comparison. The simplest default uses valid decision boundaries t=0,K,2K,... within each episode for all methods. F, R, and the original-example portions of F+C/R+C must use the same anchor IDs/distribution. Do not call budgets fully matched if a fresh loader samples every native timestamp while its paired reviser sees only one decision phase.

### 8.5 Warm start, baseline teacher, and student initialization

Use the following reproducible structure:

1. Train one shared fresh warm-start checkpoint W0 for each paired training seed.
2. From W0, train F and R for the same additional supervised-target budget.
3. Freeze a completed R as the proposal generator pi_base for a teacher experiment.
4. Construct one fixed synthetic-label dataset with that generator and chosen world model.
5. Train F+C and R+C from the same W0, with the same post-W0 target budget as F and R.

For an initial engineering pilot, 10,000 warm-start updates and 40,000 post-warm-start updates at a fixed batch size are reasonable starting values. Log exact supervised-target counts; validate that baselines have reached a useful training regime. Allow a bounded budget adjustment if learning curves show ongoing improvement, then give all matched variants the same updated budget.

If a fine-tuning alternative starts augmented students from completed F/R, provide equally extended unaugmented F/R controls. Do not give R+C extra optimization time and compare it with an earlier R checkpoint.

Cache producers for student original-data training can refresh as the student evolves. The teacher proposal generator and the accepted synthetic dataset remain frozen for the corresponding comparison.

### 8.6 External Diffusion Policy control

Implement or adapt a temporal U-Net Diffusion Policy using the same causal observation history, action normalization, H, K, and original training episodes.

Use a documented diffusion objective/schedule and an efficient sampler such as DDIM. Count actual network evaluations. Evaluate matched inference budgets, while also including an adequately sampled reference point if low evaluation counts substantially handicap the diffusion sampler.

Verify that this implementation's H means H future commands beginning at t. Do not copy a reference codebase's observation-horizon offset without inspecting action slices.

No pretrained task-policy checkpoint is permitted.


## 9. Offline corrective-target teacher

Implement the complete method before adding optional variants. The dynamics model, proposal policy, and reference trajectory are frozen during target construction.

### 9.1 Generate a coherent synthetic input

For a training episode and valid recorded decision time t:

1. Obtain its recorded history `h_t^E` and generated-cache-training cache `Z_t`.
2. Sample one full chunk from the frozen, completed baseline reviser:
   \[
   C_t^\pi\sim\pi_{\rm base}(\cdot\mid h_t^E,Z_t).
   \]
3. Apply the common action projection to that chunk.
4. Let `q=t+K`.
5. Roll the chosen central world model forward under `C_t^\pi[0:K]`:
   \[
   \hat h_q=\widehat T_K(h_t^E,C_t^\pi[0:K]).
   \]
6. Retain `Z_q=C_t^\pi[K:H]` from **the same sampled chunk**.

Do not resample the suffix, replace it with an expert suffix, or use actual simulator observations to construct h_hat_q.

Training candidates must be based on naturally sampled baseline proposals. Do not interpolate them toward expert actions until they pass filters and then call them the policy's natural output. Controlled perturbations have a separate diagnostic role.

Before production label generation, regenerate the recorded-episode source-cache chains with the **frozen completed pi_base checkpoint**. Save the producer, normalization, and sampling hashes. Do not reuse stale baseline-training banks or evolving student banks. Verified demonstration audits use this same frozen-cache construction; development-rollout audits use the actual retained cache from that rollout.

Save enough provenance to reconstruct the exact sampled chunk, predicted history, retained cache, and source reference.

### 9.2 Optimize B corrective commands

Start from the fixed synthetic history h_hat_q. Initialize:

\[
U_0=(a_q^E,\ldots,a_{q+B-1}^E).
\]

Optimize `U=(u_0,...,u_{B-1})` for `1≤B≤K`. After predicting its B transitions, predict L_f further transitions under the fixed recorded commands beginning at `a^E_{q+B}`.

Use a transparent objective:

\[
J(U)=d_h(\hat h_{q+B}(U),h^E_{q+B})^2
+\lambda_f\frac{1}{L_f}\sum_{\ell=1}^{L_f}
 d_o(\hat o_{q+B+\ell}(U),o^E_{q+B+\ell})^2
+\lambda_u\frac{1}{B}\sum_{r=0}^{B-1}
 \|\widetilde u_r-\widetilde a^E_{q+r}\|^2.
\]

When L_f=0, define the follow-through term as zero. Define d_h and d_o as RMS distances in fixed, normalized, valid observable coordinates, including sine/cosine orientation. Document any separate observation/history-command weights. Report all component costs separately in normalized and relevant physical units.

The averaging over B and L_f keeps weight interpretation comparable across horizons. Save the corresponding unaveraged sums as well.

Requirements:

- Match **history**, not only the current pusher/block position.
- The terminal history includes the actual optimized previous command u[B−1].
- Do not fix the last corrective command to the expert value. Use the stated edit penalty and constraints.
- Keep the model, initial synthetic history, reference, and recorded follow-through fixed.
- Freeze model parameters while retaining gradients through the model's inputs. Do not wrap correction rollouts in `torch.no_grad()` for gradient optimization.
- Do not minimize only command difference or call a terminal-pose intersection successful rejoining.
- Do not change reference time/route during optimization without a separately named method variant.

When B<L, some terminal-history entries precede or coincide with the correction's starting observation and cannot be changed by U. Calculate and report that fixed contribution. A large irreducible history residual is not automatically an optimizer bug.

Even B≥L need not make full-history matching reachable. The oldest observation in the terminal history is only B−L+1 transitions after the correction starts. In the inertial toy, L=2 and B=2 require matching both position and velocity after the first corrective step. Since p_next=p_current+dt*v_next, an initial position offset generally prevents that exact one-step match. Treat short-B/long-L settings as feasibility-stress ablations. Use the exact-dynamics reference and, where available, a constrained reachability/residual calculation to distinguish insufficient control authority from learned-model error.

### 9.3 Legal commands and a consistent edit constraint

The primary edit constraint is **per-command Euclidean distance in native action units**:

\[
\|u_r-a^E_{q+r}\|_2\le r_u,\qquad u_r\in\mathcal A.
\]

Implement a single shared feasibility/projection module used by optimization, acceptance, and diagnostics. Ensure the intersection of the action bounds and edit balls is respected.

Initial Push-T development radii: `r_u in {5,10,20}` native target units. Initial toy radii: fractions `{0.10,0.25,0.50}` of its acceleration limit. These are bounded candidate settings, not a promise of feasibility.

A prior implementation allowed ±20 in each coordinate while accepting only L2 edits ≤25. The point (20,20) then violated acceptance despite being allowed by the optimizer. This inconsistency must be impossible in the new code.

Compare the optimized candidate with the unchanged expert commands **from the same h_hat_q**, using the same model and follow-through. Do not compare against the expert's true trajectory initialized at h_q^E; that would confound initial conditions.

### 9.4 Two action optimizers

Implement:

- Projected gradient optimization, initially Adam, with a recorded step size/budget and a few controlled restarts.
- CEM, a sampling-based optimizer, with recorded population, elite fraction, iterations, initial variance, and RNG state.

Suggested pilot scales are 80 gradient updates with three initializations, and CEM population 128 for 15 iterations; adjust batches to hardware without changing the intended candidate budget. Include the unchanged expert sequence as a candidate. Save the best feasible finite candidate and evaluate the final returned sequence explicitly.

For both:

- Optimize the identical objective and feasible set.
- Save cost traces, gradient norms when relevant, clipping/projection frequency, and selected intermediate action sequences.
- Count actual world-model transitions, forward/backward work, wall time, and peak memory.
- Include at least one approximately matched-compute comparison; otherwise identify the compute difference instead of calling the optimization budgets equal.
- Use identical fixed predictor behavior during optimization. Evaluation mode must disable stochastic dropout where that is not explicitly part of a sampled objective.
- Avoid resampling uncertainty particles between nearby candidate evaluations unless common-random-number handling is specified.
- Do not use real simulator evaluations inside either optimizer.

For the toy, run the same procedure with the exact-dynamics diagnostic model to separate learned-model errors from solver/horizon limitations. These solutions are never production training labels.

### 9.5 Acceptance: model/data quantities only

Retain a candidate only if it satisfies the configured criteria:

1. Finite, valid predictions and commands.
2. Legal actions and the exact same edit constraint used during optimization.
3. Joint history-command support along **all** queried stages: old generated prefix, correction, and follow-through.
4. Acceptable predicted terminal-history residual.
5. Acceptable predicted follow-through residual.
6. Meaningful predicted rejoining improvement over the unchanged expert continuation.
7. An empirical uncertainty/disagreement rule if the selected teacher uses one.
8. Any declared task-geometry feasibility rule, evaluated from predictions.

Define rejoining cost G(U) as the terminal-plus-follow-through part of J(U), excluding the edit penalty. Report:

\[
\Delta_{\rm pred}=G(U_0)-G(U^\dagger),\qquad
r_{\rm pred}=\frac{\Delta_{\rm pred}}{\max(G(U_0),\epsilon)}.
\]

Require an absolute improvement floor as well as a relative improvement rule. When the unchanged continuation is already within a declared negligible-error region, label the example `already_adequate`; do not count an unstable percentage ratio as useful correction.

Use a small, declared validation calibration procedure. For example, examine support quantiles 95% and 99%, and relative improvement thresholds 5% and 10%, while choosing physical endpoint/follow-through tolerances based on the task scale and validation diagnostics. Save the exact resulting numerical values in `teacher_calibration.json` before the physical audit.

Do not set tolerances solely proportional to a model's prediction error: a worse model must not automatically receive looser acceptance. Report how endpoint tolerances translate into native position and angular errors. Do not silently reuse an old normalized threshold under a different normalization.

Treat support and uncertainty as empirical evidence, not guarantees. Record every criterion's value and signed margin for every attempt. Rejection reasons can overlap; provide both overlapping counts and a sequential acceptance funnel.

Acceptance evaluates the frozen generated-prefix trajectory and the **final returned** correction/follow-through trajectory. Log unsupported optimizer trial trajectories separately. Requiring every intermediate gradient/CEM trial to remain supported is a different constrained-search variant and must not be introduced silently.

**Never relax thresholds automatically until a requested number of labels is obtained.** A revised calibration is a new versioned experiment with its own rationale and retained earlier results.

### 9.6 Assemble the target without shifting errors

For an accepted correction:

\[
C_q^{\rm corr}
=\operatorname{concat}(U^\dagger,\ a^E_{q+B:q+H}).
\]

It contains exactly H commands. The optimized commands occupy positions `0:B`; the expert tail begins at real time q+B.

Example with t=20, K=4, B=4, H=16:

- Old prefix executes commands at times 20–23.
- The new decision time is q=24.
- The predicted history is h_hat_24.
- The retained old suffix covers planned times 24–35.
- Corrective commands cover times 24–27.
- The copied expert tail covers times 28–39.
- The first follow-through command is aE_28 and produces predicted observation o_hat_29.

Check that recorded data exist for the complete target and all follow-through observations. Do not pad missing future expert commands to create a supposedly valid corrective example.

### 9.7 Candidate sampling, coverage, and storage

Begin with a bounded production pilot, for example 1,024 Push-T candidates and 512 toy candidates, sampled across training episodes and declared motion strata. Record natural candidate frequencies and any stratified sampling weights.

After choosing one teacher configuration, allow a larger fixed candidate budget (for example at most 10,000 initial attempts) without generating additional physical data. Increasing the number of model-generated proposals is permitted; increasing the number of original environment trajectories is not.

Save all attempts as metadata and retain complete trajectories for the diagnostic cohort. Accepted training examples must contain:

- Dataset/split/episode IDs; t, q, H, K, B, L, L_f.
- Reference history and reference action window.
- Frozen proposal and world-model checkpoint hashes.
- Generated full chunk, actual modeled prefix, and retained suffix.
- Predicted synthetic history and corrective target.
- Initial/final corrective commands.
- Objective components, support distances, uncertainty statistics, and feasibility margins.
- Acceptance decision and all reasons.
- Solver settings, random seeds, and timing.
- Whether the block/reference moves or rotates, and the declared stratum.

Report unique accepted anchors, source episodes, generated proposal diversity, effective reuse frequency, moving-contact coverage, and accepted-label count. Repeatedly sampling a few easy stationary states does not establish coverage of useful corrections.

For zero accepted labels, write a valid empty dataset manifest with its rejection report. Do not silently substitute expert targets and label the resulting run F+C or R+C.

## 10. Physical audits and reproducible branches

### 10.1 Select the audit cohort before filtering

Create fixed development audit cases independently of teacher acceptance. A practical initial size is 64–96 cases per environment, stratified by relevant motion/contact phase and drawn from validation data or independent development rollouts.

For every numerically valid proposed correction in that cohort, execute the same paired branches even if a model-based acceptance criterion rejects it. If optimization is skipped or returns no valid candidate, still audit the prefix and unchanged continuation, and record the missing candidate explicitly.

Do not simulate every bulk production-label attempt. A preselected cohort is sufficient. Its membership must not depend on which corrections appear successful.

Freeze the starting history, reference, proposal chunk, optimized commands, and acceptance outcome before the simulator branches. The physical audit cannot rewrite the synthetic input or acceptance decision.

### 10.2 Verify the actual starting physical history

For the toy, full-state snapshots can be exact if they include state, step counters, history, cache, and RNG. Verify restoration with an identical continuation.

For Push-T, five logged pose coordinates are not a complete physical snapshot. Restoring them while silently zeroing velocity or discarding contact-solver state does not recreate an expert history.

Prefer replaying identical initial resets and the full sequence of commands actually executed into independent simulator instances. Check:

- Pose and diagnostic linear/angular velocities at the branch point.
- Identical observations/history and command records.
- Identical outcomes under a fixed short probe continuation.
- Stable results with rendering enabled versus disabled.

A Pymunk copy or pickle is not automatically sufficient; collision-cache state can matter. Only claim exact branching after a continuation-equivalence check at declared numerical tolerances.

Run equivalence probes in disposable replay instances, then reconstruct the original branch point before executing the actual alternatives. A probe must not advance the state used for the comparison.

### 10.3 Two explicitly distinguished audit sources

**A. Verified demonstration replay.** Attempt to reproduce held-out recorded trajectories using the pinned original environment and action history. Check recorded versus reconstructed poses at all required anchor times. Do not assume an episode ID equals its original reset seed.

If replay is accurate enough, use the recorded history/reference at the anchor and audit the generated prefix and correction from the reproduced physical state.

**B. Reproducible development rollout.** If exact demonstration reconstruction is unavailable, run a frozen baseline from a fully specified fresh reset and retain its actual history and cache. Choose a nearby validation demonstration reference using the **pre-prefix observed history only**, then freeze the alignment and target times. All branches begin from that same verified development history.

Label B as a separate diagnostic of the teacher on nearby policy states. It is not exact replay of a recorded demonstration and must not be pooled silently with A.

Select references without looking at the realized post-prefix or post-correction outcome. No development rollout becomes training data. If no suitably close reference exists, record that case as outside the declared local audit domain rather than selecting a favorable later state.

In audit source B, keep physical and demonstration clocks separate: if the physical anchor is at s and the chosen demonstration anchor is r, predict the prefix from the actual development history h_dev[s], not hE[r]. The next physical decision is s+K and the reference decision is r+K. Initialize U from aE[r+K:r+K+B], target hE[r+K+B], and begin recorded follow-through and the copied tail at aE[r+K+B]. Save both clocks; never assume r=s.

### 10.4 Paired branches

From the identical verified pre-prefix state/history:

1. Execute the fixed generated prefix of K commands.
2. From the resulting state, branch into:
   - The unchanged expert commands for B steps, then the same recorded follow-through.
   - The learned-model corrective commands for B steps, then that same follow-through.
   - On the toy, the separate exact-dynamics reference correction.

The learned correction is optimized from the predicted starting history, exactly as in offline label generation. Do not replace h_hat_q with the true post-prefix history before optimizing the primary correction.

Optional diagnostic branches may isolate that prediction error by supplying the true history to the frozen learned model. Label these as privileged evaluation diagnostics and never use their actions as training targets.

Define early termination explicitly. Record whether a prefix or branch terminates before the planned audit horizon, its reason, and the commands actually executed. Do not continue through a toy collision or workspace failure as though the task remained valid. For early success, either use a declared fixed-horizon diagnostic mode common to all branches or mark later physical-history measurements unavailable. Held terminal video frames are display only, not measured future observations. Preserve early-termination cases in denominators and report their statuses; continuous paired-improvement plots must state how many cases have comparable measured endpoints.

### 10.5 Audit measurements

Measure:

- Prefix-prediction error.
- Actual and predicted terminal-history error for each branch.
- Actual and predicted follow-through error.
- Actual task progress, block overlap where relevant, minimum clearance/collision for the toy.
- Predicted versus actual improvement.
- Fraction of accepted corrections that actually improve the continuation.
- Fraction of rejected corrections that actually improve it.
- Model optimism: large predicted improvement with little improvement or deterioration in simulation.
- Candidate feasibility and cases where the exact-dynamics reference finds no meaningful improvement, distinguishing certified bounds, demonstrated feasible solutions, and unresolved solver failures.
- Error/support/uncertainty relationships by phase.

Measure physical improvement with the same observable metric as prediction wherever possible, plus native task metrics. Do not infer successful recovery from low predicted loss alone.

### 10.6 Interpretation and continuation

These audits determine whether a teacher merits expensive confirmation runs; they do not select individual training labels.

- Integrity failures invalidate the affected comparisons and must be fixed.
- Poor prediction or low acceptance must still produce videos, tables, and a diagnosis.
- With zero accepted examples, F+C/R+C training is unavailable for that configuration; F/R and the rest of the repository still run.
- With very few accepted examples, allow a bounded diagnostic student run and clearly report repetition/coverage. Do not turn it into the main confirmatory claim.
- A teacher that fails the physical audit may still receive a clearly labelled exploratory student test, but its negative audit cannot be omitted.

Do not keep changing thresholds, data, horizons, or model families indefinitely until the method wins. Preserve the bounded search and all its results.


## 11. Train and compare corrective students

### 11.1 Primary mixture

Train F+C and R+C on a mixture of original expert targets and accepted synthetic targets. Start with **75% original / 25% synthetic supervised decisions**, then optionally compare synthetic fractions 0.10, 0.25, and 0.50 for the selected teacher.

This is an experimental default, not a property of the method. Sample the same synthetic example IDs and target chunks for both augmented policies. Match original-example IDs where practical as well.

For original examples, R+C uses the generated-cache protocol with a versioned student/EMA cache producer. For synthetic examples, it uses the stored h_hat_q and Z_q. Do not pretend that independent synthetic triples form a physically realized long rollout.

F+C receives the same h_hat_q and target but an empty cache. Both receive the same causal preceding-command information.

Do not update the teacher or regenerate labels in response to student evaluation results within a fixed comparison. An iterative teacher/student variant is outside the primary study.

### 11.2 Essential contrasts

Report:

- `R+C minus R`: contribution of corrective supervision to revision.
- `F+C minus F`: contribution of the same supervision to fresh generation.
- `R+C minus F+C`: contribution of previous-chunk revision with the same corrective supervision.
- `R minus F`: contribution of revision before correction.
- Relevant comparisons with the matched-input Diffusion Policy control.

Improvement over F alone does not isolate the value of retaining a previous chunk.

### 11.3 Small, informative ablations

The first control below is required for one selected teacher/configuration if making a claim about the benefit of **optimizing** corrective labels. The remaining ablations are targeted follow-ups after the main components are credible:

1. **Predicted history with unchanged expert target:** on the exact accepted cohort used by R+C, train a matched reviser using the same saved synthetic histories/caches but the unchanged expert target aE[q:q+H]. Match initialization, mixture, anchor IDs, target budget, and inference budget. This distinguishes optimized corrections from synthetic-history augmentation alone; it need not be repeated in every sweep.
2. **No follow-through term:** retain terminal-history matching and edit constraints.
3. **Terminal current observation only:** omit older history entries from the teacher endpoint objective.
4. **No ensemble disagreement filter:** retain the other constraints/support checks.
5. **Native, absent, or stale cache at evaluation:** diagnose whether the trained reviser actually uses the cache. Absence ablation is not a replacement for training F.
6. **Longer generated-cache training chains versus short reset chains:** only if the implementation retains a short-chain option.

Match example sets where possible. If an ablation changes acceptance, report both its full accepted set and a matched-intersection comparison when informative.

Do not add every ablation to a large factorial sweep.

### 11.4 Check whether the student learned the useful correction

On a held-out synthetic-example set constructed from validation episodes (and later the untouched test episodes), evaluate the student's **sampled command outputs**, not only its flow-matching training loss.

For each fixed teacher example, keep the cache and sampling noise fixed and compare the first B student commands when conditioned on:

1. The teacher's predicted history h_hat_q.
2. The actual history h_q reached in the independent physical audit, where available.

Report command discrepancy from U_dagger, predicted and actual rejoining where evaluated, and the change caused by the input-history prediction error. The actual-history case is evaluation-only. Do not replace stored training histories with those simulator observations.

Include representative clips showing teacher correction, student execution, and unchanged continuation. This separates a useful teacher that the student fails to imitate from a teacher whose commands were never physically useful.

## 12. Policy evaluation conditions

### 12.1 Nominal episodes

Use fixed manifests of independent development and final simulator initializations. All policies in a comparison use the same environment revision, initial conditions, action limits, H, K, M, episode horizon, and scoring rule.

For Push-T, record the native task success criterion, peak overlap score, terminal overlap score, time/commands to success, and failure type. A rollout timeout or invalid action is a failure with an explicit record, not a missing row.

For the toy, record collision-free goal success, time to success, minimum obstacle clearance, final position/velocity error, and route consistency.

Record action discontinuity, plan changes between calls, and inference latency as secondary metrics. Smooth commands are not sufficient evidence of better task performance.

### 12.2 Inference budget

Evaluate M in `{2,4,8}`, with one optional higher-budget reference if necessary to demonstrate that the fresh baseline is functional.

Distinguish:

- **Inference-only curves:** the same trained checkpoint evaluated at different M.
- **Matched-budget training:** R's cache generation and the frozen teacher proposal generation use the M being evaluated.

The latter is needed for a strong comparison in a deliberately low-budget condition. Changing M only at test time may change the cache distribution. Do not hide this distinction.

For diffusion sampling, count actual denoiser calls rather than an ambiguous "step" variable. Measure latency on the same device, with synchronized timing, fixed batch size, warm-up, and rendering excluded.

### 12.3 Execution horizon

Sweep K at fixed H. Train policies and cache generators with the corresponding K for confirmed comparisons. Do not simply deploy a K=4-trained reviser at K=8 and claim that it was trained for long open-loop execution.

Use the same physical command rate. A larger K reduces feedback frequency; it does not change the action semantics.

### 12.4 Disturbance recovery

Use modest evaluation-only command perturbations. Start with a pulse lasting **four native commands**, independent of K. Suggested Push-T magnitudes are 0, 5, 10, and 20 native coordinate units; the initial confirmatory disturbance can use magnitude 10.

Choose directions and seeds in advance. Log the actual post-clipping command perturbation. Do not choose a different direction for each policy to make one fail.

Trigger disturbances using a declared physical-event rule, such as the first valid contact onset after a short initial interval. Include separate diagnostic strata for contact onset, sustained pushing, and rotation where feasible. The trigger may use simulator diagnostic information but must not feed privileged information to the policies.

For each model/seed, run matched nominal and disturbed rollouts with identical initializations and policy random streams up to the disturbance.

Detect contact triggers from completed native steps and begin the pulse with the next native command. Do not perturb a command retroactively using contact information observed after it. The four-command pulse continues across policy-call boundaries when K<4, without adding extra policy calls or observations beyond the declared schedule.

Define the initial recovery metric as time from pulse end to task success, retaining timeout/failure indicators and the remaining episode budget. Do not average only successful recovery times and discard failures. If reporting survival/censoring statistics, distinguish absorbing failures from administrative timeouts and state the assumptions. Any trajectory-recovery metric must define its reference, tolerance, dwell time, and censoring rule in advance; regaining negligible pre-pulse overlap is not sufficient.

Report:

- Number and fraction of episodes actually exposed.
- Full-episode success over all predefined initializations.
- Post-disturbance progress and recovery time on exposed episodes.
- Comparisons conditional on shared exposure, explicitly labelled when applicable.
- Cases that completed before the trigger, never reached it, or timed out.

Do not count an episode that already succeeded before a scheduled disturbance as evidence of recovery. Do not use peak score achieved before the pulse as the primary recovery metric. Different policies can reach contact at different times; event-triggered robustness is a declared deployment-style test, while identical-state causal comparisons come from the paired teacher audit.

Keep friction, mass, controller gains, and observation availability fixed in this batch. Changing unseen physics would introduce a different world-model generalization question.

### 12.5 Two-route toy

Define route commitment geometrically within the obstacle-passing region. Count a change of committed side only while the robot is still passing the obstacle; crossing y=0 near the final goal is not automatically a route switch.

Report both success and route switching. Do not reward staying with a bad plan when switching is needed to avoid collision.

If advantages appear only through different sampling randomness, add a controlled fresh-policy temporal-noise comparison. Do not give only the fresh baseline pathological independent mode resampling, or remove its state/velocity/goal information.

## 13. A bounded experiment schedule

Generate an experiment manifest before launching runs. It must list concrete configurations, dependencies, seeds, intended metrics, and statuses. Avoid a Cartesian product over every table below.

### Stage 0 — Integrity and a tiny end-to-end run

Implement dataset loading, toy generation, histories, model/policy interfaces, correction optimization, auditing, rendering, and report generation.

Run a tiny end-to-end toy workflow to prove that artifacts connect correctly. If its learned teacher yields no accepted labels, verify student-loader/training plumbing using a clearly marked test fixture that is excluded from every scientific result. Do not invent an accepted scientific dataset.

Run Push-T data and environment/replay checks before interpreting any forecast.

### Stage 1 — World models first

All development choices in Stages 1–3 use validation demonstrations and the separate development simulator manifest. Do not open the held-out demonstration test split or final simulator manifest to choose checkpoints, calibrate filters, construct galleries used for tuning, or select configurations. Final test reports are generated only after the corresponding configuration is frozen.

Record which choices used aggregate simulator development outcomes. This is simulator-assisted experimental selection with fixed offline fitting data; it is not a claim that no environment feedback informed development. These outcomes must never become fitting transitions, individual training-label acceptance decisions, or corrective targets.

On the full shared training split:

- Fit the single state MLP, five-member state ensemble, and scratch LeWM adaptation.
- Implement and provide a runnable secondary frozen-feature JEPA configuration; run it as separately labelled when that pretraining comparison is enabled.
- Evaluate recorded-command forecasts and simple reference forecasts.
- Produce fixed-example videos at early, intermediate, and selected training checkpoints.
- Run the bounded local-perturbation diagnostics.
- Train the baseline policies sufficiently to evaluate natural F/R proposals; baseline training does not wait for teacher acceptance.

World-model pilot sweeps:

| Axis | Initial settings |
|---|---|
| Observed history L | 2, 4, 8 for state models; match comparison context |
| Training rollout length | 1, 2, 4 |
| Dataset size | 40, 90, full train subset for selected state models |
| Evaluation rollout horizon | 1, 2, 4, 8, 10, 16, 32 and K+B+L_f |
| Counterfactual command magnitude | The fixed local perturbation levels above |

Start from one shared default and change one axis at a time. Do not train every model on every combination. For example, use the single MLP to screen history/loss choices, then compare model families under a common chosen interface.

Select the primary strict-data teacher using held-out forecast quality at the relevant horizons, moving-contact accuracy, and the subsequent bounded development audit. A generic-pretrained teacher remains a separate result group.

### Stage 2 — Corrective-label diagnostics

Use frozen baseline proposals and a fixed candidate/audit manifest.

Initial teacher setting: `H=16, K=B=4, L=2, L_f=2`.

Compare:

- Gradient optimization versus CEM.
- Two or three declared edit radii.
- B=K versus B=K/2.
- Follow-through lengths 0, 2, and 4 for a small selected subset.

Limit the first teacher configuration search to at most **eight named configurations per environment**. Select combinations that answer distinct questions rather than exhaust every pairing. Reuse the same proposal chunks when H/K/L permit, so optimizer and filter differences are interpretable.

Freeze each candidate configuration's calibrated acceptance rules before its development physical audit, and produce the label report **including rejected cases**. Use the bounded development results to choose the teacher for the initial policy comparison. These audit estimates are independent of individual label filtering but are not independent of configuration selection.

### Stage 3 — Four-way policy pilots

Run F, R, and the matched Diffusion Policy control under the primary setting. Run F+C and R+C when a valid accepted dataset exists. If it is empty, retain explicit unavailable rows with reason `no_accepted_labels`. If coverage is very small, permit a bounded run labelled `low_coverage_exploratory`; do not promote it automatically to confirmation. Complete the report and remaining implementation regardless.

Pilot the horizon axes using one change at a time:

| Configuration family | Settings |
|---|---|
| Chunk length | (H,K) = (8,4), (16,4), (32,4) |
| Execution length | (H,K) = (16,2), (16,4), (16,8) |
| Correction length | B in {K/2,K}, only valid integers with B≤K |
| Inference evaluations | M in {2,4,8} |
| Synthetic fraction | 0.10, 0.25, 0.50 for one selected teacher |

Regenerate teacher examples when required by changed H/K/L/B semantics. A longer H does not merely rename a shorter target. K=H, invalid B>K, cross-episode windows, and incompatible caches must be rejected by configuration validation.

Most axis sweeps can first use component diagnostics and a single policy pilot. Promote only a small set of configurations to full confirmation.

### Stage 4 — Confirmation

After the model, teacher, calibration procedure, and policy configurations are frozen, evaluate recorded-command forecasts on the untouched demonstration test episodes and run a separate, predeclared final counterfactual audit cohort (for example 64–96 new physical cases). Use shared paired cases across selected methods. Do not use final forecast/audit results to revise model or acceptance choices. Keep this final teacher audit distinct from final full-policy rollouts.

Use at least **three independent pipeline/training seeds** for the selected teacher and policy configurations, with 100 paired final environment initializations per method when affordable; 50 is acceptable for a declared first confirmation budget. Do not compensate for one training seed by calling 300 test episodes three independent experiments.

Prefer these prespecified confirmation conditions:

1. Nominal reference: H=16, K=4, M=8.
2. Low-inference-budget condition: H=16, K=4, M=2, with matching cache/teacher generation.
3. If pilot resources and teacher fidelity justify it, longer execution: H=16, K=8, M=4.

Show nominal and the predefined mild-disturbance condition for each chosen configuration. State before final evaluation which contrast and condition are primary. A sensible primary algorithmic contrast is R+C versus F+C; retain R+C versus R and F+C versus F to interpret it.

Within each pipeline seed, F+C and R+C share the same teacher, labels, and warm start. Across pipeline seeds, refit the selected world model and proposal baseline if claiming whole-pipeline variability. If a fixed teacher is reused across student seeds to reduce cost, label those intervals as conditional on that teacher.

Do not use final test results to choose the winning horizon, disturbance magnitude, model, or acceptance threshold.

### Stage 5 — Compact follow-up ablations

Only after the main comparison is complete, run the few ablations needed to explain the observed result. Stop optional expansion when the main uncertainty is resolved.

If the method is worse, preserve the result and identify whether the evidence points to prediction, feasibility, optimization, acceptance, coverage, distillation, or cache use. Do not turn every negative result into a new unbounded parameter search.

## 14. Required visual deliverables

### 14.1 Artifact formats

Produce:

- Full MP4 videos for representative episodes and paired audits.
- Short GIF previews for key examples.
- PNG/PDF summary figures suitable for export.
- A self-contained static HTML report with local relative links and video controls.
- Machine-readable per-case metrics (JSON/JSONL/CSV or Parquet), linked to video filenames and case IDs.

No external dashboard account or server should be necessary to review results. A report must be useful even when some experiments have failed or not run.

Use consistent colors, visible legends, physical units, and readable font sizes. Every clip must identify environment, model, seed, case ID, physical command index, H/K/B where relevant, and whether it shows prediction, real execution, or an exact-dynamics diagnostic.

### 14.2 Dataset and replay views

During development, show a montage of training and validation trajectories covering motion/contact/route diversity. Include test trajectories only in final reporting after configurations are frozen. Structural checks of test schema and split disjointness are permitted earlier; test-value plots and performance reports are not. Include a clear action marker distinct from the actual robot/pusher position.

For replay verification, show recorded and reconstructed trajectories at matching times, with pose discrepancy traces. If reconstruction is approximate, label it visibly.

### 14.3 Forecast views

For each fixed example:

- Real execution under the chosen commands.
- World-model forecast under the **same commands**.
- An overlay of actual and predicted poses.
- Position/angle or velocity error curves.
- Support distance and ensemble spread where available.

Keep the camera fixed and use the same cases for model/hyperparameter comparisons. Show true initial context frames separately from predicted future frames.

For visual models, include three panels: true frames, encoded-and-decoded true frames, and decoded autoregressive predictions. This separates decoder quality from dynamics quality.

For state models, render the predicted pose directly; do not use an image decoder merely to make the video more elaborate.

### 14.4 Optimization views

Animate selected optimization iterations while the physical initial state remains fixed. Show:

- Candidate corrective commands.
- Their predicted state trajectories.
- Expert reference and terminal target history.
- Objective components and command-edit bounds.
- Best-so-far candidate and active/rejected constraints.

Label optimizer iteration or computational time clearly. Do not make it appear that the physical system executes each candidate during optimization.

### 14.5 Label-construction timeline

Provide a compact view explaining, for one real example:

1. Old generated chunk.
2. First K commands whose consequences are predicted.
3. Predicted history at the next decision.
4. Retained H−K commands from that same chunk.
5. B optimized corrective commands.
6. Time-aligned copied expert continuation.
7. The resulting synthetic training input and H-command target.

Use actual saved arrays and timestamps. This visualization should make indexing errors visible.

### 14.6 Paired physical audit videos

Show synchronized branches with a common prefix and clearly labelled alternatives:

- Unchanged expert continuation.
- Learned-model correction.
- Exact-dynamics reference for the toy, where available.

Overlay each branch's prediction with its actual execution. Display acceptance/rejection and reasons without hiding the rejected branch. Include terminal and follow-through residuals and actual improvement.

### 14.7 Full policy videos

Show F, R, F+C, and R+C side by side from the same initial condition. Display current observations, planned future commands, executed commands, retained cache for revisers, and any disturbance window.

If a method terminates early, preserve its terminal frame/status while the other panels continue on the shared physical clock. Do not loop a successful clip to fill another method's failed episode.

Show selected before/after policy-generation trajectories to explain how a retained plan was changed, with generation time separated from physical time.

### 14.8 Mandatory summary figures and example selection

Produce:

- Learning curves with the checkpoint selection rule.
- Forecast error versus horizon.
- Forecast error versus joint support distance and command perturbation magnitude.
- Histograms of natural policy/optimizer support distances.
- Error/disagreement calibration by horizon and contact stratum.
- Predicted versus actual corrective improvement.
- Acceptance funnel, overlapping rejection reasons, and coverage by source episode/phase.
- Policy performance versus inference evaluations, K, and H for completed sweeps.
- Paired method differences and per-seed results.
- Offline fitting/label-generation cost and online latency.

Use a fixed random gallery plus declared selections such as median case, largest actual improvement, largest model optimism, and representative rejection. Apply rules consistently and retain the complete case index. Do not show only successful examples or discard difficult contacts from headline metrics.


## 15. Statistical reporting and interpretation

### 15.1 Separate sources of uncertainty

Report each training/pipeline seed individually before pooled summaries.

For policy comparisons, compute paired differences over shared initial conditions within seed. If bootstrapping, preserve pairing between methods and state whether intervals include pipeline-seed variation or only evaluation variation conditional on trained models. With three training seeds, show the actual seed spread rather than presenting a narrow episode-only interval as complete uncertainty.

For model/teacher diagnostics, cluster by source episode or independent physical starting case. Overlapping windows, multiple optimizer variants at the same anchor, ensemble members, and video frames are not independent experiments.

### 15.2 Predeclare the claim

The strongest intended claim is:

> With the same original demonstration data, offline model-generated corrective supervision improves execution, and retaining the previous chunk provides additional benefit over a fresh policy receiving the same corrective supervision.

The data may support only part of this claim. Report each contrast separately.

For example:

- F+C and R+C both improve similarly: evidence for corrective augmentation, limited evidence for extra benefit from cache reuse.
- R+C improves over R but remains below F+C: correction helps the reviser but does not establish revision as the best approach.
- Accurate expert forecasts but poor optimized-command forecasts: evidence of insufficient local counterfactual fidelity.
- Accurate predictions and beneficial teacher commands but poor students: a distillation/coverage/training problem.
- Exact-dynamics toy corrections also fail under the same bounds: investigate feasibility, objective, or solver before blaming learned dynamics.
- Gains only at low inference budgets: report an efficiency tradeoff, including high-budget results.
- Gains only with generic pretrained visual features: identify the representation prior explicitly.

Do not infer universal world-model accuracy or a stability theorem from a successful local study.

### 15.3 Synthetic data and compute accounting

Report original environment episodes/transitions separately from:

- Training windows extracted from those episodes.
- Model-generated candidate corrections.
- Accepted synthetic examples.
- Simulator evaluation interactions.
- Repeated supervised-target presentations.

The number of synthetic examples does not increase the count of independently observed physical transitions. Offline model/label construction cost is part of the method's cost, even though deployment does not use the teacher.

Report world-model training, proposal generation, label optimization/filtering, policy training, and evaluation/rendering time separately. Include GPU-hours, CPU time where useful, and online policy latency. Record concurrency when measuring throughput; do not treat timings under shared contention as isolated performance.

## 16. Meaningful implementation checks

Write a compact suite targeting scientific correctness. Do not spend effort on a large suite of trivial tests that mirror individual lines of implementation.

Required checks:

1. **Temporal indexing:** distinct fixture values verify that h_t ends at o_t and a[t−1], target starts at a[t], and the transition target is o[t+1].
2. **Episode boundaries:** histories, target chunks, forecast windows, and follow-through never cross episodes or synthesize a measured terminal successor.
3. **Split/normalization isolation:** altering validation/test arrays cannot change fitted training statistics, training windows, or support indices.
4. **Causal start padding:** changing a_0 cannot change the padded previous-command input at t=0.
5. **Recursive history update:** predictions and the actually supplied command are inserted, while untouched history entries shift deterministically.
6. **Cache/source semantics:** retain exactly C[K:H]; mask valid positions; empty-cache source matches fresh Gaussian generation; cached commands remain editable.
7. **Corrective target assembly:** target length H, correction at q, tail at q+B, first follow-through observation at q+B+1.
8. **Constraint consistency:** optimizer and filter share the same native-unit feasible set, including the old box-versus-ball corner failure case.
9. **Correction gradients:** finite-difference checks against autograd for several action coordinates of a short deterministic rollout, including terminal-history and follow-through terms. Check that frozen WM parameters stay unchanged while gradients with respect to U are nonzero when expected.
10. **Angular representation:** continuity near ±pi and valid circular decoding.
11. **Training-data provenance:** fitting routines reject simulator-audit/evaluation artifacts and held-out episode parents; ordinary fitting and production label generation do not call env.step.
12. **Paired corrective controls:** F+C and R+C loaders expose identical saved histories/targets and differ only in cache use/flow source.
13. **Verified branching:** identical restored/replayed histories and identical continuations produce matching outcomes at declared tolerances.
14. **Rendering invariance:** rendering does not advance physics, alter RNG used for control, or change scores.
15. **Resume consistency:** restored counters, optimizer/EMA state, data sampling, and cache-bank provenance are correct; document any unavoidable nondeterministic GPU differences.

Run the indexing/gradient/provenance checks before large training. Run the actual environment replay check before interpreting physical counterfactual results. Numerical tolerances must be justified and reported rather than widened until an incorrect branch passes.

## 17. Run profiles and compute management

Provide at least three profiles:

### 17.1 Smoke

- CPU-capable data/indexing and toy checks.
- Very small model/policy training runs sufficient to exercise the entire pipeline.
- A few candidate optimizations and paired branches.
- At least one real MP4, GIF, and HTML report.
- Clear labels that these are software-validation results.

A smoke profile must not download a large external dynamics dataset or require a cluster.

### 17.2 Pilot

- Full original dataset split.
- One model/policy seed initially.
- Meaningful world-model learning curves and the bounded local forecast/teacher audits.
- F/R baselines, followed by F+C/R+C when accepted data exist.
- The first substantive report on local prediction and correction quality.
- Fixed case lists and bounded model/teacher sweeps.

Target a single available GPU for local execution. Use conservative memory settings and measured throughput, rather than assuming a particular accelerator.

### 17.3 Confirmation

- Frozen chosen configurations.
- Multiple independent seeds and paired final evaluations.
- Explicit resource estimates derived from the pilot.
- Separate jobs for expensive training, label generation, simulation, and rendering.
- Only the selected model/teacher configurations, not every pilot combination.

For Slurm, provide editable account/partition/resource settings and job arrays for independent seeds. Do not hardcode an unverified Peano account, GPU type, queue, or billing allocation. Support clean checkpoint-on-signal behavior and resumption.

Limit simultaneous writers and GPU contention. Each job writes its own immutable result shard; aggregation reads a manifest. Use atomic completion markers only after validation of required outputs.

Do not launch an unbounded parameter search. Print the planned job count, dependencies, and estimated compute before a full configured run. If cluster access is not available, produce the job scripts and exact launch instructions and explicitly mark unexecuted jobs.

Each profile must persist explicit caps for training runs, teacher configurations, simulator native steps, estimated GPU-hours, and maximum concurrent jobs. Use measured smoke/pilot throughput to write concrete numeric budgets before launching the next stage. The planner must flag configurations exceeding those caps and require an explicit configuration change rather than silently launching them. A configuration change is a documented engineering action, not an automatic request for another user-approval round. Runs omitted because a budget is exhausted remain in the manifest as not run, with their exact configuration. Scientific quality gates must not block unrelated implementation, diagnostics, or baseline work.

## 18. Suggested CLI and artifact layout

Expose an equivalent command sequence; exact spelling can vary if the README provides working commands:

~~~bash
python -m rechunk data prepare --config configs/data/pusht.yaml
python -m rechunk toy collect --config configs/env/toy_single_route.yaml
python -m rechunk toy collect --config configs/env/toy_two_routes.yaml
python -m rechunk verify --config configs/experiments/smoke.yaml

python -m rechunk world_model train --config configs/world_model/state_mlp.yaml
python -m rechunk world_model evaluate --manifest artifacts/manifests/wm_pilot.json
python -m rechunk policy train --config configs/policy/fresh.yaml
python -m rechunk policy train --config configs/policy/reviser.yaml

python -m rechunk proposals generate --config configs/teacher/pilot.yaml
python -m rechunk teacher build --config configs/teacher/pilot.yaml
python -m rechunk teacher audit --config configs/experiments/teacher_audit.yaml

python -m rechunk policy train --config configs/policy/fresh_corrective.yaml
python -m rechunk policy train --config configs/policy/reviser_corrective.yaml
python -m rechunk evaluate --manifest artifacts/manifests/policy_pilot.json

python -m rechunk render --manifest artifacts/manifests/pilot.json
python -m rechunk report --manifest artifacts/manifests/pilot.json
python -m rechunk plan --profile confirmation --dry-run
~~~

These commands must resolve data/checkpoint/label dependencies through explicit manifests or arguments. Avoid a dangerous default such as "load the most recent checkpoint" or "use every file in this directory."

Suggested artifact separation:

~~~text
artifacts/
  original_data/                 # immutable downloaded/generated original demos
  splits/
  normalizers/
  checkpoints/
  cache_banks/
  proposals/
  synthetic_training/
  development_diagnostics/
  final_prediction_tests/
  final_policy_tests/
  videos/
  figures/
  reports/
  manifests/
~~~

The fit loaders must not glob `development_diagnostics` or either final-test directory. Derivative artifacts must retain the original episode split and all parent hashes.

A useful synthetic-example schema includes:

~~~json
{
  "example_id": "...",
  "source_kind": "model_generated_training_target",
  "source_episode_id": "...",
  "source_split": "train",
  "anchor_time": 20,
  "query_time": 24,
  "H": 16,
  "K": 4,
  "B": 4,
  "L": 2,
  "L_f": 2,
  "proposal_checkpoint_hash": "...",
  "world_model_checkpoint_hash": "...",
  "normalizer_hash": "...",
  "teacher_config_hash": "...",
  "proposal_seed": 0,
  "optimizer_seed": 0,
  "accepted": true,
  "rejection_reasons": [],
  "array_payload": "...",
  "metrics_payload": "..."
}
~~~

The JSON above illustrates metadata, not fabricated data to include in results. Array payloads should include the actual complete objects listed in Section 9.7.

## 19. Reports required from Codex

### 19.1 First substantive milestone

Produce `WORLD_MODEL_AND_LABEL_REPORT.md` and its HTML/video counterpart before spending most compute on policy confirmation.

It must answer:

1. What original data and exact split were used?
2. How well does each world model predict recorded commands?
3. How does error change with local command perturbations and joint support distance?
4. Where do natural F/R proposals lie relative to that accuracy region?
5. Does optimization move into regions with larger actual model error?
6. How many correction attempts pass each criterion, from how many episodes and motion/contact phases?
7. Do accepted corrections improve real execution? What happens to rejected ones?
8. How do the exact-dynamics toy reference and learned teacher differ?
9. Which settings are promising enough for a policy comparison, and which failed?
10. Which planned experiments were not run, and why?

Link every major conclusion to a figure/table and representative video case IDs. Do not replace the report with a generic narrative about the method.

### 19.2 Policy report

Produce `POLICY_COMPARISON_REPORT.md` and update the HTML report with:

- The four-way internal comparison and external Diffusion Policy control.
- Exact training/teacher/data provenance and target budgets.
- Nominal and disturbed performance, exposure counts, and recovery measurements.
- Results by inference budget and executed-prefix/chunk length for completed runs.
- Per-seed results and paired differences.
- Cache use, teacher imitation, and failure-mode diagnostics.
- Full offline and online compute accounting.

Explicitly distinguish model-family selection, teacher quality, and student policy performance.

Unavailable augmented runs stay in the comparison table with status and reason. Their metrics are null/unavailable, not zero. Report distinct synthetic examples, source episodes, sampling repetitions, and motion coverage so a tiny repeatedly sampled training set remains visible.

### 19.3 Final handoff

The final Codex response should contain:

- The repository path and commands to reproduce the first milestone.
- What is implemented, tested, and actually run.
- Links/paths to the reports and visual gallery.
- A concise account of the main findings, including negative results.
- Any remaining compute jobs with exact configs/manifests.
- Any departures from this prompt and their consequences for interpretation.

Do not claim that an entire research question has been resolved from a smoke test, one seed, or a few attractive videos.

## 20. Definition of completion

The implementation is complete when:

- Both environments and frozen datasets/splits are reproducible.
- The shared causal history/action interface is verified.
- Required world-model families and their declared pretraining/data restrictions are implemented.
- Fresh flow matching, generated-cache revision, corrective students, and the external diffusion baseline are runnable.
- The teacher uses a coherent predicted history/cache pair, correct target timing, consistent constraints, and model/data-only acceptance.
- Rejected as well as accepted candidates can be physically audited from verified branches.
- Every completed stage produces its required numerical artifacts and videos. Stages without valid scientific inputs produce explicit unavailable/not-run records and diagnoses, not fabricated labels, metrics, or videos.
- A small end-to-end workflow has actually executed.
- The bounded pilot/confirmation manifests and resumable local/HPC commands exist.
- Completed results, failed results, and not-run configurations are clearly distinguished.

A scientifically successful result additionally requires evidence that corrections are physically useful and that a matched policy comparison supports the claimed benefit. Implementation completion and scientific success are different outcomes.

## 21. Primary references and adaptation notes

Use these to inspect method details and code. Verify current interfaces, pin exact revisions, and cite reused components in the repository. These references do not authorize importing their extra task data or pretrained task dynamics.

**[1] Diffusion Policy / original Push-T.**

- Project and paper: https://diffusion-policy.cs.columbia.edu/
- Original repository: https://github.com/real-stanford/diffusion_policy
- Dataset schema documentation: https://github.com/real-stanford/diffusion_policy#replaybuffer
- Original environment: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env/pusht/pusht_env.py
- Collection script: https://github.com/real-stanford/diffusion_policy/blob/main/demo_pusht.py
- Image dataset loader: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/dataset/pusht_image_dataset.py
- Image task configuration: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/task/pusht_image.yaml
- Image environment: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env/pusht/pusht_image_env.py

Inspect indexing, observation rendering, normalization, caps, and legacy reset behavior directly. Do not copy defaults without checking their meaning for this experiment.

**[2] PETS — Chua et al., 2018.**

- Paper: https://arxiv.org/abs/1805.12114
- Code: https://github.com/kchua/handful-of-trials

Use as motivation for bootstrapped dynamics uncertainty and sampled action optimization. This study uses fixed offline demonstrations and does not reproduce PETS' online data-collection algorithm.

**[3] LeWorldModel — Maes et al., 2026.**

- Paper: https://arxiv.org/html/2603.19312v3
- Code: https://github.com/lucas-maes/le-wm
- Project: https://le-wm.github.io/

Adapt the representation/prediction recipe to the original dataset, native absolute commands, and native time interval. Its published Push-T recipe uses a substantially larger dataset and a different action-block interface; published success rates are not target numbers for this study.

**[4] DINO-WM — Zhou et al., ICML 2025.**

- Paper: https://proceedings.mlr.press/v267/zhou25t.html
- Accessible manuscript: https://arxiv.org/html/2411.04983v2
- Code: https://github.com/gaoyuezhou/dino_wm

The paper describes 18,500 noisy replays for Push-T. Do not download that dataset for fitting here. A frozen generic visual encoder must be disclosed as external image pretraining.

**[5] What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? — Terver et al.**

- Paper: https://arxiv.org/html/2512.24497
- Code: https://github.com/facebookresearch/jepa-wms

Useful for short autoregressive training, context/action conditioning, and optimizer comparisons. Its task/protocol and dataset differ from standard imitation-policy evaluation.

**[6] Toward Physically Grounded JEPA World Models for Goal-Conditioned Robotic Planning — Liu et al., 2026.**

- Paper: https://arxiv.org/html/2609.03565v2
- Code: https://github.com/zsibot/gawm

An optional source for an auxiliary pose-supervision ablation. It is not a reason to add privileged simulator variables or another mandatory large experiment.

**[7] Flow Matching for Generative Modeling — Lipman et al.**

- Paper: https://arxiv.org/abs/2210.02747

The policy loss/source construction is specified explicitly in Section 8; preserve that construction.

**[8] Pymunk documentation.**

- https://www.pymunk.org/en/6.11.1/pymunk.html

Inspect documentation for the version actually used. Verify physical continuation equivalence rather than assuming a copied Python object includes all engine state.

---

## Final instruction

Implement the study so that a researcher can inspect **what the policy proposed, what the world model predicted, what the optimizer changed, what the simulator actually did, and what the student learned**, for the same identifiable examples.

The primary data budget stays fixed. If the local-dynamics assumption fails, show where and why. If it holds, demonstrate the benefit with the matched fresh-policy and revision controls.





