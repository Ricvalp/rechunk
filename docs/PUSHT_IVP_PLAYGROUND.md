# Solving the Push-T corrective-action IVP

The exploratory runner transports the expert corrective block using the frozen local kinematic checkpoint selected at update 4,700 and the released Push-T DINO-WM. It saves the actual commands and replays them in the original simulator. Results go under `artifacts/single_trajectory/ivp_diagnostics/`. The training pipeline has its own full-history readiness and label-admission checks.

To see a large physical deviation and its recovery, start with the [25.7 px pusher displacement example](#a-perturbation-visible-on-the-push-t-board).

## Generate corrective targets and watch the result with one command

In the prepared checkout, run the kinematic model on episode 006 with an 80 px perturbation to **each** prefix target. The solver may change each corrective command by up to 50 px. These are separate controls.

```bash
cd /home/rvalperga/rechunk
uv run --locked python scripts/pusht_corrective_targets.py run \
  --model local --episode 6 --step 25 --k 5 --b 10 \
  --magnitude 80 --direction 5 2 --max-edit 50 --max-steps 256
```

Open the printed `visible_replay/index.html`. The before-and-after figure marks the gray expert, the orange continuation with the original commands, and, for a completed solve, the blue correction. The physical movie runs from the prefix start to the rejoin. The second movie holds physical time fixed at rejoin and advances through the accepted integration nodes. The action-path figure shows how each XY command changes with s. `targets.csv` contains B corrective targets followed by H−B expert tail commands. Model columns remain empty if the solve did not reach its endpoint. The simulator also audits the common tail in `physical_audit.json`. [Completed 80 px example](../artifacts/single_trajectory/ivp_diagnostics/playground/episode006_80px/visible_replay/index.html)

In this run the measured pusher displacement was **76.46 px**. At the rejoin, the T missed the expert by 30.58 px and 43.35° with the original commands, or 9.49 px and 4.06° with the correction. The largest corrective edit was 29.92 px. With the original 25 px cap and identical integration budget, this case stopped at s=0.374065. [Same 80 px perturbation with a 25 px cap](../artifacts/single_trajectory/ivp_diagnostics/playground/episode006_80px_cap25/visible_replay/index.html)

| Control | Effect |
|---|---|
| `--magnitude`, `--direction X Y` | Euclidean move in native arena pixels, using a normalized direction vector. Positive x points right and positive y points down. The default direction is (5,2). |
| `--dx`, `--dy` | Alternative to magnitude and direction. Supply the shift directly in pixels, for example `--dx 75 --dy 30`. A missing component is zero. With no perturbation flags, the default is (+25,+10) px. Out-of-arena targets produce an error showing the legal component ranges for the selected window. |
| `--episode`, `--step` | Publisher recording ID and absolute tick of the first edited command. This tick is step 0 in the figures. Defaults are 6 and 25. |
| `--k`, `--b`, `--h` | Edited prefix length, corrective block length, and total continuation length after the prefix. Defaults are K=5, B=10 and H=B+10. Changing B changes the physical rejoin to step K+B. |
| `--max-steps`, `--max-rejected`, `--max-seconds` | Per-model computational limits. Defaults are 128 accepted advances, 64 rejected trials, and no wall-time limit. The solver checks elapsed time between calls. Loading, derivative diagnostics and rendering take additional time. |
| `--integration-atol`, `--endpoint-atol` | Absolute tolerance on the Euler–Heun command discrepancy (default 0.02 px) and maximum model endpoint residual (default 0.02 pixel-scaled units for the projected endpoint, 1e-8 normalized units for full history). |
| `--max-edit` | Feasibility constraint in pixels on each corrective target’s distance from its original expert command. Default 25. |
| `--model`, `--device` | `local` uses the kinematic checkpoint, `dino` uses frozen DINO-WM, and `both` attempts the two models independently. DINO-WM uses CUDA when available, requires K and B divisible by 5, and needs at least ten preceding native ticks. |
| `--out` | A new run directory. Omitting it creates a fresh timestamped run on each invocation. |

List the eligible publisher recordings and inclusive archive-step ranges for your chosen geometry, or regenerate the media for an existing completed attempt.

```bash
uv run --locked python scripts/pusht_corrective_targets.py list-episodes --model both --k 5 --b 10
uv run --locked python scripts/pusht_corrective_targets.py render \
  artifacts/single_trajectory/ivp_diagnostics/playground/episode006_80px
```

Episode 006 is held out from training for the local checkpoint. The listing identifies the local training split of each other eligible publisher recording. For a test with both models on the same perturbation, change `--model local` to `--model both`. Each model has its own integration budget and status.

### Numerical precision and physical recovery

To refine the numerical solution, keep the prefix, world model, action metric, corrective edit cap and B fixed. Lower `--integration-atol` to tighten the allowed root-mean-square difference between the Euler and Heun trial updates over the 2B native command coordinates at each advance. Lower `--endpoint-atol` to tighten the allowed maximum absolute model endpoint mismatch after correction at each accepted node and at the final check. The projected coordinates are pusher XY, visible T centroid XY and a local angle in radians scaled by 40. The two tolerances govern different quantities. `--max-steps` allows more accepted advances if the smaller step sizes require them.

```bash
uv run --locked python scripts/pusht_corrective_targets.py run \
  --model local --episode 6 --step 25 --k 5 --b 10 --h 20 \
  --magnitude 80 --direction 5 2 --max-edit 50 --max-steps 256 \
  --integration-atol 0.002 --endpoint-atol 0.0001
```

All four runs below reached s=1 on the same prefix and reference. The model residual column measures the largest coordinate error at the final modeled endpoint. The last two columns measure the native T body in the independent simulator.

| Integration tolerance (px) | Endpoint tolerance | Accepted advances | Final model residual | T position at rejoin (px error) | T angle at rejoin (° error) |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 0.02 | 50 | 0.00439 | 9.494 | 4.056 |
| 0.02 | 0.0001 | 50 | 0.0000000424 | 9.498 | 4.051 |
| 0.002 | 0.02 | 152 | 0.000457 | 9.497 | 4.051 |
| 0.002 | 0.0001 | 152 | 0.0000725 | 9.498 | 4.050 |

Tightening both tolerances moved each final XY command by at most 0.0154 px relative to the default solve. The endpoint corrector stops once its tolerance is met, so the exact residual below that threshold varies with the last corrective iteration. Numerical refinement had little effect on physical recovery in this example. [Default solve](../artifacts/single_trajectory/ivp_diagnostics/playground/episode006_80px/visible_replay/index.html) · [Endpoint tolerance only](../artifacts/single_trajectory/ivp_diagnostics/precision80/endpoint/visible_replay/index.html) · [Integration tolerance only](../artifacts/single_trajectory/ivp_diagnostics/precision80/integration/visible_replay/index.html) · [Both tightened](../artifacts/single_trajectory/ivp_diagnostics/precision80/both/visible_replay/index.html)

### Larger perturbations on episode 006

These kinematic runs share the same archive start (25), five-command prefix and action metric. Position and angle below are physical T errors against the expert at the stated rejoin. A change to B changes which expert pose is being matched.

| Shift per prefix target | B / corrective cap | Measured pusher offset after prefix | Outcome at rejoin |
|---|---|---:|---|
| (+75,+30) px | 10 / 25 px | 77.20 px | The solver hit the corrective edit limit at s=0.371. [Partial solve](../artifacts/single_trajectory/ivp_diagnostics/playground/episode006_triple_cap25/visible_replay/index.html) |
| (+75,+30) px | 10 / 50 px | 77.20 px | At step 15, 30.57 px / 43.35° with original commands, 9.57 px / 3.82° with correction. The largest actual corrective edit was 29.91 px. [Completed solve](../artifacts/single_trajectory/ivp_diagnostics/playground/episode006_triple_cap50/visible_replay/index.html) |
| (+50,+20) px | 30 / 25 px | 51.47 px | At step 35, 38.57 px / 30.85° with original commands, 11.31 px / 7.17° with correction. Ten commands later the corrected T was closer in position but farther away in angle. [Longer corrective block](../artifacts/single_trajectory/ivp_diagnostics/playground/episode006_double_b30/visible_replay/index.html) |

At B=10 with the 25 px cap, multiplying the previous (+25,+10) px prefix shift by 1.5, 2 and 3 all produced an inadmissible trial at the minimum step before the path could reach s=1. In the separate B sweep at (+50,+20) px and the same cap, B=15, 20 and 25 stopped before s=1, while B=30 and 35 reached it. These cases come from one episode. [Ten controlled trials, including failures and tail errors](../artifacts/single_trajectory/ivp_diagnostics/playground/larger_edit_trials.csv)

## Run the paired experiment

Run from the prepared checkout. The command uses the existing expanded Push-T pool, evaluated checkpoints and the publisher's validation recording. Every invocation without `--out` creates a new timestamped directory and prints its location. For a shorter first experiment use `--dx 0.3`. Both models completed the 0.3 px edit in four integration steps. The 3 px experiment below uses the same numerical tolerances.

```bash
cd /home/rvalperga/rechunk
uv run --locked python scripts/explore_pusht_ivp.py \
  --model both --endpoint projected --device cuda \
  --episode 6 --t 10 --k 5 --b 10 --h 20 \
  --dx 3 --dy 0 --r-x 1 --r-y 1
```

Here, steps **0–4** are the five altered prefix commands, **5–14** are the ten commands being solved for, and **15–24** are the ten copied expert commands. Step 0 on the plots refers to the start of the prefix. In the archived recording that is tick 10. The solver targets the state after 15 commands from the prefix start (archived tick 25). It audits the tail after 25 commands from the prefix start (archived tick 35). At 10 Hz one native command lasts 0.1 seconds.

| Argument | Meaning |
|---|---|
| `--episode`, `--t` | Publisher validation episode and native tick at the start of the prefix. Episode 006 maps to original Push-T episode 18 and belongs to the local development split. The eligible data exclude the two reserved test-family recordings. |
| `--k` | Number of absolute targets executed before issuing the correction. DINO-WM requires enough prior context at ticks t−10, t−5 and t. |
| `--b`, `--h` | Number of adjustable corrective actions and total target length from the query. H must be at least B, and the final ground-truth observation must exist. DINO-WM predicts once per five commands, so K and B must be multiples of five for this adapter. H can end between DINO frames because the suffix is executed in the native simulator. |
| `--dx`, `--dy` | Constant offset in native arena pixels added to each of the K expert targets. This makes a controlled prefix perturbation without running a policy. |
| `--r-x`, `--r-y` | Positive diagonal weights, repeated for each of the B actions. Increasing the X weight makes changing an X command more expensive in the instantaneous minimum-norm update. |
| `--max-edit` | Maximum Euclidean distance of any corrective command from its expert value, in pixels (default 25). Every issued target must also lie in the native 0–512 box on each axis. |
| `--max-steps` | Computational budget for accepted advances in s (default 128). Vary this explicitly when testing sensitivity to integration budget. The endpoint and integration tolerances are held fixed. |

To use the original **14-coordinate terminal history** with the local model:

```bash
uv run --locked python scripts/explore_pusht_ivp.py \
  --model local --endpoint full-history \
  --episode 6 --t 10 --k 5 --b 10 --h 20 --dx 3 --dy 0
```

## From the expert block to a corrective target

1. **Fix the initial history and inputs.** Write Pₑ for the K expert commands, Pₐ for the edited prefix, and Uₑ for the next B expert commands. All three are native absolute pusher targets. The local model starts from two consecutive measured poses and the preceding commanded target. DINO-WM starts from three measured images with pusher position and velocity and the two intervening groups of five commands. After this initial history both rollouts are open loop.
2. **Choose the observable to preserve.** For the paired experiment the five coordinates are pusher X/Y, centroid X/Y of the visible T, and 40 px/rad times the change in its principal-axis angle. The local model provides a pose that we rasterize with known T geometry and pusher occlusion. DINO-WM provides a decoded floating-point image that we weight by its renderer's T colours. We compute the same centroid and covariance on both soft masks. The principal axis describes the visible shape; occlusion and decoder distortions can change it. Its orientation is periodic over π. We use a local chart within 45° of the expert axis and require nonzero visible area and a separated principal eigenvalue. The native pusher control law supplies DINO's pusher XY and converts each hypothetical absolute target to a relative command. This conversion uses only the measured initial pusher state and issued commands. The simulator audit separately measures the true T *body* position and directed angle. Full-history mode on the local model instead preserves the two consecutive model poses (including sine and cosine) and the last absolute target in the model's normalized history representation.
3. **Set the initial condition and fixed endpoint.** U(0) = Uₑ. The reference y★ is the endpoint predicted by that particular frozen model after Pₑ and Uₑ. This makes the starting block a solution of E(h(0),U(0)) = y★. Each checkpoint therefore has its own y★. The independently replayed expert trajectory provides the physical ground truth.
4. **Move the prefix toward the altered commands.** For s from 0 to 1, use P(s) = Pₑ + s(Pₐ−Pₑ). Replay P(s) from the same initial context to obtain h(s). This also reconstructs all of DINO-WM’s internal conditioning frames and past action groups. The solver saves the prefix coordinates needed to reproduce this history.
5. **Differentiate and integrate.** At the current s and U let D = ∂E/∂vec(U), A = ∂E/∂h and v = A dh/ds. A JVP through prefix replay computes v directly. To keep the endpoint fixed, D dU/ds must equal −v. Among compatible solutions the solver takes the one minimizing (dU/ds)ᵀR(dU/ds). For full row rank the result is −R⁻¹Dᵀ(DR⁻¹Dᵀ)⁻¹v. The implementation uses Cholesky whitening and a thin SVD, checks the residual in the actual endpoint space and rejects incompatible directions. Compatible redundant coordinates are handled with the rank-truncated pseudoinverse. An adaptive Euler/Heun pair estimates integration error in action pixels. At each proposed new source, a weighted Newton correction with backtracking restores terminal equality when needed. The default projected endpoint tolerance is 0.02 in the pixel-scaled coordinates. Full-history mode uses 10⁻⁸ in normalized coordinates. Failed trials can be retried at a smaller step. A failed solve produces no target.
6. **Build the chunk and test it in physics.** At s = 1, check the endpoint once more and return the B new commands followed by the H−B expert commands. Each physical branch starts in a fresh native simulator from the original seed. We replay the expert prefix and continuation for a reference. From the identical altered-prefix state, including hidden velocities, we run both the unchanged commands and each successfully computed correction. We measure the discrepancies at rejoin and again after the common tail. A numerically preserved model endpoint can still give a larger physical error.

The saved `run.json` contains each model's `initial_tangent` with D, A dh/ds, the R diagonal, dU/ds and the leftover linearized drift. The solver trace records accepted nodes, rejected trials, rank, singular values, tolerances, corrections and per-node action blocks. `models.<model>.corrective_actions` is the B×2 array and `models.<model>.target` is H×2. `continuation.png` plots sampled U(s), and `physical_audit.png` plots the executed actions and actual errors. To redraw the numerical trace without loading either checkpoint:

```bash
uv run --locked python -m rechunk.single_trajectory.ivp_trace \
  artifacts/single_trajectory/ivp_diagnostics/episode006_paired
```

## What full state means for DINO-WM

At B = 10 the endpoint is two DINO prediction intervals after the query. The three-frame window used for the next prediction still contains the visual frame at the query. Changing the prefix changes that frame, and actions issued after the query cannot change it. In this example the prefix-induced change in that frame had RMS 0.0764 across 75,264 patch-feature coordinates. Its directional derivative along the prefix path at s = 0 had RMS 0.0786. The corrective-action derivative of that past frame is identically zero by causality. Exact equality of DINO's full recurrent history is thus infeasible for this case. Longer horizons change which frames are retained and require their own compatibility analysis. The five-component IVP makes a narrower equality claim that can be tested using the simulator tail.

To reproduce the derivative and clock checks:

```bash
uv run --locked python scripts/check_dino_ivp_endpoint.py \
  --output artifacts/single_trajectory/ivp_exploration/derivatives_dino.json
```

Against centered action perturbations of 0.002 px along a unit direction, the projected endpoint's forward derivative agreed within relative L2 errors of 1.95×10⁻⁷ for the prefix and 4.54×10⁻⁵ for the corrective commands. Autograd runs through the continuous action-dependent rollout in float64. The fixed initial visual encoder uses the released float32 features. Independent tests cover a closed-form weighted, multistep linear IVP, an unreachable tangent, the zero-edit solution, observable rotation/translation and native branch reconstruction.

[Derivative receipt](../artifacts/single_trajectory/ivp_exploration/derivatives_dino.json) · [Frozen-checkpoint prerequisites](../artifacts/single_trajectory/dino_pretrained/README.md)

## Inspect the saved commands and first derivative

`targets.csv` has one row per native command from the query. It gives the archive tick, expert XY and each model's XY, with the first B rows marked corrective. A failed model has empty coordinate cells.

This example evaluates the displayed inverse expression directly on the **saved real checkpoint Jacobians** for the 0.3 px edit. The factorization used for integration stays well-defined on compatible rank-deficient cases. The direct Gram-system check below applies to full row rank.

```bash
cd /home/rvalperga/rechunk
uv run --locked python - <<'PY'
import json
from pathlib import Path
import numpy as np

path = Path("artifacts/single_trajectory/ivp_diagnostics/episode006_point3/run.json")
for model, result in json.loads(path.read_text())["models"].items():
    z = result["initial_tangent"]
    D = np.array(z["D"])
    v = np.array(z["A_dh_ds"])
    weights = np.array(z["R_diagonal"])
    assert z["rank"] == D.shape[0]
    D_Rinv = D / weights
    predicted = -D_Rinv.T @ np.linalg.solve(D_Rinv @ D.T, v)
    saved = np.array(z["dU_ds"]).ravel()
    print(model, "max discrepancy", np.max(np.abs(predicted - saved)))
PY
```

With R = I both real tangent matrices were 5 × 20 and had rank 5. The maximum discrepancies were 3.3×10⁻¹⁶ for our kinematic model and 4.7×10⁻¹⁶ for DINO-WM.

## Verify the implementation

```bash
cd /home/rvalperga/rechunk
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SDL_VIDEODRIVER=dummy uv run --locked pytest -q
```

The complete repository suite passed 156 tests in this checkout, with 18 third-party PyTorch deprecation warnings.

## Measured examples on episode 006

The following runs use K = 5, B = 10 and H = 20. Both models compute from frozen weights; each model preserves its own model-replayed reference. The physical errors below are against the same independently replayed expert trajectory.

**Small edit, +0.3 px in X per prefix command.** The unchanged projected model residual was 0.0584 in the local model and 0.0581 in DINO-WM. Both verified a rank-five tangent and reached s = 1 in four accepted integration steps with no rejected trials. The final maximum absolute coordinate residual was 0.000000131 for the local model and 0.000174 for DINO-WM. The first expert corrective command was [222, 395]. Its final value was [221.558, 394.761] with the local model and [221.773, 394.950] with DINO-WM.

| Commands after the same altered prefix | Actual T error at rejoin | Actual T error after ten expert tail commands |
|---|---:|---:|
| Unchanged expert commands | 0.136 px / 0.042° | 0.214 px / 0.050° |
| Local-model correction | 0.048 px / 0.247° | 0.149 px / 0.022° |
| DINO-WM correction | 0.068 px / 0.327° | 0.199 px / 0.029° |

The position errors are all below one native pixel. The orientation errors increased at rejoin even as the projected model residuals decreased. A second run reproduced all native commands to within 2.85×10⁻¹⁴ px. The standalone repeat took 23.3 seconds of DINO solver time on the available RTX 5000 Ada; the local solve took 0.88 seconds on CPU. This single case measures an action perturbation and gives no estimate of production success rates. [Small-edit commands](../artifacts/single_trajectory/ivp_diagnostics/episode006_point3/targets.csv) · [Continuation](../artifacts/single_trajectory/ivp_diagnostics/episode006_point3/continuation.png) · [Simulator replay](../artifacts/single_trajectory/ivp_diagnostics/episode006_point3/physical_audit.png) · [Independent rerun](../artifacts/single_trajectory/ivp_diagnostics/episode006_point3_repeat/run.json)

**Local full terminal history, +3 px prefix shift.** The terminal constraint has 14 rows. Its action Jacobian had rank 12 at the start; the requested drift lay in the reachable subspace. The normalized endpoint residual fell from 0.0113 to 2.63×10⁻⁹. Actual T error at rejoin changed from 1.333 px / 0.293° with the unchanged continuation to 0.713 px / 0.639°. After ten further expert commands it changed from 2.053 px / 0.509° to 1.278 px / 0.198°. [Full-history commands](../artifacts/single_trajectory/ivp_diagnostics/episode006_native/targets.csv) · [Full-history model trace](../artifacts/single_trajectory/ivp_diagnostics/episode006_native/run.json)

**Changing R on the local projected solve.** With the same +3 px prefix and R = I the first corrective target moved from [222, 395] to [218.025, 392.710]. Setting the per-command metric to diag(4,1) moved it to [219.527, 389.383]. Across all ten commands, mean squared X edit fell from 3.10 to 1.27 px² and mean squared Y edit rose from 0.72 to 4.42 px². A separate local full-history solve at K = 3, B = 1 returned `incompatible_direction` and left its candidate column empty. [Weighted run](../artifacts/single_trajectory/ivp_diagnostics/episode006_weighted_local/targets.csv) · [Incompatible solve](../artifacts/single_trajectory/ivp_diagnostics/incompatible_B1_smoke/run.json)

**Paired projected endpoint, +3 px prefix shift.** Two successive revisions of the adapter used the same episode, frozen weights, targets, action metric and numerical settings. The local solution was identical in both. The DINO-WM solvers made the same first 83 accept/reject decisions. Around s = 0.595 a fixed-source corrector exhausted its iterations on one trial while the other run accepted its nearby trial. The runs then followed different adaptive meshes. These are two revisions with nominally equivalent dynamics, so they do not establish variability of repeated executions of one binary.

| Attempt | Model result | Physical T error at rejoin | Physical T error at end of tail |
|---|---|---:|---:|
| Unchanged continuation | Shared physical reference for the comparison | 1.333 px / 0.293° | 2.053 px / 0.509° |
| Kinematic, both runs | 4 accepted advances, 0 rejected; maximum model residual 0.000149 | 0.511 px / 1.620° | 1.348 px / 0.031° |
| DINO-WM, earlier adapter | 115 accepted advances, 36 rejected; maximum model residual 0.019977 | 0.437 px / 0.210° | 0.551 px / 0.211° |
| DINO-WM, later adapter | Reached s = 0.925741 after 128 accepted advances and 26 rejected trials. No target returned. | Unavailable | Unavailable |

The DINO endpoint tolerance was 0.02 in both attempts. Evaluating the earlier saved chunk with the later adapter at the fully altered prefix independently reproduced its 0.019977 residual, rank-five compatible tangent and positive admissibility margins. Thus a feasible corrective chunk exists for this endpoint, although the default integration budget did not reliably find it. The partial action block from the step-limited attempt was excluded from its CSV and physical replay. The kinematic and DINO results concern this particular trajectory and controlled prefix edit.

[Earlier complete chunks](../artifacts/single_trajectory/ivp_diagnostics/episode006_projected/targets.csv) · [Earlier physical replay](../artifacts/single_trajectory/ivp_diagnostics/episode006_projected/physical_audit.png) · [Independent check on the completed DINO chunk](../artifacts/single_trajectory/ivp_diagnostics/episode006_projected/candidate_crosscheck.json) · [Later numerical trace](../artifacts/single_trajectory/ivp_diagnostics/episode006_paired/continuation.png) · [Later per-model results](../artifacts/single_trajectory/ivp_diagnostics/episode006_paired/run.json)

## Watch the integration and execute the saved chunk

Open the [episode 006 gallery for the +0.3 px edit](../artifacts/single_trajectory/ivp_diagnostics/episode006_point3_repeat/task_space/index.html). The kinematic model and DINO-WM both reached the fully edited prefix. The gallery for the [earlier +3 px solve](../artifacts/single_trajectory/ivp_diagnostics/episode006_projected/task_space/index.html) shows a larger movement of the commanded targets. The [later +3 px solve](../artifacts/single_trajectory/ivp_diagnostics/episode006_paired/task_space/index.html) also shows the DINO-WM path up to its last accepted node at s = 0.925741.

- **Command paths.** Each of the B commands is a point in the Push-T arena. Follow its motion as the solver changes the prefix. The individual command plots subtract the corresponding expert target so that edits smaller than one pixel remain visible.
- **Integration movies.** Movie time advances over accepted solver nodes. Each frame summarizes a fresh simulator replay of the prefix for that node, the node’s corrective commands, and the expert tail. The position-error curve uses the native T body origin. The shaded interval shows when the corrective commands are issued.
- **Final simulator rollouts.** Movie time follows the physical clock at 10 Hz. The three panels execute the expert, edited prefix with unchanged commands, and edited prefix with the solved commands. For these runs, step 0 begins the prefix, step 5 begins the correction, and step 15 shows the state after all ten corrective commands. The last ten commands are the common expert tail. Pose errors in these movies compare each branch with the expert replay at the same tick.
- **World-model forecasts.** Each figure displays forecasts at selected accepted nodes. Each completed solve also has a forecast movie comparing the model’s own expert and corrected branches. The kinematic model renders a predicted pose at every native step. DINO-WM decodes RGB every five commands and its analytic controller supplies the pusher coordinates. The T centroid marked in these forecasts comes from the visible silhouette.

Regenerate the figures, MP4s, and standalone HTML for any saved run from the repository root. The command reuses the saved solution and frozen weights.

```bash
cd /home/rvalperga/rechunk
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python scripts/visualize_pusht_ivp.py \
  --run-dir artifacts/single_trajectory/ivp_diagnostics/episode006_point3_repeat
```

Open `task_space/index.html` inside the chosen run. It plays WebM in the browser and links to the MP4 originals. To rebuild the HTML and browser copies from already-rendered media, append `--gallery-only`. The output includes the input file digests, accepted-node replay measurements, and the model endpoint replay checks.

## A perturbation visible on the Push-T board

In episode 006, start the five-command prefix at archive tick 25, which is **step 0 in the movie**. Add 25 px to x and 10 px to y on each prefix command. At step 5 the edited pusher is 25.73 px from the expert, nearly one pusher diameter. Both continuations start from that same physical state. The contact log explains the orange T’s rotation later in the rollout. Over the final three corrective commands, the unchanged branch still touches the T on every command. The expert and corrected branches have both released it.

In the right panel of the [two-instant simulator figure](../artifacts/single_trajectory/ivp_diagnostics/visible_edits/episode006_t25_local/visible_replay/physical_overlay_local.png), compare the orientation of the orange and blue T with the gray expert. At step 15, after ten unmodified expert commands, the pusher has caught up to within 0.03 px but the T is 27.51 px and 42.77° from the expert. The ten commands obtained by integrating the kinematic-model IVP reduce the physical T errors to 5.11 px and 0.98°. The maximum edit to an individual corrective command was 23.78 px, below the same 25 px limit used in the small-edit runs. [Physical rollout, with pauses](../artifacts/single_trajectory/ivp_diagnostics/visible_edits/episode006_t25_local/visible_replay/physical_overlay_local.mp4) · [How the physical rejoin changes across accepted integration nodes](../artifacts/single_trajectory/ivp_diagnostics/visible_edits/episode006_t25_local/visible_replay/rejoin_over_s_local.mp4) · [Native action paths](../artifacts/single_trajectory/ivp_diagnostics/visible_edits/episode006_t25_local/visible_replay/command_paths.png)

This example was chosen to illustrate a visible departure and recovery. Of 16 distinct kinematic IVP configurations tried on this episode, six reached the numerical endpoint and two improved both physical T measures at rejoin. The [screening table](../artifacts/single_trajectory/ivp_diagnostics/visible_edits/kinematic_exploratory_cases.csv) includes unsuccessful solves and all the physically evaluated branches. These are exploratory cases from one episode.

The frozen DINO-WM solve on the identical prefix used all 128 allowed continuation advances, ending at s = 0.341590. The solver returned no final corrective chunk. Its [partial integration movie](../artifacts/single_trajectory/ivp_diagnostics/visible_edits/episode006_t25_dino_repeat/visible_replay/rejoin_over_s_dino.mp4) shows the accepted nodes. [DINO-WM solver trace](../artifacts/single_trajectory/ivp_diagnostics/visible_edits/episode006_t25_dino_repeat/run.json)

To repeat the selected solve and render the physical replay from the repository root, use a fresh output directory for each solve.

```bash
case_dir="artifacts/single_trajectory/ivp_diagnostics/visible_$(date +%Y%m%d_%H%M%S)"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SDL_VIDEODRIVER=dummy uv run --locked python scripts/explore_pusht_ivp.py \
  --model local --endpoint projected --episode 6 --t 25 --k 5 --b 10 --h 20 \
  --dx 25 --dy 10 --out "$case_dir"
uv run --locked python -m rechunk.single_trajectory.ivp_visible_replay --run-dir "$case_dir" --model local
uv run --locked python -m rechunk.single_trajectory.ivp_visible_integration --run-dir "$case_dir" --model local
```
