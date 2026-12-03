# Pendulum recovery demonstrations

The original dataset contains **90 simulated expert recoveries**, recorded for **8 seconds each at 10 Hz**. Each episode begins with the pendulum tilted to the same side of upright and released from rest. Two feedback controllers recover from each of 45 initial conditions. Both bring the pendulum smoothly toward upright. The higher-gain controller applies a stronger initial torque and approaches upright faster. [Collection code](src/rechunk/geometric/data.py)

![Initial angles by split, and angle, angular velocity and applied torque over eight seconds for both controllers.](artifacts/geometric/verification/pendulum_demonstrations.png)

The lines show pointwise medians. Each band covers the entire range across the 45 initial angles for that controller. Each tick in the first panel marks one initial angle shared by two episodes. [Vector figure](artifacts/geometric/verification/pendulum_demonstrations.pdf)

## Initial conditions and split

The generator draws 45 angles independently and uniformly from $[0.35,0.45)$ rad relative to upright. Every initial angular velocity is zero. NumPy seed `20261120` spawns independent random streams for drawing the angles and permuting the groups for the split. Episode IDs $2g$ and $2g+1$ share the initial condition for group $g$. They always stay in the same split. [Saved original manifest](artifacts/geometric/data/pendulum_recovery/manifest.json)

| Split | Initial angles | Episodes | Applied commands | Realized initial angle range (rad) |
|---|---:|---:|---:|---:|
| Train | 20 | 40 | 3,200 | 0.350942–0.445365 |
| Validation | 5 | 10 | 800 | 0.375826–0.444026 |
| Test | 20 | 40 | 3,200 | 0.352433–0.449643 |
| Total | 45 | 90 | 7,200 | 0.350942–0.449643 (20.11°–25.76°) |

## Dynamics and control

The simulator evolves angle $\theta$ in radians and angular velocity $\omega$ in rad/s. Upright is $\theta=0$. Gravity accelerates a positively tilted pendulum away from upright. Viscous damping opposes motion. One scalar motor torque $u$ acts at the pivot, with limits $[-8,8]$ in native simulator units. With $\Delta t=0.1$ s, the semi-implicit Euler step is

$$
\omega_{k+1}=\omega_k+\Delta t\left(9.81\sin\theta_k-0.15\omega_k+u_k\right),
\qquad
\theta_{k+1}=\theta_k+\Delta t\,\omega_{k+1}.
$$

The simulator uses a unit coefficient for torque in angular acceleration. It specifies gravity and damping through the coefficients above. The demonstrations use deterministic dynamics and exact angle measurements. The applied torque comes entirely from the expert.

Each expert observes the full simulated state, cancels the gravity and damping terms, and adds proportional and derivative feedback toward the upright state at rest. With these gains it applies

$$
u_k=\operatorname{clip}\left(-9.81\sin\theta_k+0.15\omega_k-k_p\theta_k-k_d\omega_k,\,-8,\,8\right).
$$

Even episode IDs use $(k_p,k_d)=(4,4)$ and odd IDs use $(6,5)$. The recorded torque spans **−6.961722 to −0.000015721**. All 7,200 commands lie strictly inside the limits, so the realized expert angular acceleration is $-k_p\theta_k-k_d\omega_k$. The most negative velocity reached was −0.346120 rad/s with gains (4,4) and −0.424535 rad/s with gains (6,5). Across all 90 episodes, the final angle spans $1.7635\times10^{-6}$ to $1.1250\times10^{-5}$ rad. Large deflections, negative starting angles, positive torques, and deliberate disturbances therefore have no coverage in the original demonstrations.

## What learning and evaluation see

The float64 arrays contain **81 measured angles** ($k=0,\ldots,80$) and **80 applied torques** ($k=0,\ldots,79$) per episode. Command $u_k$ advances the state from clock $k$ to $k+1$. The last angle is measured at 8.0 s. Velocity can be recovered for $k\ge1$ as $(\theta_k-\theta_{k-1})/\Delta t$. The expert gains and group ID are episode metadata. The learned policy and learned dynamics models receive two angles and the previous applied torque, normalized using only the 40 training episodes. A dynamics model also receives the current candidate action. The first complete history is at $k=1$. [History and normalization](src/rechunk/geometric/data.py) · [Dynamics fitting](src/rechunk/geometric/models.py)

The pilot policy predicts **16 commands** (1.6 s) and normally executes **4** (0.4 s) before replanning. Its original supervised windows start at $k=1$ and $k=4,8,\ldots,64$, giving 17 complete windows per episode and 680 across the training set. The archived recording extends through $k=80$ regardless of when the expert first approaches upright. [Policy window construction](src/rechunk/geometric/policies.py) · [Pilot settings](configs/geometric/pendulum_pilot.yaml)

Development recovery evaluation uses validation starts. Final evaluation holds out the test groups. In the pilot protocol each evaluation case schedules one four-command pulse starting at step 4, 8, or 12. It adds a fixed bias chosen from $\{-0.5,-0.25,0,0.25,0.5\}$ to the policy commands, then clips each applied torque to the legal interval. The zero-bias condition supplies nominal rollouts. Recovery requires ten consecutive measured states within $|\theta|\le0.02$ rad and $|\omega|\le0.05$ rad/s after the pulse, with no fall. The simulation stops at $|\theta|\ge\pi/2$ or at clock 80. These pulse cases are separate evaluation trajectories. [Evaluation protocol](src/rechunk/geometric/evaluation.py) · [Pulse and horizon settings](configs/geometric/defaults.yaml)

## Reproduce the figure

Run these commands from the repository root. Preparation reuses a verified existing archive. The plotting script reads the saved original demonstrations and split, checks their hashes and writes a PNG and a PDF.

```bash
uv run --locked python -m rechunk.geometric prepare --task pendulum_recovery --root artifacts/geometric
uv run --locked python scripts/plot_pendulum_demonstrations.py --root artifacts/geometric
```

The manifest hash for the archive used here is `a892cefcded2f73e9ecd289e45d95d68ef727c38db49218a562ad563d17d16f7`. The two array hashes, all split memberships, initial conditions, controller gains and training normalization statistics are available in the manifest. [Original manifest](artifacts/geometric/data/pendulum_recovery/manifest.json) · [Plotting script](scripts/plot_pendulum_demonstrations.py)
