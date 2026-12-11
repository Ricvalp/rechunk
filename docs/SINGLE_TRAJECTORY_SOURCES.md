# Push-T dynamics data and the single policy demonstration

The prepared expanded pool contains **18,718 unique physical episodes, 210 tracked initialization families and 2,242,827 measured transitions**. Of these episodes, 206 are archived human demonstrations. The FM imitation loader admits **only original episode 20**. Its 142 recorded commands include the final command that completes the task.

These are results of actual retrieval, conversion, native simulation and replay on 10 December 2026. A second conversion into a fresh directory, reusing verified raw downloads and the immutable DINO replay ledger, reproduced the episode count, aliases, data, split, normalizer, task and policy-demo digests. The expanded pool is under `artifacts/single_trajectory/expanded/data/`. The independent, smaller integration pool `smoke_data/data/` uses the 206 originals and 12 new simulator episodes.

## Source decisions

| Release | Available low-dimensional data | Expanded pool decision |
| --- | --- | --- |
| Diffusion Policy | 206 episodes, 25,650 pre-command records, 25,444 measured successors | Retain all 206. All complete prefixes reproduce the archive. |
| LeRobot | 206 episodes, 25,650 frames at 10 Hz. Its state field has two pusher coordinates. | Exclude the mirror. It has no recorded block pose. |
| DINO-WM `pusht_noise` | 18,685 sequences, 2,318,051 measured successors before compatibility checks | Match all sequences to 185 original reset families. Retain 18,500 noisy rollouts after removing 185 nominal control programs. |
| GPC `world_model_data` | 16 Zarr stores, 4,008 episodes, 449,816 measured successors | Exclude all stores. Contact dynamics differ after transforming the block origin into canonical coordinates. |
| Measured canonical collection | 12 new episodes of 96 commands each, including 816 contact-positive ticks | Retain all. Eight branch from recorded initializations and four use fresh seeded resets. |

The archive identifiers, pinned URLs, dataset card license fields and retained member hashes are in `downloads/inventory.json` beneath the source root. The LeRobot metadata check downloads its pinned `meta/info.json`. DINO-WM and LeRobot declare MIT. GPC declares Apache-2.0. The canonical archive URL and SHA-256 come from the historical data pipeline. The vendored simulator has its own MIT notice. The standard ZIP download has no separately verified data license declaration in this audit. Preserve the upstream notices on redistribution. [Standard archive](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip) · [LeRobot revision](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19) · [DINO-WM release](https://huggingface.co/datasets/gaoyuezhou/dino_wm/tree/d5c69e8fe60c3ed6b01d2f6e88fbfd66be078e57) · [GPC release](https://huggingface.co/datasets/han2019/gpc_pushT_data/tree/2e852997c3fc38e855353e232a9141b78a496470)

### Measured transition and contact clocks

Observation `o[t]` contains pusher XY, block-origin XY and block angle in radians. X increases rightward and Y increases downward in the rendered coordinates. The model uses a sine/cosine angle chart. The actually issued absolute XY target `a[t]` is in native pixels in the closed interval [0,512]. At 10 Hz, the engine executes ten 0.01-second physics updates with proportional gain 100 and velocity gain 20. The kinematic pusher radius is 15 px. The canonical T has a 120 × 30 px crossbar, 30 px stem width, mass 1 and moment 3000. Its center of gravity is shifted 45 px along the local Y axis. Direct engine inspection gave shape friction 0 for both block polygons and the pusher, zero gravity and space damping 0. The canonical legacy reset assigns position before angle and advances one physics substep. The original task terminates at coverage strictly above 0.95 or 300 native commands. Coverage is intersection area divided by goal area. [Canonical implementation](../src/rechunk/environments/original_pusht/pusht_env.py)

An episode with N usable transitions has N+1 measured observations and N issued actions in the **dynamics** loader. An archived final command without a measured successor contributes no dynamics target. Raw archives are kept intact. Collection includes the genuine post-command observation at termination. Training windows start at clock 1 or later for two measured poses and an issued previous command. There is no concatenation across episode boundaries.

Contact metadata is diagnostic. A positive native count means at least one collision callback during the preceding control tick, including possible wall contacts. Interpreting every positive count as pusher–block contact would overstate what the field establishes. Native observation zero can include reset-substep contacts. The official archive contact indicator disagreed with native replay at 694 recorded poses across the 206 demonstrations. Verified native flags are used where available. Unknown contact arrays are absent from the model API. Positions, past commands and periodic orientation are the only primary model inputs.

### DINO-WM conversion

Selective ZIP range retrieval transferred 169,708,046 bytes from the 2,785,304,515-byte archive. This read the central directory and state, absolute/relative command, pusher velocity and length files. Each extracted payload has a pinned SHA-256 and passes ZIP CRC validation. The upstream archive SHA-256 is recorded as published. Recomputing the whole ZIP checksum requires downloading the RGB members.

The arrays are padded to 246 rows. Each stored length defines the usable rows. Raw absolute actions already have pixel units. On all valid rows the converter checks that raw absolute minus measured pusher XY equals the raw relative command within 0.0001 px. The source interface with absolute actions divides the raw target by 100 before passing it to the upstream simulator, which multiplies by 100. Normalized training-loader commands never enter the canonical archive. The optional velocity field is pusher XY velocity. For four sequences its first ten post-command values matched direct Pymunk pusher velocities exactly. No complete block velocity or engine state is inferred from this field. The pinned source T has the canonical mass, moment and vertices. No alternate-shape file was present. [Source loader](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/datasets/pusht_dset.py) · [Source environment](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/env/pusht/pusht_env.py)

Every accepted sequence begins at a unique original reset. For each sequence the converter executes its commands from that reset in the canonical Pymunk 6.2.1 engine. It stops before the first raw out-of-bounds command, before the first successor disagreeing by more than 0.25 px on any coordinate or 0.001 rad in wrapped orientation, or immediately after native success/timeout. Accepted labels retain the measured upstream poses. Compatible leading transitions survive a later failed check.

| First stop reason | Episodes |
| --- | ---: |
| Reached source length | 17,652 |
| Canonical success | 166 |
| Raw command outside native bounds | 860 |
| First pose beyond compatibility caps | 7 |

These checks remove 78,934 unverified or ineligible suffix transitions before deduplication. Replaying a branch at a specific clock requires much tighter agreement, at most 0.0001 px and 0.000002 rad **throughout** the prefix. Source-level admission does not authorize an arbitrary mid-trajectory pose reset. Four additional nominal and 4-command perturbed probes used the pinned original DINO-WM environment with its own Pymunk 6.8.0. Maximum native-vs-archived pose discrepancy on these probes was 0.000023 px. Maximum cross-engine perturbed endpoint discrepancy was 0.000014 px and 0.000000087 rad. Representative probes supplement the all-episode canonical comparisons. They cannot establish agreement in every untested perturbed branch.

### GPC incompatibility

The Git adapter enumerated the pinned tree and fetched 19,192 low-dimensional blobs with Git object verification. The stores comprise the 500-episode domain18 baseline, **seven** 500-episode noisy sets with filenames spanning std 10 to 70, one boundary trajectory and seven long trajectories. The reported counts use each store's actual `episode_ends`. Pusher and block positions, angle, absolute action and contact count are present. Velocity arrays are absent from the selected schema. Source metadata does not identify a package version for the collection engine.

The supplied domain-18 YAML specifies a T with scale 30 and no obstacles. The source shape is recentered. To compare the same point on the T, use `x_c = x_g + 45 sin(theta)` and `y_c = y_g - 45 cos(theta)`. The upstream body has mass 2 and moment 5700. The geometry change also affects the center of gravity. After the coordinate conversion, 32 canonical probes across all stores used 4,591 commands. Maximum within-rollout error reached 341.30 px and 3.125 rad. Pusher alignment alone would miss this failure.

Four representative source-native replays used the published GPC class and domain-18 YAML with the repository's Pymunk 6.2.1 since upstream leaves Pymunk unpinned. Initial observed poses were reconstructed with angle-before-position assignment. A placeholder goal was supplied only for scoring because the low-dimensional stores omit the task goal and domain18 has zero obstacles. Their source pose discrepancies were under 0.000028 px. Replaying the same short perturbed commands in the canonical simulator already changed a recentered branch endpoint by up to 0.208 px and 0.00955 rad. Neither features nor training windows from GPC enter the primary pool. [GPC environment](https://github.com/han20192019/gpc_code/blob/a96146e568826ef46134f73c22fdf59a675e7264/diffusion_policy_training/pusht_env.py) · [Domain 18](https://github.com/han20192019/gpc_code/blob/a96146e568826ef46134f73c22fdf59a675e7264/domains_yaml/push_t.yml)

The source-replay subprocess extracts the checksum-verified upstream environment class and polygon helper. It adapts the Gym interface and skips RGB rendering. Reset, action conversion, PD substeps, collisions and scoring use the upstream methods. DINO-WM's Pymunk 6.8.0 is installed into the source cache, isolated from the locked canonical engine.

## Leakage prevention and split

State/control fingerprints compare complete episodes in periodic angle coordinates. The converter also checks matching family/length pairs in native units to cover mirrors on neighboring quantization bins and periodic sign boundaries. Complete nominal DINO command programs matching the same seeded original are removed even when floating-point perturbations amplify into small pose differences later in the rollout. A conflicting family for a matching fingerprint is an error. For DINO, all 18,685 initial five-component poses have exactly one canonical parent within the strict replay tolerances. The number of independent human demonstrations is 206.

All descendants inherit their parent family's split. The collector chooses a reset, controller stream and fixed mode before any policy evaluation. The original-family branches execute and record the full warm-up. Modes use smooth offsets to expert commands, branch/withdrawal/re-contact maneuvers and fresh exploratory approaches. Each step stores the actual projected command and the resulting observation. These extra simulations and their ancestry are separate from the human demonstrations.

| Dynamics split | Families | Human episodes | DINO noisy episodes | Newly measured episodes | Transitions | Known-contact ticks / ticks with contact labels | 16-command windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 168 | 165 | 14,700 | 10 | 1,794,046 | 722,330 / 1,677,829 | 1,556,330 |
| Validation | 21 | 21 | 2,000 | 0 | 254,149 | 94,492 / 224,871 | 221,842 |
| Test | 21 | 20 | 1,800 | 2 | 194,632 | 78,354 / 171,285 | 165,535 |

The PCG64 seed is 20261210. Groups are assigned 80/10/10 before any windows. The normalizer fits positions and absolute commands on all retained training episodes and is shared, with its digest, across policy conditions. The distinct historical 185/10/11 split is untouched. The full pool SHA-256 is `73b8dc10aad50f961c7583d7ffe803c234308eb0827a827c4ceceba0ca100673`.

## The selected demonstration

The selection rule takes the lowest eligible canonical training ID. Candidates must reproduce the archived poses, reach native success, have at least 49 measured poses, include both free and contact ticks, show at least 25 px translation and 15 degrees of orientation range. Across all original families, seven episodes reached native success, each on the final archived command. Full-prefix maximum replay errors across the 206 episodes were 0.0000153 px and 0.000000239 rad.

Episode 20 starts at approximately `[405,321,309.2134,405.8361,3.45297]`. Its first observed positive contact is at clock 22. Maximum displacement of the block origin is 181.08 px, unwrapped angle range 153.12°, and true final coverage 0.96613. Both the demonstration and 100 noisy descendants are in dynamics training. No descendant is admitted to imitation. `policy_demo.npz` preserves its raw arrays. `policy_demo_manifest.json` freezes its ID, selection rule, checksum, measured range, target range and ancestry. Imitation can use all 142 known targets, including the final command. Dynamics uses only 141 measured successors. At H=16 there are 127 valid stride-one imitation windows.

## Reproduce the data audit

These commands were run from the repository root with the locked environment.

```bash
export SDL_VIDEODRIVER=dummy
uv run --locked python -m rechunk.single_trajectory inventory --root artifacts/single_trajectory
uv run --locked python -m rechunk.single_trajectory download --root artifacts/single_trajectory
uv run --locked python -m rechunk.single_trajectory collect \
  --root artifacts/single_trajectory/collection_example --collection-episodes 3 --collection-steps 64
uv run --locked python -m rechunk.single_trajectory prepare \
  --root artifacts/single_trajectory/smoke_data --sources original collection
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python -m rechunk.single_trajectory prepare \
  --root artifacts/single_trajectory/expanded --source-root artifacts/single_trajectory \
  --sources original dino gpc collection
uv run --locked pytest -q tests/test_single_trajectory_data.py
```

Preparation publishes the converted arrays and all manifests atomically. Repeated preparation opens and verifies a completed pool. Use a fresh output directory for a different source list, seed or collection budget. Source-root and pool-root may differ, allowing several studies to share the raw cache. `RECHUNK_REPLAY_WORKERS` controls the number of CPU workers checking DINO episodes. Raw public sources and metadata are preserved. Existing downloaded data, the measured replay cache and all splits are usable locally once prepared.

For the expanded build, native accounting recorded 25,650 archived replay commands, 1,152 newly collected commands, 2,239,124 DINO verification commands, 4,591 canonical GPC probe commands, 320 paired DINO diagnostic commands and 220 paired GPC diagnostic commands. The separate three-episode CLI collector demonstration consumed 192 commands outside this pool. A cached build reuses verification rather than issuing these commands again.

Eight data tests passed, including conversion independent of image files, action scaling and alignment, padding and terminal rows, handed-off GPC frame conversion, wrapped-angle duplicate/family splits, local replay rejection, single-demo isolation, train-only normalization, two-engine-instance branch determinism and integrity of the validation split receipt.

## Adding measured local recordings

Pass `--sources original local` with any additional allow-listed public sources. Put a `downloads/local/manifest.json` beneath `--source-root`. Set `contract` to `pusht-abs-target-10Hz-L2-normalized-xy-sincos-14-v1`. Each item in `episodes` requires a unique `id`, a relative NPZ `file`, `sha256`, integer `reset_seed`, `parent_demo_id` (null for a genuinely fresh controller/initialization), and a provenance/license `notice`. NPZ fields are native measured `obs[N+1,5]`, actual `actions[N,2]`, and optional `contacts[N+1]`. Local trajectories pass finite-value, action-bound, full seeded replay and duplicate/family checks. Recordings lacking a trustworthy native reset cannot supply physical branches through this adapter. The supplied public sources did not require a speculative parent assignment or uncertain-lineage split.

## Verifying which bodies touched

The training archive retains the aggregate counts described above. For development-bank evaluation, `collision_audit.ObjectContacts` attaches a passive listener to the native post-solve callback. The listener invokes the original callback and tests the two actual shape bodies for identity with the pusher and the T. A second flag records wall contact. Concurrent object and wall contacts can both be true within a command's ten substeps. The disjunction must equal the engine's original positive-contact flag. Observations, velocities, rewards, coverage, clocks and the original contact counts were identical in two separately executed engines across a 130-command test exercising free, object-only, wall-only and simultaneous contact.

The independent audit restores the full prefix, executes the anchor's predecessor and replays each saved command. For perturbed-query and centered sensitivity branches it includes the actual perturbed K-command prefix and both signed action edits. It compares every measured pose and previous command with the original bank and fails on a mismatched physical trace. Archived rows have a separate status and require full-curve agreement at the strict reconstruction tolerance before receiving an object mask. An unverified archive row still contributes its measured poses to prediction error; its contact label is unknown. Original aggregate masks, case IDs and measurements are retained in the signed corrected bank. Demo phase labels are assigned from object contacts in an independent replay that includes the reset substep.

`banks/object_contact_audit.json` contains per-case, per-source and per-distribution counts and traces. `banks/object_development.json` contains the corrected rollout and sensitivity cohorts. Read-only verification checks both signed parents, every native mask timeline, object-or-wall agreement, case identity, and the complete corrected bank digest.

| Exercised development bank | Verified curves | Pose ticks in scored curves | Wall-only ticks previously labeled contact | Unverified archive curves | Independent audit commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| `smoke_release` | 468 | 7,382 | 0 | 0 | 25,654 |
| Expanded fixed panel | 1,565 | 25,602 | 32 | 1 | 91,826 |

The 32 wall-only ticks in the expanded panel belonged to archived DINO forecast windows. Every physical forecast and finite-difference sensitivity branch reproduced the saved aggregate flags. One archived forecast differed by 0.00011596 px, just above the 0.0001 px strict limit, so its object-contact strata are unavailable. The 32 ticks count occurrences in the scored curves, which share origins. The demo has no wall-only ticks and its development and final phase-clock selections agree with the aggregate-clock selections. Two collision-audit tests passed, including regeneration of perturbed queries, both signs of centered edits, chained native callbacks and rejection of a re-signed bank whose masks disagree with the independent audit.

```bash
SDL_VIDEODRIVER=dummy uv run --locked pytest -q tests/test_single_trajectory_collision.py
```
