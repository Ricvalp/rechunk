# Fixed demonstration datasets

Every task uses complete episodes as the independent data units. The manifests below were generated from the official Push-T archive and two separate deterministic toy collections. Preparation preserves observation and issued-command clocks. A row at time `t` has observation `o[t]` and command `a[t]`. Its observed successor under that command is row `t+1` of the same episode, when present. A causal length-L history ends with `o[t]` and its last issued command is `a[t−1]`. A forward target begins with `a[t]`. The last row contributes a command to a policy target when the whole chunk fits. It has no transition target.

## Push-T release

The archive SHA-256 is `63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9`. It contains `pusht/pusht_cchi_v7_replay.zarr` with 206 episodes and 25,650 rows at 10 Hz. The upstream code carries the Columbia Artificial Intelligence and Robotics Lab MIT license. The original archive contains no separate data license. This repository downloads it from the official host. [Release archive](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip) · [Upstream code license](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/LICENSE)

| Raw field | Shape | dtype | Observed range |
|---|---|---|---|
| `meta/episode_ends` | 206 | int64 | cumulative exclusive episode ends |
| `data/action` | 25650 × 2 | float32 | 12 to 511 |
| `data/img` | 25650 × 96 × 96 × 3 | float32 | 65 to 255 |
| `data/keypoint` | 25650 × 9 × 2 | float32 | 12.2014 to 521.068 |
| `data/n_contacts` | 25650 × 1 | float32 | 0 to 2 |
| `data/state` | 25650 × 5 | float32 | 0.000215591 to 510.958 |


Preparation checks every field for finite values and every RGB sample for exact equality after conversion to uint8. Recorded raster values range from 65 to 255. The memory-mapped uint8 image payload preserves all measured pixel values. State is pusher x/y, block reference x/y and block angle in radians. Commands are absolute pointer targets in a 512 × 512 workspace. The emitted command differs from the realized pusher location. No velocities, contact count or keypoints enter the state policy or state world model. The collector saves a frame and command before the call to `step`. The published collector stores the preceding step’s contact count, which makes row `t+1` the intended diagnostic proxy for command `t`. The pinned environment uses the ceil of accumulated collision points divided by ten physics substeps, including possible wall contacts. On the actual release, row `t+1` reproduced only 13 of 31 contact onsets in ten validation episodes. Row `t` reproduced 18 of 31. Neither offset is reliable as exact event ground truth. [Original proxy versus physically verified contact phases](docs/CONTACT_TIMING.md) [Collector](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/demo_pusht.py)

The wrapper uses the original Pymunk implementation at revision `5ba07ac6661db573af695b419a7947ecb704690f` with Pymunk 6.2.1. At each 10 Hz control tick it applies ten 0.01 s physics steps with PD gains 100 and 20. A projected target stays in [0,512]². Native success requires T-block coverage of the target T greater than 0.95. Native reward is coverage divided by 0.95 clipped to [0,1]. Evaluation records raw coverage and caps the episode at 300 ticks. The benchmark uses seeded `RandomState` and the legacy position-before-angle setting with a settling step. Its order matters because the block’s geometric origin differs from the center of mass. Its T consists of the upstream horizontal bar from x −60 to 60 and y 0 to 30, and stem from x −15 to 15 and y 30 to 120 in local coordinates. The goal pose is (256,256,π/4). Blue pusher, slate block and green goal are rendered at 512 pixels before resizing to 96. Orange annotations appear on a display copy. The pose-diagram T transform was compared with Pymunk local-to-world vertices on all 82 poses of validation episode 99 plus the goal, with maximum vertex difference 2.84e−14 display pixels. The diagram rounds the 6.33-pixel scaled pusher radius to six. [Original environment](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/env/pusht/pusht_env.py) · [Benchmark settings](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/config/task/pusht_image.yaml)

The released image task config caps the train subset at 90, and its dataset class fits normalization on the entire replay buffer. Here the normalizer fits only the selected training IDs. The split includes all 206 valid episodes. [Upstream loader](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/dataset/pusht_image_dataset.py)

## Toy collection

The two toy variants use disjoint seed ranges and independently draw starting states and trajectory parameters. Each has 200 demonstrations. Seeds 310000–310199 produced upper routes in `single_route`. Seeds 420000–420199 produced the balanced upper/lower routes in `two_routes` with upper for even episode IDs. All 400 seeds succeeded on the first attempt. Every final physical state reached the fixed goal (1.1,0) at speed below 1e−10 m/s with the required five-step hold. The final successor is stored in the collection ledger for feasibility verification. Training uses the same pre-command row convention as Push-T.

Position starts uniformly in [−1.20,−1.00] × [−0.09,0.09] m and velocity in [−0.06,0.09] × [−0.06,0.06] m/s. The controller draws nominal duration from 40 through 56 native commands and signed lateral amplitude of magnitude 0.39–0.65 m. For normalized time s it interpolates cubic Hermite endpoints with the sampled initial tangent and zero terminal tangent, adds a vertical arc equal to 16 times the signed amplitude times s²(1−s)², and uses a discrete inverse tracking command based on actual position and velocity. It checks the requested L2 norm and records each issued acceleration and realized state. Swept clearance subtracts the obstacle radius of 0.25 m and robot radius of 0.035 m from the closest point on the motion segment. Workspace exit includes the robot radius. Damping is 0.6/s, the command interval is 0.1 s, and the admissible acceleration norm is 2.5 m/s². Both datasets use these specified physical parameters unchanged.

## Split, windows and checksums

The fixed NumPy PCG64 permutation uses seed 20261120. Split boundaries use the floors of 90% and 5%. The 40- and 90-episode variants take prefixes of the training order and refit normalization. The table counts valid causal windows at L=2, H=16, K=4, B=4 and two follow-through ticks. The all-clock columns permit an anchor at any native row. The decision columns implement the actual policy and proposal schedule `t = 0, K, 2K, …` from each episode start. At a teacher anchor, the next decision occurs at `q=t+K`. Eligibility requires commands through `a[q+H−1]` and measured observations through `o[q+B+L_f]`. Policy rows include episode starts with the initial observation repeated and a masked zero command in normalized units. The teacher drops incomplete starts. Overlapping anchors are repeated views of the same demonstrations. The counts describe available examples before any model training, proposal subsampling or filtering.

| Task | Split | Episodes | Rows | Measured transitions | Policy windows, all clocks | Teacher windows, all clocks | Policy decisions | Teacher decisions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pusht | train | 185 | 22,978 | 22,793 | 20,203 | 19,278 | 5,116 | 4,746 |
| pusht | validation | 10 | 1,150 | 1,140 | 1,000 | 950 | 253 | 233 |
| pusht | test | 11 | 1,522 | 1,511 | 1,357 | 1,302 | 345 | 323 |
| single_route | train | 180 | 9,323 | 9,143 | 6,623 | 5,723 | 1,724 | 1,364 |
| single_route | validation | 10 | 506 | 496 | 356 | 306 | 93 | 73 |
| single_route | test | 10 | 513 | 503 | 363 | 313 | 97 | 77 |
| two_routes | train | 180 | 9,370 | 9,190 | 6,670 | 5,770 | 1,739 | 1,379 |
| two_routes | validation | 10 | 567 | 557 | 417 | 367 | 109 | 89 |
| two_routes | test | 10 | 501 | 491 | 351 | 301 | 93 | 73 |

All arrays passed the structural and finite-value checks. There were no identical complete observation-and-command episode sequences, no missing fields and no exclusions. Each task’s published metadata includes array checksums, actual lengths, raw schema and split IDs. A local normalized observation concatenates train-standardized linear variables with sin and cos of block angle for Push-T. Each issued command coordinate uses its training mean and population standard deviation with a minimum scale of 1e−6. Angular errors use the wrapped angular difference. Subset-specific normalization and split hashes bind checkpoints to the applicable split.

### pusht

Dataset `8159651e053c0a1b556f63d22944026ec793073ef29e0c68a733775c3ec0366e`  
Split `f156ea545e196fa2d56412d5aa84a548606c3319633ea850342c93fbf931b3be`  
Normalizer `a408900713f6188a983122854b3d1e38ebd141fcbee247ec5c240bf7e8024e69`. [Full inspection and episode lengths](artifacts/original_data/pusht/inspection.json) · [Ordered episode IDs](artifacts/splits/pusht.json)

Episode lengths in ID order from zero

```text
161 118 141 159 159 157 69 169 80 134 188 149 140 125 107 153 126 102 86 75
142 115 109 110 98 133 158 112 107 115 84 95 148 120 142 143 142 121 186 99
139 73 136 118 127 152 83 109 138 83 69 73 136 173 205 106 105 83 118 122
60 150 67 140 103 166 67 104 90 150 186 134 148 112 118 98 89 122 176 70
117 113 94 139 80 111 104 115 81 138 109 101 78 64 67 107 190 111 68 82
117 92 114 141 137 75 126 197 112 145 131 98 71 149 165 97 178 116 102 121
65 137 119 205 148 159 171 141 96 156 152 183 155 131 123 103 125 92 186 105
112 186 122 146 133 167 103 162 78 137 113 152 154 97 99 94 90 114 105 94
147 137 161 76 126 193 105 140 85 134 130 115 78 131 246 146 89 127 148 155
170 107 56 139 229 64 92 145 105 160 204 159 185 125 95 100 105 167 125 153
167 92 167 150 133 49
```

### single_route

Dataset `b21ea4cf67c773c47df72bf2bc7fe519ea79a5f9445bd126b6166b2a2d08bf33`  
Split `da6671d54cd39af6bff61c3bd52f2fd428fce46e01eef7d822c4e4a4d1d064b5`  
Normalizer `9fbf70650ad108041963f858bb7707618586efd24db393f5d7beb74e33b58b5e`. [Full inspection and episode lengths](artifacts/original_data/single_route/inspection.json) · [Ordered episode IDs](artifacts/splits/single_route.json)

Episode lengths in ID order from zero

```text
47 48 54 59 59 47 59 56 56 50 47 44 49 45 51 57 55 51 44 44
46 51 56 47 44 58 49 56 52 52 55 49 52 50 59 45 52 48 56 57
59 56 55 54 48 52 59 55 45 54 46 58 59 50 56 49 50 54 53 52
44 54 47 51 48 58 55 56 52 55 46 56 44 46 54 48 45 53 55 57
51 53 44 53 57 47 56 48 50 45 51 54 52 45 46 47 58 48 52 50
52 45 50 49 44 58 59 51 53 47 48 49 52 54 47 46 60 44 56 56
45 54 45 44 45 50 55 44 49 56 56 57 45 45 47 46 57 58 56 58
59 58 50 49 46 53 59 51 55 47 56 58 57 50 45 58 54 58 57 54
49 55 44 53 59 59 53 46 56 60 50 49 53 47 58 51 52 56 60 44
55 58 56 45 45 44 50 54 50 57 55 55 48 47 55 59 48 44 49 57
```

### two_routes

Dataset `996d5741a083459e84f90bf09f11d844d7e99a40608c8366d3198884bc11f2e8`  
Split `408655aedc1fb0b407741c84d28c0b8e1d46a8ca76c7aac1b9a219cef17a00de`  
Normalizer `f58f5685ce6fc6dd03374c76322a5b1a6e58e7538450c3a1a4c3dab5edda8b9e`. [Full inspection and episode lengths](artifacts/original_data/two_routes/inspection.json) · [Ordered episode IDs](artifacts/splits/two_routes.json)

Episode lengths in ID order from zero

```text
56 49 44 46 52 55 53 52 57 51 56 55 52 55 59 45 54 48 51 44
51 59 58 60 48 45 52 58 56 56 49 44 49 48 56 53 57 49 58 59
50 56 49 49 54 59 51 50 52 44 55 55 57 57 53 49 60 51 59 49
58 53 47 47 47 59 57 49 49 52 56 56 45 45 58 48 59 44 49 44
59 53 51 45 51 49 53 59 59 52 44 48 50 54 59 48 59 60 54 57
45 58 54 52 48 48 52 59 46 59 59 52 59 53 54 50 49 56 55 55
55 46 49 52 56 55 53 49 50 53 55 45 57 48 56 54 51 53 53 56
60 46 45 52 53 51 56 44 52 47 53 44 50 54 47 57 44 47 48 53
51 49 49 58 57 48 52 48 47 48 58 54 48 53 57 59 46 58 45 57
44 45 45 59 59 56 45 55 51 56 58 45 44 48 55 50 55 57 59 54
```

## Measured replay and rendering checks

Each validation episode underwent two independent reconstructions of its entire measured trajectory, with rendering enabled in one. A probe after the midpoint anchor ran in disposable engines. The study rebuilds the original branch by replaying all pre-anchor issued commands from reset. This includes the physics engine’s contact evolution. Source A requires agreement with the recorded history through the probe as well as agreement between the two independent engines. Upstream collector code suggested the integer episode ID as a candidate reset seed. The checks below establish its validity on the validation trajectories. The frozen confirmation subsequently verified its own held-out cases in the separate final evaluation namespace. [Final Push-T contact replay and phase counts](docs/FINAL_CONTACT.md)

| Task | Recorded validation rows | Eligible episodes | Maximum coordinate discrepancy | Maximum angular discrepancy | Render-on/off velocity and reward differences | Verification native commands |
|---|---:|---:|---:|---:|---:|---:|
| pusht | 1150 | 10 / 10 | 1.5246e-05 | 2.3815e-07 rad | 0 | 2280 |
| single_route | 506 | 10 / 10 | 0 | 0 rad | 0 | 992 |
| two_routes | 567 | 10 / 10 | 0 | 0 rad | 0 | 1114 |

The Push-T position tolerance of 1e−4 native units permits a few float32 representable intervals near the edge of the workspace. Stored angular coordinates use a tolerance of 2e−6 rad. Independent simulator poses, linear/angular velocities and reward must match within 1e−9. The float64 toy threshold is 1e−12. Rendering preserves the control RNG state. Push-T replay reproduces poses within tolerance, while the rasterizer differs slightly from the archive. On validation episode 99, 0.38% of pixels differed in any channel over 82 matched images; mean absolute channel error was 0.084 on the 0–255 scale. The recorded RGB is used for all visual fitting. The gallery includes a common-clock playthrough and discrepancies for the first validation episode of each task, plus four training/validation examples chosen by routes, clearance, rotation or contact occupancy. The gallery records its selection rules and the commands actually used. [Open gallery](artifacts/reports/data-review/index.html)

## Reproduce

```bash
uv sync --frozen
uv run python -m rechunk.data prepare --task pusht
uv run python -m rechunk.data collect --task single_route
uv run python -m rechunk.data collect --task two_routes
for task in pusht single_route two_routes
do
  uv run python -m rechunk.data verify --task "$task"
done
uv run python -m rechunk.visualization.data_gallery all
```

Pass `--root` to point the commands at a different artifact directory. Run `python -m rechunk.data inspect --task pusht --train-limit 40` to create and inspect the nested 40-episode split. Once the replay captures exist, use `python -m rechunk.visualization.data_gallery render` to rebuild the six videos from their saved measured records and original images.
