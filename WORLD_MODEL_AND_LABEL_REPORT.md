# World models and corrective labels

pilot · pipeline seeds 17. The episode split is fixed across fitted components. A command spans 0.1 s. The central teacher uses the deterministic residual state model, with the training-only joint support index. Candidate selection and physical evaluation use separate artifacts. All tables use development conditions.

| condition | seed | training labels passed | accepted improved | rejected improved |
| --- | --- | --- | --- | --- |
| single_route | 17 | 139/256 | 37/37 | 26/27 |
| pusht | 17 | 79/256 | 16/19 | 28/45 |

## What the measurements cover

Episode counts refer to original physical trajectories. Forecast means weight source episodes equally. The fixed physical audit cohorts use generated baseline-reviser chunks. Optimizer gain is the decrease in normalized squared terminal-history plus follow-through discrepancy, excluding the edit penalty. Positive gain means closer physical rejoining. Each case starts from a fresh verified replay. Some branches end before the fixed horizon.

## single_route · seed 17

180 train, 10 validation, 10 test episodes. 9,143 measured training transitions. Dataset SHA-256 `b21ea4cf67c773c47df72bf2bc7fe519ea79a5f9445bd126b6166b2a2d08bf33`. [Episode IDs](artifacts/splits/single_route.json) · [Indexed gallery](artifacts/reports/pilot-63fcf6f1f574/single_route/s17/report/index.html)

### Recorded forecasts

Ten-command endpoint errors, in metres and metres per second. P90 is the window-level 90th percentile for position. The gallery gives every native horizon and phase, worst cases and denominators.

| predictor | position | velocity | P90 position | episodes | windows |
| --- | --- | --- | --- | --- | --- |
| state | 0.002019 | 0.00123 | 0.003553 | 10 | 79 |
| ensemble | 0.0015 | 0.0008928 | 0.002457 | 10 | 79 |
| persistence | 0.5756 | 0.3653 | 0.7251 | 10 | 79 |
| velocity | 0.207 | 0.3653 | 0.3141 | 10 | 79 |
| linear | 6.011e-08 | 3.173e-08 | 1.096e-07 | 10 | 79 |

Train-only linear reference design and conditioning. `{'rank': 7, 'features': 7, 'condition': 8.9955624341337, 'singular_values': [160.79732161343904, 156.88877610622737, 95.60881429278284, 43.55885174987955, 32.683327538768296, 29.771516190375564, 17.875182657094673], 'rows': 9143}`.

### Perturbations, frozen proposals and optimized commands

Each cell reports the median over cases with a measured ten-command endpoint. The k-nearest distance is the median case maximum along the actual reached trajectory and also includes cases truncated by termination. Fixed and smooth perturbations share directions and durations.

| commands | measured / selected | position | velocity | actual kNN | predicted kNN |
| --- | --- | --- | --- | --- | --- |
| F | 64/64 | 0.00197 | 0.001144 | 0.07947 | 0.07889 |
| R | 64/64 | 0.002669 | 0.003102 | 0.09304 | 0.09265 |
| optimizer | 64/64 | 0.002696 | 0.001411 | 0.1053 | 0.1053 |
| perturb-0-fixed | 64/64 | 0.002061 | 0.00123 | 0.07864 | 0.07862 |
| perturb-0.125-fixed | 64/64 | 0.002782 | 0.002689 | 0.1354 | 0.1359 |
| perturb-0.125-smooth | 64/64 | 0.0029 | 0.00227 | 0.143 | 0.1436 |
| perturb-0.25-fixed | 64/64 | 0.005709 | 0.005064 | 0.2374 | 0.2384 |
| perturb-0.25-smooth | 64/64 | 0.005 | 0.003769 | 0.257 | 0.2578 |
| perturb-0.5-fixed | 64/64 | 0.01183 | 0.00998 | 0.4639 | 0.4665 |
| perturb-0.5-smooth | 64/64 | 0.009367 | 0.007563 | 0.5281 | 0.5266 |
| unchanged | 64/64 | 0.002645 | 0.00217 | 0.09251 | 0.09238 |

### Production coverage and verified physical changes

139/256 training candidates passed, from 116/180 attempted source episodes. Accepted phases {'approach': 78, 'exit': 16, 'passing': 45}. Overlapping rejection counts {'joint_support': 95, 'ensemble_spread': 98, 'member_agreement': 2, 'already_adequate': 2, 'absolute_improvement': 3}. [Thresholds, sequential funnel and signed-margin record pointers](artifacts/synthetic_training/pilot-63fcf6f1f574/single_route/s17/labels/manifest.json).

| decision | attempted | comparable | physically improved | median predicted ΔG | median measured ΔG |
| --- | --- | --- | --- | --- | --- |
| accepted | 37 | 37 | 37 | 0.0006938 | 0.0007745 |
| rejected | 27 | 27 | 26 | 0.005017 | 0.006065 |

Gallery selection uses a seeded random case, median and largest measured improvements, largest predicted optimism, and the first rejection. [fixed random (case-018)](artifacts/development_diagnostics/pilot-63fcf6f1f574/single_route/s17/audit/case-018.json) · [median actual gain (case-019)](artifacts/development_diagnostics/pilot-63fcf6f1f574/single_route/s17/audit/case-019.json) · [largest actual gain (case-023)](artifacts/development_diagnostics/pilot-63fcf6f1f574/single_route/s17/audit/case-023.json) · [largest model optimism (case-021)](artifacts/development_diagnostics/pilot-63fcf6f1f574/single_route/s17/audit/case-021.json) · [first rejection (case-001)](artifacts/development_diagnostics/pilot-63fcf6f1f574/single_route/s17/audit/case-001.json).

The exact-equation reference improved 64/64 comparable physical branches under the same action/edit bounds. Median exact ΔG was 0.001591. Its commands were evaluation-only.

## pusht · seed 17

185 train, 10 validation, 11 test episodes. 22,793 measured training transitions. Dataset SHA-256 `8159651e053c0a1b556f63d22944026ec793073ef29e0c68a733775c3ec0366e`. [Episode IDs](artifacts/splits/pusht.json) · [Indexed gallery](artifacts/reports/pilot-63fcf6f1f574/pusht/s17/report/index.html)

### Recorded forecasts

Ten-command endpoint errors, in native Push-T coordinates and degrees. P90 is the window-level 90th percentile for position. The gallery gives every native horizon and phase, worst cases and denominators.

| predictor | position | block_position | angle_degrees | P90 position | episodes | windows |
| --- | --- | --- | --- | --- | --- | --- |
| state | 0.8498 | 15.75 | 8.888 | 1.434 | 10 | 92 |
| ensemble | 1.455 | 15.86 | 9.104 | 2.587 | 10 | 92 |
| lewm | 60.03 | 34.01 | 36.34 | 94.57 | 10 | 92 |
| persistence | 91.53 | 13.03 | 10.29 | 164.5 | 10 | 92 |
| velocity | 89.75 | 12 | 8.278 | 191.5 | 10 | 92 |

### Perturbations, frozen proposals and optimized commands

Each cell reports the median over cases with a measured ten-command endpoint. The k-nearest distance is the median case maximum along the actual reached trajectory and also includes cases truncated by termination. Fixed and smooth perturbations share directions and durations.

| commands | measured / selected | position | block_position | angle_degrees | actual kNN | predicted kNN |
| --- | --- | --- | --- | --- | --- | --- |
| F | 64/64 | 0.7128 | 11.05 | 4.423 | 0.1684 | 0.1747 |
| R | 64/64 | 0.7322 | 14.79 | 5.702 | 0.1822 | 0.1846 |
| optimizer | 64/64 | 0.7265 | 12.32 | 6.812 | 0.1791 | 0.1859 |
| perturb-0-fixed | 64/64 | 0.6994 | 11.29 | 7.618 | 0.1611 | 0.179 |
| perturb-10-fixed | 64/64 | 0.6912 | 11.99 | 7.828 | 0.1641 | 0.1784 |
| perturb-10-smooth | 64/64 | 0.6917 | 12.23 | 6.859 | 0.1701 | 0.181 |
| perturb-2-fixed | 64/64 | 0.701 | 11.37 | 7.674 | 0.1613 | 0.1792 |
| perturb-2-smooth | 64/64 | 0.6985 | 11.31 | 7.435 | 0.1611 | 0.179 |
| perturb-20-fixed | 64/64 | 0.6702 | 12.71 | 7.813 | 0.1725 | 0.18 |
| perturb-20-smooth | 64/64 | 0.6771 | 12.74 | 7.541 | 0.1811 | 0.1797 |
| perturb-5-fixed | 64/64 | 0.6968 | 11.51 | 8.114 | 0.1629 | 0.1776 |
| perturb-5-smooth | 64/64 | 0.6977 | 11.33 | 7.735 | 0.1624 | 0.1801 |
| unchanged | 64/64 | 0.7258 | 12.27 | 6.912 | 0.1798 | 0.1825 |

### Production coverage and verified physical changes

79/256 training candidates passed, from 74/185 attempted source episodes. Accepted phases {'sustained_contact': 27, 'free_motion': 32, 'rotation': 12, 'stationary': 2, 'contact_onset': 6}. Overlapping rejection counts {'relative_improvement': 172, 'terminal': 34, 'follow': 63, 'ensemble_spread': 8, 'member_agreement': 2}. [Thresholds, sequential funnel and signed-margin record pointers](artifacts/synthetic_training/pilot-63fcf6f1f574/pusht/s17/labels/manifest.json).

| decision | attempted | comparable | physically improved | median predicted ΔG | median measured ΔG |
| --- | --- | --- | --- | --- | --- |
| accepted | 19 | 19 | 16 | 0.0008048 | 0.000475 |
| rejected | 45 | 45 | 28 | 0.0006072 | 0.000199 |

Gallery selection uses a seeded random case, median and largest measured improvements, largest predicted optimism, and the first rejection. [fixed random (case-018)](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/audit/case-018.json) · [median actual gain (case-046)](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/audit/case-046.json) · [largest actual gain (case-061)](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/audit/case-061.json) · [largest model optimism (case-057)](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/audit/case-057.json) · [first rejection (case-001)](artifacts/development_diagnostics/pilot-63fcf6f1f574/pusht/s17/audit/case-001.json).

## Reproduction and open work

[Exact experiment DAG and caps](artifacts/manifests/pilot-63fcf6f1f574/plan.json) · [Original data and replay videos](artifacts/reports/data-review/index.html)
