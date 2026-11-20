# World models and corrective teachers

All learned transitions operate at the native 0.1 s control interval. A model receives the last L measured observations, L−1 issued commands and the next native command. Policies use the same pose encoding. Each bootstrap member fits its own resample of whole training episodes. Its identity stays fixed through a rollout. The central ensemble option selects the single member with the lowest validation forecast error. The standalone state model can also serve as central predictor with a separately fitted ensemble for disagreement.

The residual SiLU MLP predicts four standardized linear-coordinate increments. For Push-T it additionally rotates the input unit orientation by a predicted angular increment. The optional probabilistic head uses diagonal Gaussian linear-coordinate losses and a von Mises angular likelihood. The training objective unrolls the requested number of native transitions without inserting true intermediate observations. The toy linear reference fits an affine delta model to measured train-only transitions. Its design contains normalized current state, normalized command and a bias. The diagnostics persist design rank, singular values and condition number. Analytic toy coefficients live in a distinct evaluation-only reference.

## Visual representations

The scratch LeWM adaptation trains a compact convolutional encoder that retains spatial layout and a causal action-conditioned latent predictor. The loss combines action-conditioned latent prediction with SIGReg. Per-time unit random projections compare the empirical characteristic function against the standard Gaussian using 17 quadrature points on [0,3], a Gaussian window and an Epps–Pulley batch-size multiplier. By default this implementation samples 128 projections, compared with 1024 in the source. A separate pose MLP learns from real training-frame embeddings using stopped encoder gradients. Every validation interval measures the recursive decoded forecast from actual starting frames. The chosen checkpoint minimizes average normalized validation pose RMS over the evaluation horizon. A visual teacher retains its own predicted latent context across the prefix, optimization and follow-through. [LeWM source at the adapted revision](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac)

The generic-image-pretraining comparator freezes DINOv2 ViT-S/14, trained with LVD-142M, including its patch embeddings. A fixed pooled 2×2 patch grid supplies latent targets. The action-conditioned dynamics predictor and pose readout train on the same permitted Push-T episodes as the scratch model. The fixed grid and compact action-conditioned MLP reduce computation relative to the original patch-token transformer. Use the optional dependency group `generic-pretraining`. The exact repository revision in the model configuration pins the encoder and its fixed image preprocessing. This group has a separate configuration. [Encoder weights](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [DINO-WM source](https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c) · [JEPA-WMs source](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0)

Real and recursively predicted images in the visual review are decoded with one frozen, train-only linear ridge RGB readout per encoder checkpoint. The saved case includes held-out real-frame reconstruction MSE and pose errors beside autoregressive RGB and pose errors. Recorded camera images and learned renderings have separate panels.

## Counterfactual targets

The teacher tracks the full terminal history and the following L_f observations. It averages over coordinates and observation times and penalizes the mean over B of the squared Euclidean standardized command change. The rejoining score G excludes the edit penalty. The unchanged expert initialization participates as a candidate in every solver. For gradient optimization, native-unit projected Adam uses the same fixed predictor at every iteration. CEM uses a local seeded generator and includes both the expert initialization and the current incumbent in each population. First project onto the native action set, then move toward the legal reference along the connecting segment until the per-step edit falls within its Euclidean ball. Convexity keeps every point on this segment legal. The projection is a feasible retraction; it need not return the nearest point of the intersection.

Support queries index paired histories and next commands from complete measured training transitions and include the history commands in their matched temporal slots. For each indexed point and query, concatenate normalized features, then divide the Euclidean distance by the square root of the dimension. Validation pairs query the training index. A versioned calibration stores numerical support limits and, when enabled, per-horizon ensemble spread limits. The ensemble rolls the entire prefix separately in each member. Its gain compares optimized and unchanged continuations from that same member’s own post-prefix history. Batches of candidate actions never introduce measured simulator outcomes into training.

The teacher logs overlapping rejection reasons and sequential surviving counts. Its support rule checks all issued prefix, corrective and follow-through commands on the corresponding predicted histories. Intermediate trials carry separate support diagnostics for sampled iterations. For the toy, collision clearance is measured on swept predicted segments and workspace bounds include the robot radius. Near-zero unchanged error is reported as `already_adequate`. A failed solver search cannot certify that a feasible rejoin is impossible.

Both solvers record forward transition counts. Adam additionally reports transition-equivalents differentiated through in the backward pass. Runtime includes optimizer overhead. Peak RSS and CUDA memory are process high-water marks. Signal checkpointing occurs after the current optimizer update. Restarts restore the exact optimizer and RNG states, model and dataset identities, and validation-cohort definition. Floating-point nondeterminism can arise from hardware and kernels on other accelerators.

## Executed state sensitivity screen

The dedicated one-seed Push-T screen ran seven 1,800-update state MLP fits, one axis at a time. For each of the 40/90/full nested sets it fitted a separate normalizer and learned all coefficients on that subset. The 72 fixed validation anchors span all ten validation episodes. Ten-step error for L=2 and L=8 was 19.44 and 16.32 block units respectively, with 10.57° and 8.28° angular error. Pusher error rose from 0.72 to 1.49 native units. Rollout supervision lengths of 1, 2 and 4 yielded block errors of 18.96, 19.44 and 19.47. The report includes all seven learning curves, native forecast curves and nine matched-checkpoint MP4/GIF pairs. [Screen report](../artifacts/reports/pusht-state-local-screen-v1-3d359bb44858/index.html) · [Frozen screen manifest](../artifacts/manifests/pusht-state-local-screen-v1-3d359bb44858/plan.json)

```bash
uv run --frozen python -m rechunk.models.screen plan
uv run --frozen python -m rechunk.models.screen fit
uv run --frozen python -m rechunk.models.screen report
```

## Executed generic-pretraining pilot

A separate one-seed comparator used 160 updates, batch size 8, native-step L=2 and the original 185 training episodes. It downloaded the official generic DINOv2 ViT-S/14 encoder. The safetensors SHA-256 is `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`. The task-specific predictor and pose readout used random initialization. At ten commands, the 24 fixed cases yielded episode-weighted mean pusher error 71.63, block error 44.81 and angular error 41.50°. Decoding the corresponding real held-out frames gave errors of 51.21, 32.56 and 41.81°. The inaccurate observation readout limits interpretation of the latent prediction result. No secondary corrective students were trained on this comparator. [Generic-feature report and clips](../artifacts/reports/generic_image_pretraining/generic-dinov2-feature-pusht-v1-456589df22a1/index.html) · [Pretraining manifest](../artifacts/manifests/generic-dinov2-feature-pusht-v1-456589df22a1/plan.json)

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/rechunk-generic-venv
uv run --frozen --extra generic-pretraining python -m rechunk.models.generic_pilot plan
uv run --frozen --extra generic-pretraining python -m rechunk.models.generic_pilot fit
uv run --frozen --extra generic-pretraining python -m rechunk.models.generic_pilot report
unset UV_PROJECT_ENVIRONMENT
```

## Visual forecasts and empirical reliability

For each scratch visual checkpoint, compare recorded RGB, decoded held-out real features and decoded recursive predictions. The nine clips share a case list fixed before viewing forecast metrics. The separate reliability analysis excludes each query's reference episode when estimating validation-calibrated 90th-percentile central error within spread bins. Physical frequencies are also grouped by source, native lead, reference motion phase and command distribution. These diagnostic envelopes never influence label acceptance. [Scratch visual gallery](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/visual_review/index.html) · [Physical reliability](../artifacts/reports/pilot-63fcf6f1f574/pusht/s17/reliability/index.html)

```bash
uv run --frozen python -m rechunk.models.visual_review --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json
uv run --frozen python -m rechunk.models.reliability --plan artifacts/manifests/pilot-63fcf6f1f574/plan.json
```
