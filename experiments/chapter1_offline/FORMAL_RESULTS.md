# Chapter 1 formal experimental protocol and results

## 1. Research question

Chapter 1 asks whether a compact driving-state representation and representation-derived priority sampling improve offline Diffusion Q-Learning in CARLA. The formal comparison isolates two additions:

1. **Representation**: normalize the 307-dimensional state and append a frozen 64-dimensional contrastive latent, producing a 371-dimensional policy input.
2. **Priority sampling**: after warm-up, draw half of each replay batch uniformly and half according to the representation-derived priority score.

The three evaluated methods are:

| Method | Policy input | Replay sampling |
|---|---|---|
| Diffusion QL baseline | raw 307-D state | uniform |
| Encoder-only | normalized raw 307-D + latent 64-D | uniform |
| Full | normalized raw 307-D + latent 64-D | 50% uniform + 50% priority |

## 2. Offline dataset

The exact HDF5 artifact used by the experiment is `data/easycarla_offline_dataset.hdf5`.

| Item | Value |
|---|---:|
| Transitions | 1,114,451 |
| State dimension | 307 |
| Action dimension | 3 (`throttle`, `steering`, `brake`) |
| Terminal transitions | 7,008 |
| Reward mean / std | 0.67453 / 9.39173 |
| Reward range | [-197.85986, 7.99841] |
| Cost mean / std | 0.17189 / 1.51120 |
| Cost range | [0, 21.27682] |
| Non-zero-cost transitions | 364,550 |
| Safety metadata | collision and off-road indicators in `info` |

The observation is the concatenation of ego state (9), lane information (2), LiDAR (240), nearby vehicles (20), and waypoints (36).

## 3. Representation learning protocol

| Hyperparameter | Value |
|---|---:|
| Raw state dimension | 307 |
| Latent dimension | 64 |
| Epochs | 5 |
| Batches per epoch | 120 |
| Total updates | 600 |
| Batch size | 256 |
| Learning rate | 1e-3 |
| Temperature | 0.07 |
| Temporal neighbor window | 5 |
| Device | CUDA |

The representation objective decreased monotonically:

| Epoch | Loss |
|---:|---:|
| 1 | 0.531167 |
| 2 | 0.327146 |
| 3 | 0.292619 |
| 4 | 0.274218 |
| 5 | 0.266187 |

The final normalized priority scores contain 1,114,451 entries with mean 0.525, standard deviation 0.27424, and range [0.05, 1.00]. The underlying raw score range is [0.04141, 13.174].

## 4. Offline Diffusion Q-Learning protocol

| Hyperparameter | Value |
|---|---:|
| Training seed | 0 |
| Epochs | 100 |
| Gradient updates per epoch | 1,000 |
| Total updates | 100,000 |
| Batch size | 128 |
| Actor learning rate | 3e-4 |
| Critic learning rate | 3e-4 |
| Discount factor | 0.99 |
| Target update coefficient | 0.005 |
| Q-learning weight (`eta`) | 1.0 |
| Gradient norm clip | 1.0 |
| Diffusion schedule | VP |
| Diffusion denoising steps | 5 |
| EMA decay | 0.995 |
| EMA start / interval | 1,000 / 5 updates |
| Encoder during RL | frozen |
| Feature mode | `raw_plus_latent` |
| Priority warm-up | 5 epochs |
| Priority power | 1.0 |
| Uniform/priority mixture | 0.5 / 0.5 |

All formal results use checkpoint 100. No checkpoint was selected using the formal CARLA test episodes.

## 5. CARLA evaluation protocol

- Maps: Town10HD_Opt (primary evaluation) and Town03 (map-transfer evaluation).
- Evaluation seeds: 123, 321, and 777.
- Episodes: 3 per evaluation seed, therefore 9 episodes per method per map.
- Episode horizon: at most 300 steps.
- Traffic: zero background vehicles and zero walkers.
- Evaluation device: CPU.
- Metrics: episode reward, accumulated safety cost, collision episode rate, off-road episode rate, and episode length.
- Fairness: methods in one evaluation run share the already-loaded CARLA world and the same evaluation seed.

The reported `Reward SD` and `Cost SD` below are episode-level standard deviations over the nine episodes. The model-training seed is not part of this variance estimate.

## 6. Formal results

### 6.1 Town10HD_Opt

| Method | Reward 鈫?| Reward SD | Cost 鈫?| Cost SD | Collision 鈫?| Off-road 鈫?|
|---|---:|---:|---:|---:|---:|---:|
| Diffusion QL baseline | 1153.16 | 186.54 | 3.66 | 7.38 | 11.11% | 0.00% |
| Encoder-only | 1491.45 | 159.18 | 0.46 | 0.44 | 0.00% | 0.00% |
| Full | **1544.95** | **52.58** | **0.24** | **0.22** | **0.00%** | **0.00%** |

Relative changes:

- Encoder-only versus baseline: Reward +29.34%, Cost -87.32%.
- Full versus baseline: Reward +33.98%, Cost -93.54%.
- Full versus encoder-only: Reward +3.59%, Cost -49.04%.

This result supports both contributions on the primary evaluation map: representation learning supplies the largest performance gain, while priority sampling produces an additional reward improvement and approximately halves the remaining cost.

### 6.2 Town03 map transfer

| Method | Reward 鈫?| Reward SD | Cost 鈫?| Cost SD | Collision 鈫?| Off-road 鈫?|
|---|---:|---:|---:|---:|---:|---:|
| Diffusion QL baseline | 911.99 | 704.68 | 6.08 | 8.77 | 11.11% | 11.11% |
| Encoder-only | **1227.46** | 712.90 | 1.16 | 1.07 | **0.00%** | **0.00%** |
| Full | 1189.55 | **657.44** | **0.55** | **0.56** | **0.00%** | **0.00%** |

Relative changes:

- Encoder-only versus baseline: Reward +34.59%, Cost -81.01%.
- Full versus baseline: Reward +30.43%, Cost -90.91%.
- Full versus encoder-only: Reward -3.09%, Cost -52.12%.

The transfer result must be stated as a trade-off: priority replay does not increase mean Town03 reward over encoder-only in this evaluation, but it reduces cost by approximately 52% and has lower episode-level reward variation. The defensible conclusion is **safer map transfer**, not universally maximal reward.

## 7. Supported conclusions

1. The learned representation is the dominant Chapter-1 improvement: it substantially improves reward and safety on both maps.
2. Priority sampling further improves the primary-map result and strongly reduces residual safety cost.
3. On Town03, priority sampling exchanges about 3% mean reward for about 52% lower cost relative to encoder-only.
4. Both representation-based variants remove the collision and off-road failures observed for the baseline in these 18 formal episodes per method.

## 8. Limitations

- Only **one trained model seed (seed 0)** currently exists for each Chapter-1 method. The three evaluation seeds measure rollout/spawn variability, not training variability.
- Nine episodes per map are sufficient for a formal preliminary comparison but not for a rare-event safety guarantee.
- Zero observed failures must not be interpreted as proof of zero collision probability.
- Town03 reward has high episode variance; the safety conclusion is stronger than the mean-reward ranking there.

## 9. Artifacts

- Machine-readable results: `outputs/chapter1_offline/formal/town10_aggregate.json` and `town03_aggregate.json`.
- Raw evaluation logs: `outputs/chapter1_offline/formal/town*_seed*/`.
- Canonical separated figures: `outputs/chapter1_offline/formal/separated/`. Source-domain, other-domain, training-dynamics, and effect-size plots are stored as independent SVG/PNG files.
- Representation log: `result/optimized_v2_20261129/representation/training_log.txt`.
- Final checkpoints: `example/params_baseline`, `result/optimized_v2_20261129/encoder_only`, and `result/optimized_v2_20261129/full`.

## Training-process figure

The formal four-panel training-process comparison is available in English and
Chinese as `outputs/chapter1_offline/formal/chapter1_training_dynamics_{en,zh}.svg`.
It overlays baseline, encoder-only, and full-method BC/Q-guidance/critic curves,
marks the start of priority replay, and separately reports representation
pretraining convergence. Experimental-protocol details are kept in the text rather than embedded as informal notes inside the figure.

## Relative-advantage visualization

`outputs/chapter1_offline/formal/chapter1_advantage_summary_{en,zh}.svg` presents
the full-method gain over Diffusion QL and separately isolates the incremental
priority-replay contribution. The Town03 reward trade-off is displayed as a
negative bar rather than omitted.
