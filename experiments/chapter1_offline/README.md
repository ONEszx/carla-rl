# Chapter 1 — Representation-guided offline Diffusion Q-Learning

Chapter 1 is a stable experimental boundary. Its canonical implementation remains under `example/`; formal protocols, aggregation utilities, and paper-ready outputs are maintained here.

## Method matrix

| Variant | Representation | Priority replay |
|---|---|---|
| `baseline` | no | no |
| `encoder_only` | yes | no |
| `full` | yes | yes |

## Canonical entry points

- Representation training: `example/representation/train_representation.py`
- Offline policy training: `example/train_diffusion_ql_priority.py`
- Ablation runner: `example/run_ablation.py`
- CARLA evaluation: `example/run_dql_in_carla.py`
- Same-world multi-method evaluation: `experiments/chapter2_online/compare_methods_same_world.py`

## Reproduce offline training

The completed formal configuration uses 100 epochs 脳 1,000 updates, batch size 128, and seed 0.

```powershell
python example/train_diffusion_ql_priority.py `
  --ablation full `
  --data_path data/easycarla_offline_dataset.hdf5 `
  --encoder_ckpt result/optimized_v2_20261129/representation/encoder_final.pth `
  --priority_path result/optimized_v2_20261129/representation/priority_scores.npz `
  --encoder_feature_mode raw_plus_latent `
  --priority_power 1.0 `
  --priority_uniform_mix 0.5 `
  --priority_warmup_epochs 5 `
  --num_epochs 100 --steps_per_epoch 1000 --batch_size 128 `
  --lr 3e-4 --discount 0.99 --tau 0.005 --eta 1.0 `
  --beta_schedule vp --n_timesteps 5 --seed 0 `
  --output_dir result/optimized_v2_20261129/full
```

Use `--ablation encoder_only` without `--priority_path` for the representation ablation. The raw-state baseline is stored in `example/params_baseline`.

## Formal CARLA evaluation

Load the intended map once, then evaluate all methods in the same world:

```powershell
python experiments/chapter2_online/compare_methods_same_world.py `
  --method baseline=example/params_baseline:100 `
  --method encoder_only=result/optimized_v2_20261129/encoder_only:100 `
  --method full=result/optimized_v2_20261129/full:100 `
  --num_episodes 3 --max_steps 300 --seed 123 --device cpu `
  --number_of_vehicles 0 `
  --output_dir outputs/chapter1_offline/formal/town10_seed123
```

Repeat with seeds 321 and 777, and repeat after loading Town03. Aggregate one map with:

```powershell
python experiments/chapter1_offline/aggregate_formal_results.py `
  --input_dirs outputs/chapter1_offline/formal/town10_seed123 `
               outputs/chapter1_offline/formal/town10_seed321 `
               outputs/chapter1_offline/formal/town10_seed777 `
  --output_prefix outputs/chapter1_offline/formal/town10_reproduced
```

Generate the formal figure:

```powershell
python experiments/chapter1_offline/plot_formal_results.py `
  --town10 outputs/chapter1_offline/formal/town10_aggregate.json `
  --town03 outputs/chapter1_offline/formal/town03_aggregate.json `
  --language zh `
  --output_dir outputs/chapter1_offline/formal/separated
```

See `FORMAL_RESULTS.md` for the complete protocol, tables, limitations, and thesis-safe claims.

## Boundary consumed by Chapter 2

Chapter 2 consumes only:

- `actor_<id>.pth` and `critic_<id>.pth`;
- optional `encoder_rl_<id>.pth` / `encoder_rl.pth`;
- the fixed offline HDF5 replay dataset.

Do not move completed Chapter-1 result directories during Chapter-2 development.

## Training-dynamics figure

Generate the paper-ready separated training curves (English or Chinese):

```powershell
python experiments/chapter1_offline/plot_training_dynamics.py `
  --baseline example/params_baseline/training_history_baseline.npz `
  --encoder_only result/optimized_v2_20261129/encoder_only/training_history_encoder_only.npz `
  --full result/optimized_v2_20261129/full/training_history_full.npz `
  --representation_log result/optimized_v2_20261129/representation/training_log.txt `
  --language en `
  --output_dir outputs/chapter1_offline/formal/separated
```

Use `--language zh` for thesis Chinese labels. The vector figure uses a thesis-style serif font stack and retains standard technical abbreviations such as BC Loss, Q-guidance, and Critic TD Loss. The figure body contains only experimental labels and results; protocol details and statistical limitations remain in `FORMAL_RESULTS.md`.

## Relative-advantage summary figure

Generate the thesis-facing improvement summary in English or Chinese:

```powershell
python experiments/chapter1_offline/plot_advantage_summary.py `
  --town10 outputs/chapter1_offline/formal/town10_aggregate.json `
  --town03 outputs/chapter1_offline/formal/town03_aggregate.json `
  --language zh `
  --output_dir outputs/chapter1_offline/formal/separated
```

The script creates two independent effect-size figures: the full method relative to Diffusion QL, and the incremental contribution of priority replay relative to representation only. Positive values indicate improvement; the reward trade-off in the other domain remains visible.
