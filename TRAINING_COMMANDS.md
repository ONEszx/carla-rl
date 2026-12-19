# Chapter 1 Training Commands

Run all commands from the project root:

```powershell
conda activate carlaenv
cd D:\pycharm\carla_code\part1\EasyCarla-RL
```

## 1. Representation model and novelty scores

```powershell
python example\representation\train_representation.py `
  --data data\easycarla_offline_dataset.hdf5 `
  --output_dir outputs\chapter1_offline\representation `
  --device cuda `
  --batch_size 256 `
  --num_epochs 5 `
  --max_batches_per_epoch 120
```

## 2. Offline smoke test

```powershell
python example\run_ablation.py `
  --variants baseline full `
  --seeds 0 `
  --num_epochs 2 `
  --steps_per_epoch 20 `
  --batch_size 128 `
  --device cuda
```

## 3. Formal five-variant ablation

```powershell
python example\run_ablation.py `
  --variants bc baseline encoder_only static_priority full `
  --seeds 0 1 2 `
  --num_epochs 100 `
  --steps_per_epoch 1000 `
  --batch_size 128 `
  --device cuda
```

## 4. Run the full method directly

```powershell
python example\train_diffusion_ql_priority.py `
  --ablation full `
  --data_path data\easycarla_offline_dataset.hdf5 `
  --encoder_ckpt outputs\chapter1_offline\representation\encoder_final.pth `
  --priority_path outputs\chapter1_offline\representation\priority_scores.npz `
  --output_dir outputs\chapter1_offline\ablations\params_full\seed_0 `
  --seed 0 `
  --num_epochs 100 `
  --steps_per_epoch 1000 `
  --batch_size 128 `
  --device cuda
```

## 5. External offline-RL baselines

Entry point: `experiments/chapter1_offline/expanded/train_external_offline.py`.
Supported method names: `td3bc`, `cql`, `iql`, and `rebrac`.

```powershell
python experiments\chapter1_offline\expanded\train_external_offline.py `
  --method td3bc `
  --data data\easycarla_offline_dataset.hdf5 `
  --output-dir outputs\chapter1_offline\external\td3bc\seed_0 `
  --seed 0 `
  --device cuda
```

## 6. CARLA evaluation

This command connects to CARLA and should be run only for closed-loop evaluation:

```powershell
python example\run_dql_in_carla.py `
  --ckpt_dir outputs\chapter1_offline\ablations\params_full\seed_0 `
  --num_episodes 5 `
  --max_steps 300 `
  --use_current_world `
  --device cuda
```

## 7. Rules

1. New checkpoints go under `outputs/chapter1_offline/`.
2. Old `example/params_*` directories are historical results only.
3. `full` and `static_priority` require a priority file aligned one-to-one with the current HDF5 data.
4. Run a smoke test before multi-seed formal experiments.
5. Do not run CARLA evaluation while only checking offline training code.
