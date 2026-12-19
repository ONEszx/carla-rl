# 第一章：基于状态表征与优先回放的离线强化学习

## 统一实验边界

第一章的离线数据采集、离线训练和闭环测试全部在 **CARLA Town03** 完成。
实验不包含 Town10、不做跨地图迁移，也不讨论跨地图泛化。所有闭环实验固定使用 **50 辆背景车辆、0 个行人**。

## 方法矩阵

| 变体 | 状态表征 | 优先回放 |
|---|---|---|
| `baseline` | 否 | 否 |
| `encoder_only` | 是 | 否 |
| `full` | 是 | 是 |

## 离线训练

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

## Town03 闭环测试

启动 CARLA 并加载 `Town03` 后，在同一个 Town03 世界中比较所有方法。
每个评估种子运行 3 个 episode，背景车辆固定为 50 辆。

```powershell
python experiments/chapter1_offline/compare_methods_same_world.py `
  --method baseline=example/params_baseline:100 `
  --method encoder_only=result/optimized_v2_20261129/encoder_only:100 `
  --method full=result/optimized_v2_20261129/full:100 `
  --num_episodes 3 --max_steps 300 --seed 123 --device cpu `
  --number_of_vehicles 50 `
  --output_dir outputs/chapter1_offline/formal/town03_seed123
```

将 `--seed` 分别改为 `321` 和 `777`，输出目录改为对应的 `town03_seed321`、`town03_seed777`，然后汇总：

```powershell
python experiments/chapter1_offline/aggregate_formal_results.py `
  --input_dirs outputs/chapter1_offline/formal/town03_seed123 `
               outputs/chapter1_offline/formal/town03_seed321 `
               outputs/chapter1_offline/formal/town03_seed777 `
  --output_prefix outputs/chapter1_offline/formal/town03_reproduced
```

## 图表

第一章正式图表只允许使用 Town03 数据，训练曲线为 100 个 epoch 点，闭环评估使用 3 个种子 × 3 个 episode。
原始数据、绘图代码和输出图统一放在 `outputs/chapter1_offline/figure_summary/`。

## 第二章接口

第二章只接收第一章在 Town03 上训练得到的 checkpoint 和离线 replay 数据，并继续在 Town03、50 辆背景车辆的条件下进行在线交互。
