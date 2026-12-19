# 第二章：Town03 内有限在线数据的高效利用

## 统一实验边界

第二章不研究跨地图泛化。它从第一章在 Town03 上训练得到的离线策略出发，在 **同一个 Town03** 中进行有限在线交互、数据筛选、在线更新和闭环评估。所有 CARLA 运行统一使用 **50 辆背景车辆、0 个行人**。

第二章解决的问题是：在已有离线策略基础上，在线交互预算有限时，如何优先保留和利用真正有价值的新片段，并提高在线训练效率和稳定性。

## 正式配置

- 地图：Town03；
- 背景车辆：50；
- 行人：0；
- 训练种子：0、1、2；
- 评估种子：123、321、777；
- 在线预算：每个训练种子 1000 个交互步；
- 闭环评估：每个训练种子、每个评估种子 3 个 episode，每个 episode 最多 300 步。

## 运行消融实验

```powershell
python experiments/chapter2_online/run_ablation.py `
  --ckpt_dir result/optimized_v2_20261129/full `
  --model_id 100 `
  --number_of_vehicles 50 `
  --online_epochs 5 --episodes_per_epoch 1 `
  --max_steps_per_episode 200 --updates_per_epoch 200 `
  --output_root outputs/chapter2_online/formal_ablations_v4
```

`run_ablation.py` 中的默认地图由 `train_adaptation.py` 使用的 CARLA 参数固定为 Town03。正式运行前确认 CARLA 当前世界为 Town03。

## Town03 闭环评估

```powershell
python experiments/chapter2_online/evaluate_adaptation.py `
  --ckpt_dir outputs/chapter2_online/formal_ablations_v4/full/seed_0 `
  --maps Town03 `
  --number_of_vehicles 50 `
  --num_episodes 3 --max_steps 300 `
  --seed 123 `
  --output_dir outputs/chapter2_online/formal_ablations_v4/town03_seed123
```

只允许使用 `Town03`。如果命令行传入其他地图，视为不符合论文正式协议。

## 结果和图表

第二章正式结果只报告 Town03，不再使用 `source_domain`、`other_domain`、Town10 retention 等旧命名。原始评估数据、训练历史和图表分别保存在：

```text
outputs/chapter2_online/formal_multiseed/
outputs/chapter2_online/formal_ablations_v4/
```

绘图脚本只接收 Town03 汇总文件，例如：

```powershell
python experiments/chapter2_online/plot_formal_results.py `
  --town03 outputs/chapter2_online/formal_ablations_v4/town03_aggregate.json `
  --language zh `
  --output_dir outputs/chapter2_online/formal_ablations_v4/separated
```

## 与第一章的衔接

第一章提供 Town03 离线训练得到的初始 Actor/Critic 和固定 replay 数据；第二章不更换地图，而是在 Town03 内产生新交互片段，并研究如何通过不确定性、新颖度、代价和 Actor/Critic 解耦提高有限在线数据的利用效率。
