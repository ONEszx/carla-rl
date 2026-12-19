from pathlib import Path
import numpy as np
import pandas as pd
root = Path(r'D:\pycharm\carla_code\part1\EasyCarla-RL')
out = Path(r'C:\Users\Administrator\Desktop\chapter1_critic_td_loss_data')
out.mkdir(parents=True, exist_ok=True)
sources = {
    'Diffusion_QL': root / 'example/params_baseline/training_history_baseline.npz',
    'Encoder_Only': root / 'result/optimized_v2_20261129/encoder_only/training_history_encoder_only.npz',
    'Full_Ours': root / 'result/optimized_v2_20261129/full/training_history_full.npz',
}
combined = []
with pd.ExcelWriter(out / 'critic_td_loss_raw_data.xlsx', engine='openpyxl') as writer:
    for name, path in sources.items():
        data = np.load(path)
        frame = pd.DataFrame({'epoch': data['epoch'].astype(int), 'critic_td_loss': data['critic_loss'].astype(float)})
        frame.to_csv(out / f'{name.lower()}_critic_td_loss.csv', index=False, encoding='utf-8-sig')
        frame.to_excel(writer, sheet_name=name[:31], index=False)
        combined.append(frame.assign(model=name)[['model', 'epoch', 'critic_td_loss']])
pd.concat(combined, ignore_index=True).to_csv(out / 'critic_td_loss_all_models.csv', index=False, encoding='utf-8-sig')
(out / 'README.txt').write_text('原始价值网络TD损失数据\n字段：model（模型）、epoch（训练轮次）、critic_td_loss（Critic TD Loss）。\n来源：EasyCarla-RL中三个training_history_*.npz文件。\n', encoding='utf-8')
print(out)
