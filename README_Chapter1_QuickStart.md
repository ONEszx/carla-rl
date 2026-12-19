# Chapter 1 Quick Start

This file documents the Chapter 1 offline-training, ablation, and CARLA-evaluation entry points. Offline training scripts do not start CARLA. CARLA is contacted only when `run_dql_in_carla.py` is explicitly executed.

## 1. Experiment pipeline

```text
Town03 offline dataset
      |
      +-- train_representation.py
      |       +-- encoder_final.pth
      |       +-- priority_scores.npz
      |
      +-- run_ablation.py
              +-- bc
              +-- baseline
              +-- encoder_only
              +-- static_priority
              +-- full (ours)

Offline checkpoint --> run_dql_in_carla.py --> common CARLA metrics
```

## 2. Environment

```powershell
conda activate carlaenv
cd D:\pycharm\carla_code\part1\EasyCarla-RL
```

## 3. Train the representation model and novelty scores

Entry point: `example/representation/train_representation.py`

```powershell
python example\representation\train_representation.py `
  --data data\easycarla_offline_dataset.hdf5 `
  --output_dir outputs\chapter1_offline\representation `
  --device cuda `
  --batch_size 256 `
  --num_epochs 5 `
  --max_batches_per_epoch 120
```

Outputs:

- `outputs/chapter1_offline/representation/encoder_final.pth`
- `outputs/chapter1_offline/representation/priority_scores.npz`
- `outputs/chapter1_offline/representation/training_log.txt`

`priority_scores.npz` must contain one aligned score for every transition in the current HDF5 dataset. Do not reuse an old partial-index priority file.

## 4. Run the five offline variants

Smoke test:

```powershell
python example\run_ablation.py `
  --variants baseline full `
  --seeds 0 `
  --num_epochs 2 `
  --steps_per_epoch 20 `
  --batch_size 128 `
  --device cuda
```

Formal experiment:

```powershell
python example\run_ablation.py `
  --variants bc baseline encoder_only static_priority full `
  --seeds 0 1 2 `
  --num_epochs 100 `
  --steps_per_epoch 1000 `
  --batch_size 128 `
  --device cuda
```

Default output layout:

```text
outputs/chapter1_offline/ablations/
+-- params_bc/seed_<seed>/
+-- params_baseline/seed_<seed>/
+-- params_encoder_only/seed_<seed>/
+-- params_static_priority/seed_<seed>/
+-- params_full/seed_<seed>/
```

## 5. Run one method directly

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

## 6. CARLA closed-loop evaluation

Run this only after the checkpoint has been verified. It connects to CARLA.

```powershell
python example\run_dql_in_carla.py `
  --ckpt_dir outputs\chapter1_offline\ablations\params_full\seed_0 `
  --num_episodes 5 `
  --max_steps 300 `
  --use_current_world `
  --device cuda
```

## 7. Meaning of the five variants

| Variant | Representation feature | Priority sampling | Schedule |
|---|---:|---:|---|
| `bc` | no | no | behavior cloning |
| `baseline` | no | no | original Diffusion-QL |
| `encoder_only` | yes | no | uniform sampling |
| `static_priority` | yes | yes | priority from epoch 1 |
| `full` | yes | yes | uniform first, then gradual priority |

`full` is the complete Chapter 1 method. Its sampling distribution is:

\[
P_i(e)=(1-\lambda_e)\frac{1}{N}+\lambda_e p_i.
\]

The first epochs use uniform replay; `lambda` then increases gradually.

## 8. 缁樺浘瑙勮寖涓?Windows 绋冲畾鎬?
璁烘枃鍥剧粺涓€閬靛惊浠ヤ笅绾﹀畾锛?
- 榛樿涓嶅湪鍥惧唴宓屽叆鏍囬锛屽浘鎰忕敱鏂囦欢鍚嶅拰璁烘枃鍥鹃璇存槑锛?- 閲囩敤鍏嬪埗閰嶈壊銆佺█鐤忕綉鏍笺€佹槑纭潗鏍囪酱鍜屽浘渚嬶紱
- 浼樺厛淇濆瓨 SVG 鐭㈤噺鍥撅紝鍚屾椂鐢熸垚 PNG 棰勮锛?- 涓嶅湪缁樺浘鑴氭湰涓緷璧?CARLA锛屼篃涓嶅惎鍔?CARLA锛?- 缁樺浘鑴氭湰涓嶇洿鎺ュ鍏?`matplotlib.pyplot`銆傞」鐩湪 Windows/VSCode 涓浘鍑虹幇 `0xc06d007e`锛屽洜姝ら噰鐢?`experiments/publication_svg.py` 鐩存帴鐢熸垚 SVG锛屽啀鐢?`plot_scripts/plot_runtime.py` 浣跨敤鐙珛鐨?headless Chrome/Edge profile 杞崲 PNG锛?- 鑻ョ郴缁熸病鏈?Chrome/Edge锛孲VG 浠嶄細姝ｅ父鐢熸垚锛孭NG 浠呮彁绀鸿烦杩囷紝涓嶅奖鍝嶅疄楠屾垨璁粌锛?- 闇€瑕佺粯鍥炬椂浼樺厛浣跨敤褰撳墠鐜鐨?Python 瑙ｉ噴鍣紝骞剁‘璁よ剼鏈緭鍑轰腑鐨?`[Plot] saved` 淇℃伅锛屼笉瑕佸湪 VSCode 涓垏鎹㈠埌涓嶄竴鑷寸殑绯荤粺 Python銆?
褰撳墠缁樺浘鍏ュ彛锛?
- `example/representation/train_representation.py`锛氳〃寰佹崯澶辨洸绾匡紱
- `experiments/chapter1_offline/expanded/plot_checkpoint_sweep.py`锛歝heckpoint 鎵弿鏇茬嚎锛?- `plot_scripts/plot_boxplots_from_csv.py`锛氬鏂规硶绠辩嚎鍥撅紱
- `experiments/chapter1_offline/plot_formal_results.py`銆乣plot_training_dynamics.py` 鍜?`plot_advantage_summary.py`锛氳鏂囨寮?SVG 鍥俱€?
