# Code Structure and Experiment Boundaries

## 1. Workspace rules

- Source code belongs in `example/`, `online_adaptation/`, or `experiments/`.
- Datasets belong in `data/` and are not copied into source directories.
- New generated results belong in `outputs/`; new checkpoints must not be written to `example/params_*`.
- `example/params_*`, `result/`, and old formal-result directories are legacy artifacts and are not part of the new default workflow.
- Offline training scripts do not start CARLA. Only an explicitly executed evaluation script connects to CARLA.

## 2. Chapter 1: offline policy learning

```text
example/
+-- agents/
|   +-- diffusion.py              # diffusion action generator
|   +-- bc_diffusion.py           # Diffusion-BC
|   +-- ql_diffusion.py           # Diffusion-QL and twin Q critic
|   +-- ema.py                    # EMA utility
+-- representation/
|   +-- encoder.py                # StateEncoder, feature fusion, InfoNCE
|   +-- contrastive_dataset.py    # HDF5 access and temporal negatives
|   +-- priority_sampler.py       # novelty distribution and sampling
|   +-- train_representation.py   # representation training and export
+-- utils/
|   +-- action_space.py           # CARLA action <-> [-1,1] conversion
+-- train_diffusion_ql_priority.py# unified BC/Diffusion-QL training
+-- run_ablation.py               # multi-method and multi-seed launcher
+-- run_dql_in_carla.py           # closed-loop CARLA evaluator
```

External baselines and shared evaluation:

```text
experiments/chapter1_offline/
+-- expanded/
|   +-- train_external_offline.py
|   +-- evaluate_external_carla.py
|   +-- evaluate_checkpoint_sweep.py
|   +-- parse_existing_eval.py
|   +-- plot_checkpoint_sweep.py
|   +-- traffic_distribution_audit.py
+-- README.md
+-- FORMAL_RESULTS.md
```

Canonical Chapter 1 outputs:

```text
outputs/chapter1_offline/
+-- representation/
|   +-- encoder_final.pth
|   +-- priority_scores.npz
|   +-- training_log.txt
+-- ablations/
|   +-- params_bc/seed_<seed>/
|   +-- params_baseline/seed_<seed>/
|   +-- params_encoder_only/seed_<seed>/
|   +-- params_static_priority/seed_<seed>/
|   +-- params_full/seed_<seed>/
+-- ...                           # old summaries and legacy results
```

## 3. Chapter 2: offline-to-online adaptation

```text
online_adaptation/                # online-adaptation implementation
experiments/chapter2_online/      # Chapter 2 experiment entries and configs
```

The interface exported from Chapter 1 to Chapter 2 is an offline policy checkpoint and, when needed, its encoder checkpoint. Chapter 2 must not overwrite Chapter 1 formal outputs.

## 4. Chapter 3: language/model-guided fast-slow system

```text
scripts/chapter3_vla/             # Chapter 3 data and utility scripts
experiments/chapter3_semantic/    # Chapter 3 experiment entries
```

The planned boundary is:

- the slow system outputs a structured reference or target;
- the fast RL controller remains responsible for low-level continuous actions;
- Chapter 3 results have their own output directory and never overwrite Chapter 1 or Chapter 2 results.

## 5. Root-level research materials

The root directory also contains paper PDFs, extracted article text, historical logs, and old scripts. These are research materials or legacy artifacts, not current Chapter 1 entry points. New scripts should be placed in the appropriate `example/` or `experiments/chapter*/` directory.

## 6. 缁樺浘杩愯鏃?
`plot_scripts/plot_runtime.py` 鏄墍鏈?Matplotlib-free 缁樺浘鍏ュ彛鍏辩敤鐨勮繍琛屾椂宸ュ叿銆傚畠璁剧疆闈?GUI 鐜鍙橀噺锛屽苟鍦ㄥ瓨鍦?Chrome/Edge 鏃堕€氳繃绉佹湁涓存椂 profile 灏?SVG 杞负 PNG锛岄伩鍏嶅鐢ㄦ鍦ㄨ繍琛岀殑娴忚鍣?profile銆傜粯鍥捐緭鍑洪噰鐢?SVG 浣滀负璁烘枃涓绘枃浠讹紝PNG 浣滀负棰勮鏂囦欢銆?
