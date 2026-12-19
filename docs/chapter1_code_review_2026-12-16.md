# Chapter 1 Code Review and Experiment Organization

Date: 2026-12-16

## Scope

This document records the code checks and organization changes made before restarting the Chapter 1 experiments. CARLA was not started, reloaded, or connected during the checks.

## Main corrections

1. Unified the action convention. CARLA uses `[throttle, steer, brake]` in `[0,1] x [-1,1] x [0,1]`; training uses a symmetric `[-1,1]^3` space. Conversion functions are centralized in `example/utils/action_space.py`.
2. Fixed the contrastive-data batch truncation bug that could produce zero batches when the number of samples was exactly divisible by the batch size.
3. Reimplemented novelty scoring with latent-space k-nearest-neighbor sparsity. The score file is aligned one-to-one with the HDF5 transition index.
4. Added strict validation for stale or partially indexed priority files.
5. Implemented adaptive replay sampling:

   `P_i(e) = (1-lambda_e)/N + lambda_e p_i`

   The priority contribution is warmed up and then ramped during training.
6. Added the `static_priority` ablation to separate the effect of fixed priority sampling from the adaptive schedule.
7. Added HDF5 shape, alignment, NaN, and Inf checks before training.
8. Added the sampling-lambda curve to the training visualization.
9. Redirected new Chapter 1 outputs to `outputs/chapter1_offline/` so new results do not mix with legacy `example/params_*` or old formal-result folders.

## Chapter 1 variants

- `bc`: behavior cloning reference.
- `baseline`: original Diffusion-QL.
- `encoder_only`: representation augmentation with uniform replay.
- `static_priority`: representation plus fixed novelty-priority replay.
- `full`: representation plus adaptive novelty-priority replay.

By default, `encoder_only` and `full` use `raw_plus_latent`: the normalized raw 307-dimensional state is concatenated with the 64-dimensional latent representation, giving a 371-dimensional policy input. This preserves control-relevant raw information while allowing the representation model to contribute learned features.

## Validation performed

- Python compilation passed in the `carlaenv` environment for the Chapter 1 source files and the expanded external-baseline scripts.
- Priority sampler test passed, including rejection of a deliberately misaligned score file.
- A 256-transition synthetic-data smoke test passed through representation training, priority export, full Diffusion-QL training, checkpoint saving, and history saving.
- The synthetic smoke-test directory was removed after validation.

## Canonical layout

```text
example/
+-- agents/                         # Diffusion-BC and Diffusion-QL
+-- representation/                 # encoder, contrastive data, novelty scoring
+-- utils/action_space.py           # shared action conversion
+-- train_diffusion_ql_priority.py  # offline training and ablations
+-- run_ablation.py                 # multi-seed launcher
+-- run_dql_in_carla.py             # explicit CARLA evaluation entry

experiments/chapter1_offline/expanded/
+-- train_external_offline.py
+-- evaluate_external_carla.py
+-- evaluate_checkpoint_sweep.py
+-- parse_existing_eval.py
+-- plot_checkpoint_sweep.py
+-- traffic_distribution_audit.py

outputs/chapter1_offline/
+-- representation/
+-- ablations/
```

## Next experiment order

1. Train the representation model on the real Town03 HDF5 data.
2. Confirm that the exported priority file has exactly one score per transition.
3. Run one-seed, short baseline/full offline smoke tests.
4. Check losses, sampling lambda, checkpoint paths, and action ranges.
5. Only then launch the five-variant, multi-seed formal experiment.
