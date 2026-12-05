# Chapter 2 — Risk-calibrated offline-to-online adaptation

Canonical entry:

```powershell
python experiments/chapter2_online/train_adaptation.py --help
```

Legacy entry remains valid:

```powershell
python example/train_online_finetune.py --help
```

## Method modules

- `online_adaptation/uncertainty_heads.py`: bootstrap Q ensemble
- `online_adaptation/active_selector.py`: normalized information-value selection
- `online_adaptation/safety_gate.py`: risk-averse candidate action gate
- `online_adaptation/buffers.py`: offline + regular online + key online replay
- `online_adaptation/scheduler.py`: smoothed adaptive replay ratio
- `online_adaptation/trainer.py`: CARLA collection and online update loop

## Important design rule

Action execution and sample retention use different objectives:

- execution penalizes uncertainty;
- retention favors normalized uncertainty, novelty and safety cost.

This prevents the earlier method from deliberately executing the most uncertain driving action.

## Conservative smoke test

```powershell
python experiments/chapter2_online/train_adaptation.py `
  --online_mode active `
  --ckpt_dir result/optimized_v2_20261129/full `
  --model_id 100 `
  --online_epochs 1 `
  --episodes_per_epoch 1 `
  --max_steps_per_episode 30 `
  --updates_per_epoch 2 `
  --uncertainty_warmup_updates 2 `
  --uncertainty_updates_per_epoch 2 `
  --batch_size 32 `
  --uncertainty_batch_size 32 `
  --number_of_vehicles 0 `
  --use_current_world `
  --output_dir outputs/chapter2_online/smoke_active
```

## Formal evaluation utilities

Checkpoint selection must use adaptation metrics only, before held-out CARLA evaluation:

```powershell
python experiments/chapter2_online/select_safe_checkpoint.py RUN_DIR --cost_weight 20
```

Aggregate multiple `compare_methods_same_world.py` output directories with:

```powershell
python experiments/chapter2_online/aggregate_formal_results.py `
  --input_dirs EVAL_SEED_123 EVAL_SEED_321 EVAL_SEED_777 `
  --group original=original `
  --group fixed=fixed_s0,fixed_s1,fixed_s2 `
  --group v4=v4_s0,v4_s1,v4_s2 `
  --output_prefix outputs/chapter2_online/formal_multiseed/aggregate
```

See `FORMAL_RESULTS.md` for the current multi-seed evidence and the exact scope of the supported claims.


## Formal V4 component ablations

`run_ablation.py` explicitly passes the frozen V4 profile; it does not inherit
the later V5-style trainer defaults. With CARLA already loaded into Town03:

```powershell
python experiments/chapter2_online/run_ablation.py `
  --variants active_no_novelty active_no_cost active_no_decoupling `
  --seeds 0 1 2 `
  --ckpt_dir result/optimized_v2_20261129/full `
  --model_id 100 --device cpu `
  --online_epochs 5 --episodes_per_epoch 1 `
  --max_steps_per_episode 200 --updates_per_epoch 200 `
  --number_of_vehicles 0 `
  --output_root outputs/chapter2_online/formal_ablations_v4
```

Select each ablation checkpoint using adaptation metrics only, then evaluate it
under seeds 123, 321, and 777 with `compare_methods_same_world.py`. Do not use
held-out evaluation results to choose an epoch.

Generate the interaction-efficiency diagnostic from existing histories:

```powershell
python experiments/chapter2_online/plot_adaptation_dynamics.py `
  --fixed <fixed-seed0.npz> <fixed-seed1.npz> <fixed-seed2.npz> `
  --v4 <v4-seed0.npz> <v4-seed1.npz> <v4-seed2.npz> `
  --output_prefix outputs/chapter2_online/formal_multiseed/adaptation_dynamics
```


Aggregate and plot completed ablations:

```powershell
python experiments/chapter2_online/plot_ablation_results.py `
  --town03 outputs/chapter2_online/formal_ablations_v4/town03_aggregate.json `
  --town10 outputs/chapter2_online/formal_ablations_v4/town10_aggregate.json `
  --language zh `
  --output_dir outputs/chapter2_online/formal_ablations_v4/separated
```

The formal ablation result is nuanced: Actor/Critic decoupling is strongly
supported, novelty is supported mainly by source-retention safety, and the
safety-cost retention term is not independently supported as a held-out cost
reducer. See `FORMAL_RESULTS.md`; do not simplify this into a claim that every
component improves every metric.

## Publication-style held-out result figure

```powershell
python experiments/chapter2_online/plot_formal_results.py `
  --town03 outputs/chapter2_online/formal_multiseed/town03_safe_selected_aggregate.json `
  --town10 outputs/chapter2_online/formal_multiseed/town10_safe_selected_aggregate.json `
  --language zh `
  --output_dir outputs/chapter2_online/formal_multiseed/separated
```

Four independent figures report held-out Reward and Cost for the source domain and the other domain. Domain names are encoded in the filenames rather than placed as titles inside the figures.

## Formal adaptation and loss-dynamics figure

`plot_training_loss_dynamics.py` creates five independent figures of collection
reward, collection cost, BC loss, Q-guidance, and critic TD loss. Curves show
mean +/- one training-seed standard deviation. The 600--800 interaction safe-
checkpoint range and the per-seed selected epochs are annotated explicitly.

```powershell
python experiments/chapter2_online/plot_training_loss_dynamics.py `
  --fixed <fixed-seed0.npz> <fixed-seed1.npz> <fixed-seed2.npz> `
  --v4 <v4-seed0.npz> <v4-seed1.npz> <v4-seed2.npz> `
  --selection_json outputs/chapter2_online/formal_multiseed/safe_checkpoint_selection.json `
  --language en `
  --output_dir outputs/chapter2_online/formal_multiseed/separated
```

Use `--language zh` for the Chinese thesis version. Chinese labels use a robust
font fallback stack while BC Loss, Q-guidance, Critic TD Loss, Reward, and Cost
remain bilingual. Reward and cost in this figure are adaptation-collection
diagnostics, not held-out CARLA evaluation results.

## V4 advantage summary figure

Generate the V4-versus-fixed-mixing safety/stability summary with:

```powershell
python experiments/chapter2_online/plot_advantage_summary.py `
  --town03 outputs/chapter2_online/formal_multiseed/town03_safe_selected_aggregate.json `
  --town10 outputs/chapter2_online/formal_multiseed/town10_safe_selected_aggregate.json `
  --language zh `
  --output_dir outputs/chapter2_online/formal_multiseed/separated
```

The script creates separate source-domain and other-domain effect-size figures. Positive values favor V4; the reward trade-off in the other domain remains visible. The supported claim is mitigation relative to fixed online fine-tuning, not complete prevention of forgetting.
