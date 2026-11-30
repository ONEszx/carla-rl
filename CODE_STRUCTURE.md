# Four-chapter code architecture

## Chapter 1: offline policy learning (stable)

Canonical implementation remains in `example/`:

- `example/representation/`
- `example/agents/`
- `example/train_diffusion_ql_priority.py`
- `example/run_ablation.py`
- `example/run_dql_in_carla.py`

The boundary exported to later chapters is a policy checkpoint plus an optional encoder checkpoint.

## Chapter 2: offline-to-online adaptation

Canonical implementation is isolated in `online_adaptation/` and executable experiments are under `experiments/chapter2_online/`.

```text
Offline checkpoint
      |
      v
bootstrap Q ensemble ---> calibrated uncertainty
      |                         |
      |                  risk-averse action gate
      v                         |
CARLA interaction <-------------+
      |
      +--> regular online replay (representative samples)
      +--> key online replay (uncertain/novel/safety-cost samples)
      |
      v
adaptive offline + regular + key mixed replay
      |
      v
Diffusion QL online update
```

The legacy `example/train_online_finetune.py` is only a compatibility entry.

## Chapter 3: VLA

Reserved future location:

- algorithm package: `vla_policy/`
- experiment entries: `experiments/chapter3_vla/`

The VLA should preferably output semantic decisions, sub-goals or constrained control suggestions rather than duplicate the low-level RL controller.

## Chapter 4: learned RL-VLA switcher

Reserved future location:

- algorithm package: `policy_switcher/`
- experiment entries: `experiments/chapter4_switcher/`

The switcher may consume Chapter-2 uncertainty/risk signals, but its objective is routing under safety, latency and invocation-cost constraints.
