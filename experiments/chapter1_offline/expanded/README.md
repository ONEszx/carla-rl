# Chapter 1 Expanded Offline-RL Experiment

> This folder contains the extended Chapter 1 protocol. It does not overwrite the previous formal results under `outputs/chapter1_offline/formal/`.

## Scope

The expanded experiment has two goals:

1. Remove the train/evaluation traffic-density mismatch.
2. Compare the project methods with three external offline-RL baselines under the same state, action, data, training budget and CARLA evaluation protocol.

The existing offline HDF5 artifact is kept as the fixed dataset. The current project assumption is that it was collected in the same primary CARLA map and with surrounding vehicles enabled. The exact effective traffic distribution will be audited from the stored `nearby_vehicles`, `front_vehicle_distance` and LiDAR fields before final reporting.

## Methods

The planned method matrix is:

| Group | Method | Role |
|---|---|---|
| Reference | BC | Basic behavior-cloning reference; not counted among the three added offline-RL methods |
| External | TD3+BC | Lightweight continuous-action behavior-regularized baseline; used as an implementation sanity check and optional final baseline |
| External | CQL | Conservative value-learning baseline |
| External | IQL | Modern implicit value-learning and advantage-weighted policy extraction baseline |
| External | ReBRAC | More recent behavior-regularized continuous offline-RL baseline; preferred replacement for TD3+BC in the final three-method table if reproduction is stable |
| Project | Diffusion QL baseline | Existing project baseline |
| Project ablation | Encoder Only | Representation features without priority sampling |
| Project ablation | Static Priority | Fixed latent-kNN priority sampling |
| Project | Full | Adaptive latent-kNN priority sampling |

Because the user requested three added methods, the first formal candidate set is **CQL + IQL + ReBRAC**. TD3+BC should be implemented first as a low-cost sanity check; if all four are stable, it may be reported as an additional baseline or used to validate the reproduction pipeline.

## Traffic-density protocol

The old formal evaluation used zero background vehicles. The expanded protocol uses 50 surrounding vehicles for the main closed-loop comparison, matching the current data-collection configuration. It also keeps a small robustness matrix:

- `vehicles50`: primary train/evaluation-matched condition;
- `vehicles0`: no-traffic shift condition, retained for comparison with the old result;
- `vehicles20` or `vehicles80`: optional density-shift condition if runtime permits.

Every method in a given evaluation run must use the same map, weather, vehicle count, episode seeds, episode horizon and loaded CARLA world. The old formal output is never mixed with the new 50-vehicle output.

## Training fairness

All methods must use:

- the same HDF5 transitions;
- the same train/validation/test or fixed training protocol;
- the same state normalization;
- the same action convention `[throttle, steer, brake]`;
- the same discount factor and interaction budget where applicable;
- the same training seeds for methods that support them;
- the same checkpoint-selection rule, without using closed-loop test episodes;
- the same CARLA evaluation seeds and number of episodes.

For a first implementation, offline algorithms should use the existing 307-dimensional state and 3-dimensional continuous action interface. No image or Bench2Drive dependency is introduced in Chapter 1.

## Current output layout

```text
outputs/chapter1_offline/
├── representation/
│   ├── encoder_final.pth
│   └── priority_scores.npz
└── ablations/
    ├── params_bc/seed_<seed>/
    ├── params_baseline/seed_<seed>/
    ├── params_encoder_only/seed_<seed>/
    ├── params_static_priority/seed_<seed>/
    └── params_full/seed_<seed>/
```

The source code is separated from generated results. The old `example/params_*`
folders are retained as legacy artifacts and should not be mixed with the new
runs.

Current scripts in this folder are:

- `train_external_offline.py`: TD3+BC, CQL, IQL and ReBRAC training;
- `evaluate_external_carla.py`: external-policy CARLA evaluation;
- `evaluate_checkpoint_sweep.py`: project Diffusion-QL checkpoint sweep;
- `parse_existing_eval.py`: log parser;
- `plot_checkpoint_sweep.py`: sweep result plots;
- `traffic_distribution_audit.py`: traffic-distribution audit.

## Planned figures

Figures will have no embedded chart title. The filename and surrounding thesis caption will identify the content.

### Main comparison figures

1. `chapter1_v50_reward_comparison.png` — mean reward with error bars across evaluation seeds.
2. `chapter1_v50_cost_comparison.png` — mean safety cost with error bars.
3. `chapter1_v50_failure_rates.png` — collision and off-road episode rates.
4. `chapter1_v50_steps_comparison.png` — completed steps / early termination comparison.
5. `chapter1_v50_method_summary.png` — compact normalized reward-cost-performance summary.

### Distribution-shift figures

6. `chapter1_traffic_density_reward.png` — reward versus background-vehicle count.
7. `chapter1_traffic_density_cost.png` — cost versus background-vehicle count.
8. `chapter1_traffic_density_failures.png` — failure rate versus traffic density.
9. `chapter1_traffic_density_heatmap.png` — method × traffic-density normalized performance.

### Training and diagnostic figures

10. `chapter1_training_curves.png` — training loss / Q-guidance / critic dynamics.
11. `chapter1_action_error.png` — offline action MSE/MAE by method.
12. `chapter1_action_distribution.png` — predicted-versus-expert throttle, steering and brake distributions.
13. `chapter1_state_coverage.png` — state or latent coverage summary.
14. `chapter1_traffic_audit.png` — stored-data nearby-vehicle occupancy and front-vehicle statistics.
15. `chapter1_efficiency_vs_safety.png` — reward-cost Pareto-style scatter.

The first implementation should generate only four figures: reward, safety cost, average episode steps, and training curves. Failure-rate data remains in the CSV/JSON summaries but is not drawn as a figure at this stage. Density-shift, audit, action-distribution and other diagnostic figures are deferred.

## Interpretation rules

The main claim is not simply that one method has the highest reward. The expanded experiment separates:

- train/evaluation-matched performance;
- no-traffic distribution shift;
- high-density robustness;
- safety cost and failure rates;
- representation and priority ablations;
- external offline-RL algorithm comparisons.

The project method should only be claimed superior when the comparison is supported by the same traffic condition and multiple evaluation seeds. If reward and cost disagree, report the trade-off rather than selecting a single favorable metric.

## Execution order

1. Audit the stored HDF5 traffic-related state distribution.
2. Re-run the existing project methods with 50 vehicles.
3. Implement and smoke-test TD3+BC, CQL and IQL/ReBRAC using the same data interface.
4. Run small offline validation experiments before full training.
5. Run the full external-baseline matrix.
6. Evaluate all checkpoints under `vehicles50`.
7. Optionally evaluate `vehicles0` and one shifted density.
8. Aggregate results and generate title-free figures.
9. Update `FORMAL_RESULTS.md` only after the expanded protocol is complete; preserve the old result section as a historical protocol if needed.
