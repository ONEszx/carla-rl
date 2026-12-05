# Chapter 2 formal experiment status

## Scope

The chapter studies safe offline-to-online adaptation under map shift.  The
source policy is trained offline on Town10 and adapted with limited interaction
on Town03.  Evaluation covers both target-domain adaptation (Town03) and source-
domain retention (Town10HD_Opt).

The current proposed method is **V4 + safe checkpoint rollback**:

1. uncertainty-aware active retention;
2. adaptive offline/online critic replay;
3. representative actor replay separated from critic replay;
4. checkpoint selection using adaptation-only metrics:
   `argmax(reward - 20 * cost)`.

The held-out CARLA evaluation results are never used for checkpoint selection.

## Protocol

- Training seeds: 0, 1, 2.
- Evaluation seeds: 123, 321, 777.
- Three episodes per evaluation seed and checkpoint.
- Maximum 300 steps per episode.
- No background vehicles or walkers.
- Original policy: 9 evaluation episodes per map.
- Adapted methods: 27 evaluation episodes per map (3 training seeds x 9 episodes).
- Reported training-seed standard deviations are computed after averaging the
  nine evaluation episodes belonging to each training seed.

Raw logs and machine-readable summaries are under
`outputs/chapter2_online/formal_multiseed/`.


## Fixed V4 adaptation configuration

The formal V4 runs use five online epochs, one 200-step episode per epoch, and
200 gradient updates after each epoch (1,000 target-domain interactions and
1,000 update steps per training seed).  The successful V4 profile is frozen as:

| Item | Value |
|---|---:|
| Actor Q-guidance weight | 1.0 |
| Online actor learning rate | 3e-4 |
| Actor offline ratio | 0.70 |
| Critic key-online ratio | 0.25 |
| Adaptive offline ratio | 0.85 toward 0.70 |
| Warm-up / ramp | 2 / 4 epochs |
| Collection action | policy action; no gate intervention |
| Key score | uncertainty + novelty + observed safety cost |

The current trainer defaults are deliberately more conservative V5-style
settings.  Reproduction and ablation scripts therefore pass every V4 parameter
explicitly instead of relying on defaults.

## Interaction efficiency and training dynamics

The adaptation histories provide collection-time diagnostics at 200, 400, 600,
800, and 1,000 target-domain interactions. They are not a replacement for the
held-out CARLA evaluation above.

Across training seeds, V4's mean collection cost remains 0.02, 0.15, 0.19,
0.14, and 0.34 over the five epochs. Fixed mixing reaches mean cost 6.90 at the
final epoch because one seed degrades severely. Both methods have their best
adaptation-only selection score at epoch 3 or 4 for every seed, which motivates
checkpoint rollback rather than automatically deploying the last update.

The dynamics also show the mechanism operating as intended: fixed mixing keeps
the offline ratio at 0.70, while V4 uses mean ratios 0.85, 0.85, 0.89, 0.82,
and 0.80 and retains approximately 11%-34% of transitions as key critic data.
The corresponding figure is
`outputs/chapter2_online/formal_multiseed/adaptation_dynamics.svg`.

## Formal component ablations

Three ablations were trained from the same offline checkpoint with the frozen V4
profile, using training seeds 0/1/2. Checkpoints were selected only from
adaptation metrics, then evaluated with seeds 123/321/777 and three episodes per
seed. Each row therefore contains 27 episodes per map. A fresh V4 control was
re-evaluated in the same runs because CARLA rollouts are not bitwise deterministic
even when the nominal seed is repeated.

### Town03

| Method | Reward | Reward SD (training seed) | Cost | Cost SD | Collision | Off-road |
|---|---:|---:|---:|---:|---:|---:|
| No safety-cost term | 1312.05 | 215.68 | **0.33** | **0.10** | 0.00% | 0.00% |
| No novelty term | 1318.12 | 174.45 | **0.26** | **0.07** | 0.00% | 0.00% |
| No Actor/Critic decoupling | 1259.51 | 273.20 | 1.07 | 1.48 | 0.00% | 3.70% |
| Full V4 | **1419.35** | **80.07** | 0.57 | 0.35 | 0.00% | **0.00%** |

### Town10HD_Opt retention

| Method | Reward | Reward SD (training seed) | Cost | Cost SD | Collision | Off-road |
|---|---:|---:|---:|---:|---:|---:|
| No safety-cost term | **1553.70** | **55.46** | **0.10** | **0.05** | **0.00%** | 0.00% |
| No novelty term | 1505.79 | 176.05 | 1.57 | 2.65 | 7.41% | 0.00% |
| No Actor/Critic decoupling | 1336.13 | 248.11 | 2.36 | 2.12 | 11.11% | 0.00% |
| Full V4 | 1500.07 | 100.89 | 0.19 | 0.15 | **0.00%** | 0.00% |

Ablation interpretation:

1. **Actor/Critic replay decoupling is the strongest supported component.** On
   Town03, full V4 improves reward by 12.69%, reduces cost by 47.42%, removes the
   observed off-road failure, and reduces training-seed reward SD by about 71%
   relative to shared replay. On Town10, it improves reward by 12.27%, reduces
   cost by 92.03%, and removes the observed 11.11% collision rate.
2. **Novelty is primarily a retention and stability component.** Removing it has
   similar mean Town10 reward but raises cost from 0.19 to 1.57 and produces a
   7.41% collision rate. On Town03, no-novelty has lower mean cost but also 7.68%
   lower reward and more than twice the training-seed reward variation.
3. **The direct safety-cost term is not independently validated as a cost
   reducer.** Removing it gives lower mean cost and higher Town10 reward in this
   experiment, while full V4 has 8.18% higher Town03 reward and much lower
   Town03 reward variance. The honest conclusion is that cost-aware retention
   changes the target adaptation trade-off; these data do not support claiming
   that this term alone reduces held-out safety cost.
4. **Safe rollback remains a deployment rule rather than an isolated causal
   contribution.** It prevents automatically choosing visibly degraded final
   collection epochs, but a dedicated randomized comparison of last versus
   selected checkpoints would be needed to estimate its independent effect.

The machine-readable results and figure are under
`outputs/chapter2_online/formal_ablations_v4/`.


## Target-domain adaptation: Town03

| Method | Reward | Reward SD (training seed) | Cost | Cost SD (training seed) | Collision | Off-road |
|---|---:|---:|---:|---:|---:|---:|
| Original offline | 1373.66 | - | 0.63 | - | 0.00% | 0.00% |
| Fixed offline/online mix | 1420.44 | 138.63 | 1.33 | 1.01 | 0.00% | 3.70% |
| V4 + safe rollback | 1368.86 | 75.12 | 0.50 | 0.33 | 0.00% | 0.00% |

Interpretation:

- Relative to the original offline policy, V4 keeps reward effectively unchanged
  (-0.35%) while reducing cost by 21.28%.
- Relative to fixed mixing, V4 gives up 3.63% reward but reduces cost by 62.72%,
  removes observed off-road failures, and reduces reward variation across
  training seeds by about 46%.
- The result supports a **safety-oriented adaptation** claim, not a pure
  reward-maximization claim.

## Source-domain retention: Town10HD_Opt

| Method | Reward | Reward SD (training seed) | Cost | Collision | Off-road |
|---|---:|---:|---:|---:|---:|
| Original offline | 1477.33 | - | 0.21 | 0.00% | 0.00% |
| Fixed offline/online mix | 1472.21 | 202.24 | 2.51 | 7.41% | 3.70% |
| V4 + safe rollback | 1501.52 | 46.90 | 0.93 | 3.70% | 0.00% |

Interpretation:

- Relative to fixed mixing, V4 raises source-domain reward by 1.99%, reduces cost
  by 62.77%, halves the observed collision rate, removes observed off-road
  failures, and greatly reduces training-seed reward variance.
- Relative to the untouched original policy, V4 raises reward by 1.64%, but does
  **not** fully preserve the original safety level: one collision occurred among
  27 V4 episodes.  The defensible claim is therefore **mitigated catastrophic
  forgetting relative to ordinary online fine-tuning**, not complete prevention
  of forgetting.

## Negative result: V5

Reducing Q guidance and the online actor learning rate improved collection-time
stability but did not produce reliable final policies.  Under the fixed Town03
evaluation (seed 321, three episodes), final V5 checkpoints achieved rewards
653.98, 415.31, and -5.84 for training seeds 0, 1, and 2.  V5 is retained as a
negative stability study and is not the main method.

## Claims currently supported

1. Fixed offline/online mixing can improve mean reward while increasing safety
   cost and failure variance.
2. Actor/Critic replay decoupling is directly supported by the formal component
   ablation; novelty is supported mainly by source-retention safety.
3. The safety-cost retention term changes the trade-off but is not independently
   supported as a held-out cost reducer.
4. Adaptation-only rollback is a leakage-free deployment rule; its independent
   causal benefit has not yet been isolated.
5. The method substantially mitigates source-domain degradation relative to
   fixed online fine-tuning, but does not guarantee zero forgetting or collisions.

## Reproduction utilities

- `select_safe_checkpoint.py`: selects checkpoints using adaptation metrics only.
- `compare_methods_same_world.py`: evaluates checkpoints in the same loaded map.
- `aggregate_formal_results.py`: aggregates per-episode logs across evaluation
  seeds and training seeds.

Do not replace these aggregate results with a favorable single-seed result.  The
single-seed V4 figures are useful as examples, but the multi-seed tables above
are the formal chapter evidence.

## Publication-style held-out result figure

The canonical Chapter-2 figures are stored independently in `outputs/chapter2_online/formal_multiseed/separated/`. Reward, Cost, adaptation dynamics, and effect-size plots are separated; source-domain and other-domain identity is encoded in the filenames rather than embedded as figure titles.

## Adaptation and loss-process figure

The five-panel mean +/- SD comparison is available in English and Chinese as
`outputs/chapter2_online/formal_multiseed/chapter2_training_loss_dynamics_{en,zh}.svg`.
It includes collection reward/cost, BC loss, Q-guidance, and critic TD loss,
and marks the 600--800 interaction range containing all per-seed selected safe
checkpoints. Collection reward and cost are diagnostics only; held-out results
remain the primary evidence in the formal result tables.

## Safety/stability advantage visualization

`outputs/chapter2_online/formal_multiseed/chapter2_advantage_summary_{en,zh}.svg`
shows V4 relative to fixed offline/online mixing on target adaptation and source
retention. Positive bars consistently favor V4, while the Town03 reward trade-
off and the remaining gap to the untouched source policy are stated explicitly.
