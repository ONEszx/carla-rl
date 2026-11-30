# Thesis experiment index

This repository currently contains two completed/active experimental chapters. Results in this index refer only to the formal aggregate files under `outputs/`; earlier exploratory logs are not used as final evidence.

## Chapter 1 — Representation-guided offline RL

**Question:** Can contrastive state representation and representation-derived priority sampling improve offline Diffusion Q-Learning?

**Formal protocol:** one trained checkpoint per method (training seed 0), evaluated with seeds 123/321/777, three episodes per seed, on Town10HD_Opt and Town03.

**Main result:** the full method improves Town10 reward from 1153.16 to 1544.95 and reduces cost from 3.66 to 0.24. On Town03, it improves reward from 911.99 to 1189.55 and reduces cost from 6.08 to 0.55. Relative to encoder-only on Town03, priority replay gives up 3.09% reward but reduces cost by 52.12%.

**Canonical report:** `experiments/chapter1_offline/FORMAL_RESULTS.md`.

**Important limitation:** Chapter 1 does not yet have multiple policy-training seeds.

## Chapter 2 — Safe offline-to-online adaptation

**Question:** Can a fixed offline policy adapt to Town03 with limited interaction while controlling safety degradation and retaining Town10 ability?

**Method:** uncertainty/novelty/cost-aware key experience retention, adaptive critic replay, representative actor replay, Actor/Critic replay decoupling, and adaptation-only safe checkpoint rollback.

**Formal protocol:** training seeds 0/1/2; evaluation seeds 123/321/777; 27 episodes per adapted method per map; 1,000 target-domain interactions per training seed.

**Main result:** on Town03, V4 reduces cost by 62.72% relative to fixed mixing at a 3.63% reward trade-off. On Town10, V4 improves reward by 1.99%, reduces cost by 62.77%, and greatly reduces training-seed variance relative to fixed mixing.

**Component ablations:** Actor/Critic replay decoupling is strongly supported on both maps; novelty is supported mainly by Town10 retention safety. The direct safety-cost term is not independently supported as a cost reducer and must be reported as a nuanced/negative ablation result.

**Canonical report:** `experiments/chapter2_online/FORMAL_RESULTS.md`.

**Claim boundary:** the result supports safer adaptation and mitigation of catastrophic forgetting relative to ordinary online tuning. It does not establish zero forgetting, zero collision probability, or universal reward improvement.

## Result hierarchy

1. Formal aggregate JSON/CSV under `outputs/chapter1_offline/formal/` and `outputs/chapter2_online/formal_multiseed/` and `outputs/chapter2_online/formal_ablations_v4/`.
2. Formal Markdown reports in each experiment directory.
3. Exploratory and preliminary directories only for debugging or negative-result analysis.

When a preliminary single-seed number conflicts with a formal multi-seed aggregate, use the formal aggregate.
