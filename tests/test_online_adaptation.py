import unittest
import numpy as np
import torch

from online_adaptation.active_selector import ActiveExperienceSelector
from online_adaptation.buffers import ArrayReplayBuffer, OnlineReplayBuffer, MultiSourceReplayBuffer
from online_adaptation.safety_gate import SafetyGate
from online_adaptation.scheduler import AdaptiveReplayScheduler


class OnlineAdaptationTests(unittest.TestCase):
    def test_uncertainty_is_penalized_for_execution(self):
        selector = ActiveExperienceSelector(action_risk_penalty=1.0)
        scores = selector.score_actions(torch.tensor([1.0, 1.0]), torch.tensor([0.1, 2.0]))
        self.assertGreater(float(scores[0]), float(scores[1]))

    def test_high_cost_transition_becomes_key(self):
        selector = ActiveExperienceSelector(uncertainty_weight=0.0, novelty_weight=0.0,
                                             cost_weight=1.0, retain_threshold=0.5)
        decision = selector.retention_decision(0.0, 0.0, 2.0)
        self.assertTrue(decision["is_key"])

    def test_three_source_replay_shapes(self):
        n, obs_dim, act_dim = 20, 5, 3
        offline = ArrayReplayBuffer(np.zeros((n, obs_dim)), np.zeros((n, act_dim)),
                                    np.ones((n, obs_dim)), np.zeros(n), np.zeros(n)).to("cpu")
        regular = OnlineReplayBuffer(obs_dim, act_dim, 10).to("cpu")
        key = OnlineReplayBuffer(obs_dim, act_dim, 10).to("cpu")
        for i in range(5):
            regular.append(np.ones(obs_dim)*i, np.zeros(act_dim), np.ones(obs_dim), 0.0, False)
            key.append(np.ones(obs_dim)*i, np.ones(act_dim), np.ones(obs_dim), 1.0, False)
        batch = MultiSourceReplayBuffer(offline, regular, key, 0.5, 0.5).sample(16)
        self.assertEqual(batch[0].shape, (16, obs_dim))
        self.assertEqual(batch[1].shape, (16, act_dim))

    def test_safety_gate_uses_low_uncertainty_fallback(self):
        gate = SafetyGate(absolute_uncertainty_threshold=0.5)
        actions = [np.array([0.8, 0.0, 0.0]), np.array([0.4, 0.0, 0.0])]
        action, idx, gated = gate.choose(actions, torch.tensor([2.0, 1.0]), torch.tensor([1.0, 0.2]))
        self.assertTrue(gated)
        self.assertEqual(idx, 1)
        np.testing.assert_allclose(action, actions[1])

    def test_scheduler_is_bounded(self):
        scheduler = AdaptiveReplayScheduler()
        ratios = [scheduler.ratio_for_epoch(i, retention_rate=0.8, reward=float(i), cost=0.0) for i in range(1, 20)]
        self.assertTrue(all(0.1 <= x <= 0.95 for x in ratios))
        self.assertLess(ratios[-1], ratios[0])


if __name__ == "__main__":
    unittest.main()
