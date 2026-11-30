"""Compatibility adapter; new code should import online_adaptation.active_selector."""
from online_adaptation.active_selector import ActiveExperienceSelector


class ActiveSelector(ActiveExperienceSelector):
    def __init__(self, lambda_uncertainty=0.5, lambda_novelty=0.5, retain_threshold=0.0, max_memory_size=5000):
        super().__init__(uncertainty_weight=lambda_uncertainty, novelty_weight=lambda_novelty,
                         cost_weight=0.0, retain_threshold=retain_threshold,
                         regular_keep_probability=0.0, max_memory_size=max_memory_size)

    def score_action(self, q_mean, uncertainty):
        return self.score_actions(q_mean, uncertainty)

    def should_retain(self, uncertainty, novelty):
        return self.retention_decision(uncertainty, novelty, 0.0)["is_key"]

    def active_score(self, q_mean, uncertainty, novelty):
        decision = self.retention_decision(uncertainty, novelty, 0.0)
        return float(q_mean) + decision["score"]
