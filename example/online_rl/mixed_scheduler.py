"""Compatibility adapter; new code should import online_adaptation.scheduler."""
from online_adaptation.scheduler import AdaptiveReplayScheduler


class MixedReplaySchedule(AdaptiveReplayScheduler):
    def ratio_for_epoch(self, epoch, high_value_retention=0.0, reward_trend=0.0):
        reward = reward_trend
        return super().ratio_for_epoch(epoch, retention_rate=high_value_retention, reward=reward, cost=None)
