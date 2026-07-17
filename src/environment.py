import numpy as np


class ConditioningTask:
    """classic cue-reward conditioning task, discrete time steps per trial"""

    def __init__(self, trial_length=20, cue_time=5, reward_time=15, reward_size=1.0, seed=0):
        self.trial_length = trial_length
        self.cue_time = cue_time
        self.reward_time = reward_time
        self.reward_size = reward_size
        self.rng = np.random.default_rng(seed)

    def run_trial(self, omit_reward=False):
        cue = np.zeros(self.trial_length)
        reward = np.zeros(self.trial_length)

        cue[self.cue_time] = 1.0
        if not omit_reward:
            reward[self.reward_time] = self.reward_size

        return cue, reward
