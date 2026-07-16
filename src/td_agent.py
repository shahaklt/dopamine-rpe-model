import numpy as np


class TDAgent:
    """temporal difference learner over a single trial timeline

    value function is a lookup table indexed by (cue elapsed, time step)
    reward prediction error is used as the stand-in for a dopamine signal
    """

    def __init__(self, trial_length, learning_rate=0.1, discount=0.98):
        self.trial_length = trial_length
        self.lr = learning_rate
        self.gamma = discount
        self.values = np.zeros(trial_length)

    def update_trial(self, cue, reward):
        rpe_trace = np.zeros(self.trial_length)

        for t in range(self.trial_length - 1):
            v_t = self.values[t]
            v_next = self.values[t + 1]
            rpe = reward[t] + self.gamma * v_next - v_t
            self.values[t] += self.lr * rpe
            rpe_trace[t] = rpe

        return rpe_trace
