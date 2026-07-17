import numpy as np

from environment import ConditioningTask
from td_agent import TDAgent


def run_experiment(n_trials=200, omission_trial=150, trial_length=20, seed=0):
    task = ConditioningTask(trial_length=trial_length, seed=seed)
    agent = TDAgent(trial_length=trial_length)

    rpe_history = np.zeros((n_trials, trial_length))

    for trial in range(n_trials):
        omit = trial == omission_trial
        cue, reward = task.run_trial(omit_reward=omit)
        rpe_history[trial] = agent.update_trial(cue, reward)

    return rpe_history, agent.values


if __name__ == "__main__":
    rpe_history, values = run_experiment()
    np.save("results/rpe_history.npy", rpe_history)
    np.save("results/values.npy", values)
    print("done, rpe history shape:", rpe_history.shape)
