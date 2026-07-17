import numpy as np
import matplotlib.pyplot as plt

from simulate import run_experiment

CUE_TIME = 5
REWARD_TIME = 15
OMISSION_TRIAL = 150


def plot_rpe_shift(rpe_history, save_path="results/rpe_shift.png"):
    early = rpe_history[0]
    mid = rpe_history[20]
    late = rpe_history[100]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    titles = ["trial 1", "trial 20", "trial 100"]
    traces = [early, mid, late]

    for ax, trace, title in zip(axes, traces, titles):
        ax.plot(trace, color="tab:purple")
        ax.axvline(CUE_TIME, color="gray", linestyle="--", linewidth=1)
        ax.axvline(REWARD_TIME, color="gray", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("time step")

    axes[0].set_ylabel("rpe (dopamine proxy)")
    fig.suptitle("rpe burst moves from reward to cue as learning progresses")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_omission_dip(rpe_history, save_path="results/omission_dip.png"):
    before = rpe_history[OMISSION_TRIAL - 1]
    omission = rpe_history[OMISSION_TRIAL]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(before, label="rewarded trial", color="tab:purple")
    ax.plot(omission, label="omission trial", color="tab:red")
    ax.axvline(CUE_TIME, color="gray", linestyle="--", linewidth=1)
    ax.axvline(REWARD_TIME, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("time step")
    ax.set_ylabel("rpe (dopamine proxy)")
    ax.set_title("dip below baseline when expected reward is withheld")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rpe_history, _ = run_experiment(n_trials=200, omission_trial=OMISSION_TRIAL)
    plot_rpe_shift(rpe_history)
    plot_omission_dip(rpe_history)
    print("saved plots to results/")
