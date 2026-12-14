"""Plot PPO vs SAC: learning curves, sample efficiency and object-target distance.

Run after train.py and evaluate.py for both algorithms. Figures are saved in images/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGOS = ["ppo", "sac"]
COLORS = {"ppo": "tab:blue", "sac": "tab:orange"}
os.makedirs("images", exist_ok=True)


def load_curve(algo, window=50):
    df = pd.read_csv(os.path.join("logs", algo, "monitor.csv"), skiprows=1)
    steps = df["l"].cumsum()
    mean = df["r"].rolling(window, min_periods=1).mean()
    std = df["r"].rolling(window, min_periods=1).std().fillna(0)
    return steps, mean, std


# 1. Learning curves + steps needed to reach a score
plt.figure(figsize=(8, 4.5))
for algo in ALGOS:
    steps, mean, std = load_curve(algo)
    plt.plot(steps, mean, color=COLORS[algo], label=algo.upper())
    plt.fill_between(steps, mean - std, mean + std, color=COLORS[algo], alpha=0.2)
    for threshold in (-60, -40, -35):
        reached = steps[mean >= threshold]
        first = f"{reached.iloc[0]:.0f} steps" if len(reached) else "not reached"
        print(f"{algo.upper()} reaches {threshold}: {first}")
plt.xlabel("Time steps")
plt.ylabel("Episode return (rolling mean, 50 ep.)")
plt.title("Learning curves")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("images/learning_curves.png", dpi=150)

# 2. Object-target distance during an episode (final policies)
plt.figure(figsize=(8, 4.5))
for algo in ALGOS:
    path = os.path.join("logs", algo, "distance.npy")
    if not os.path.exists(path):
        continue
    d = np.load(path)
    m, s = d.mean(0), d.std(0)
    plt.plot(m, color=COLORS[algo], label=algo.upper())
    plt.fill_between(range(len(m)), m - s, m + s, color=COLORS[algo], alpha=0.2)
plt.xlabel("Step in the episode")
plt.ylabel("Object-target distance (cm)")
plt.title("Object-target distance (final policies, 20 episodes)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("images/distance.png", dpi=150)
plt.show()
