"""Evaluate a trained policy on Pusher-v5.

Usage: python evaluate.py --algo sac --episodes 20
Prints the mean return and the final object-target distance,
and saves the distance over each episode to logs/<algo>/distance.npy.
"""
import argparse
import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC

ALGOS = {"ppo": PPO, "sac": SAC}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGOS, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    env = gym.make("Pusher-v5")
    model = ALGOS[args.algo].load(os.path.join("models", args.algo))

    returns, distances = [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=1000 + ep)
        done, total, dist = False, 0.0, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            sim = env.unwrapped
            dist.append(np.linalg.norm(sim.get_body_com("object") - sim.get_body_com("goal")))
            done = terminated or truncated
        returns.append(total)
        distances.append(dist)

    distances = np.array(distances) * 100  # cm
    print(f"{args.algo.upper()} return: {np.mean(returns):.1f} ± {np.std(returns):.1f} ({args.episodes} episodes)")
    print(f"Final object-target distance: {distances[:, -1].mean():.1f} ± {distances[:, -1].std():.1f} cm")
    np.save(os.path.join("logs", args.algo, "distance.npy"), distances)


if __name__ == "__main__":
    main()
