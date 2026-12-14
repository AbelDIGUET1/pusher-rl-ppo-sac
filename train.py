"""Train PPO or SAC on Gymnasium Pusher-v5 with Stable-Baselines3.

Usage:
    python train.py --algo sac --steps 400000
    python train.py --algo ppo --steps 400000
Logs:  logs/<algo>/monitor.csv (episode returns), TensorBoard in tb/
Model: models/<algo>.zip
"""
import argparse
import os
import time

import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor

ALGOS = {"ppo": PPO, "sac": SAC}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGOS, required=True)
    parser.add_argument("--steps", type=int, default=400_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    log_dir = os.path.join("logs", args.algo)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    env = Monitor(gym.make("Pusher-v5"), log_dir)  # -> logs/<algo>/monitor.csv
    # Default Stable-Baselines3 hyperparameters (PPO: 2048 steps per update; SAC: replay buffer)
    model = ALGOS[args.algo]("MlpPolicy", env, seed=args.seed, verbose=1, tensorboard_log="tb")

    start = time.time()
    model.learn(total_timesteps=args.steps, tb_log_name=args.algo)
    minutes = (time.time() - start) / 60
    print(f"{args.algo.upper()}: {args.steps} steps in {minutes:.1f} min")

    with open(os.path.join(log_dir, "train_time.txt"), "w") as f:
        f.write(f"{minutes:.2f}\n")
    model.save(os.path.join("models", args.algo))


if __name__ == "__main__":
    main()
