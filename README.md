# Robot Pusher – Reinforcement Learning with PPO and SAC

Course mini-project – *Machine Learning / Reinforcement Learning*, Polytech Montpellier (MEA5, robotics), 2026.

A 7-DoF robot arm (MuJoCo **Pusher-v5**, Gymnasium) must push a cylinder to a target. I trained two algorithms with **Stable-Baselines3** and compared them:
- **PPO** (on-policy): collects 2048 steps, updates the policy with clipping, then throws the data away.
- **SAC** (off-policy): learns one step at a time from a replay buffer, with an entropy bonus for exploration.

<p align="center"><img src="images/pusher.gif" width="280" alt="Pusher robot"></p>

## Protocol
- 400,000 simulation steps per algorithm (≈ 4,000 episodes), default SB3 hyperparameters.
- Final policies evaluated on 20 episodes.

## Results

| | PPO | SAC |
|---|---|---|
| Evaluation return (20 ep.) | −30.2 ± 4.7 | **−26.3 ± 3.9** |
| Final object–target distance (start ≈ 25 cm) | 15.9 ± 5.4 cm | **9.1 ± 2.4 cm** |
| Steps to reach a return of −40 | 165k | **23k** |
| Training time for 400k steps | **9 min** | 1 h 16 |

<p align="center">
  <img src="images/learning_curves.png" width="49%" alt="Learning curves">
  <img src="images/distance.png" width="49%" alt="Object-target distance">
</p>

**Conclusion:** SAC learns much faster per simulation step and pushes the object closer to the target. PPO is about 8× faster in computing time. If samples are expensive (real robot), SAC is the better choice; if simulation is cheap and fast, PPO stays competitive.

*Results come from a single training run (one seed) per algorithm.*

## Run
```bash
pip install -r requirements.txt
python train.py --algo ppo --steps 400000
python train.py --algo sac --steps 400000
python evaluate.py --algo ppo
python evaluate.py --algo sac
python plot_results.py
tensorboard --logdir tb
```

| File | Role |
|---|---|
| `train.py` | trains PPO or SAC, logs episode returns, training time and TensorBoard data |
| `evaluate.py` | 20 test episodes: mean return and object–target distance |
| `plot_results.py` | learning curves, steps needed to reach a score, distance plot |

## Tools
Python · Stable-Baselines3 · Gymnasium · MuJoCo · TensorBoard
