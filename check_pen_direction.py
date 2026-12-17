"""Check whether a frozen policy responds to opposite goals from the same grasp."""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from stable_baselines3 import PPO

from pen_benchmark import Trial, reset_for_trial
from pen_lab import DROP_HEIGHT_METERS, TASK, pen_axis
from train_pen import policy_controller


def projection(env, controller, seed, direction):
    obs = reset_for_trial(env, Trial(seed, 12.0, direction))
    start_axis = pen_axis(obs["achieved_goal"][3:])
    target_axis = pen_axis(obs["desired_goal"][3:])
    tangent = target_axis - (target_axis @ start_axis) * start_axis
    tangent /= np.linalg.norm(tangent)
    dropped = False
    for step in range(env.spec.max_episode_steps):
        obs, _, terminated, truncated, _ = env.step(controller(obs, step))
        dropped |= obs["achieved_goal"][2] < DROP_HEIGHT_METERS
        if terminated or truncated:
            break
    final_axis = pen_axis(obs["achieved_goal"][3:])
    signed = np.degrees(np.arctan2(final_axis @ tangent, final_axis @ start_axis))
    return float(signed), bool(dropped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    rows = []
    with gym.make(TASK) as env:
        neutral = np.zeros(env.action_space.shape)

        def midpoint(_observation, _step):
            return neutral

        for name, controller in (("neutral", midpoint), ("trained", policy_controller(model))):
            count = 0
            for seed in range(5000, 5004):
                for axis in ("x", "y"):
                    positive, dropped_positive = projection(env, controller, seed, f"local+{axis}")
                    negative, dropped_negative = projection(env, controller, seed, f"local-{axis}")
                    follows_both = min(positive, negative) >= 2 and not (dropped_positive or dropped_negative)
                    count += follows_both
                    rows.append({
                        "controller": name,
                        "seed": seed,
                        "axis": axis,
                        "degrees_toward_positive_goal": round(positive, 6),
                        "degrees_toward_negative_goal": round(negative, 6),
                        "dropped_positive": int(dropped_positive),
                        "dropped_negative": int(dropped_negative),
                        "follows_both": int(follows_both),
                    })
            print(f"{name}: at least 2° toward each opposite goal without dropping in {count}/8 pairs")

    with args.out.open("w", encoding="utf-8", newline="") as stream:
        report = csv.DictWriter(stream, fieldnames=list(rows[0]))
        report.writeheader()
        report.writerows(rows)


if __name__ == "__main__":
    main()
