"""Compare direct goals with bounded intermediate goals on fresh 20° turns."""

import argparse
from dataclasses import asdict
from itertools import cycle
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from stable_baselines3 import PPO
import torch

from pen_benchmark import score_trial, write_results
from pen_lab import TASK, pen_axis
from pen_policies import digest, replication_policies
from pen_trials import TURN_AXES, Trial
from train_pen import policy_controller, summary


WAYPOINT_DEG = 8.0
GOAL_DEG = 20.0


def waypoint_observation(observation):
    """Give the policy a local waypoint while leaving the physical goal intact."""
    pose = observation["achieved_goal"]
    goal = observation["desired_goal"]
    current_axis, goal_axis = pen_axis(pose[3:]), pen_axis(goal[3:])
    angle = np.arccos(np.clip(current_axis @ goal_axis, -1., 1.))
    cap = np.deg2rad(WAYPOINT_DEG)
    if angle <= cap:
        return observation
    axis = np.cross(current_axis, goal_axis)
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return observation
    delta = np.empty(4)
    desired = goal.copy()
    mujoco.mju_axisAngle2Quat(delta, axis / length, cap)
    mujoco.mju_mulQuat(desired[3:], delta, pose[3:])
    return {**observation, "desired_goal": desired}


def benchmark(out):
    policies = [policy for policy in replication_policies() if policy.treatment == "refined"]
    cases = [Trial(seed, GOAL_DEG, direction)
             for seed, direction in zip(range(9900, 9916), cycle(TURN_AXES))]
    records, groups = [], []
    aggregate = {"direct": [], "waypoint": []}
    with gym.make(TASK) as env:
        for policy in policies:
            model = PPO.load(policy.path, device="cpu")
            direct = policy_controller(model)

            def follow_waypoint(observation, step):
                return direct(waypoint_observation(observation), step)

            for treatment, controller in (("direct", direct), ("waypoint", follow_waypoint)):
                rows = [score_trial(env, controller, case, "waypoint_test") for case in cases]
                records.extend({"training_seed": policy.seed, "treatment": treatment, **row} for row in rows)
                groups.append({"training_seed": policy.seed, "treatment": treatment, "trials": len(rows),
                               **summary(rows)})
                aggregate[treatment].extend(rows)
    for treatment, rows in aggregate.items():
        groups.append({"training_seed": "all", "treatment": treatment, "trials": len(rows), **summary(rows)})
    protocol = {
        "task": TASK,
        "waypoint_limit_deg": WAYPOINT_DEG,
        "score_goal": "Original 20-degree simulator goal",
        "treatments": ["direct", "waypoint"],
        "checkpoints": [{"training_seed": policy.seed, "sha256": digest(policy.path)} for policy in policies],
        "cases": [asdict(trial) for trial in cases],
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    write_results(out / "summary.csv", groups)
    write_results(out / "trials.csv", records)
    for treatment, rows in aggregate.items():
        metrics = summary(rows)
        print(f"{treatment}: {metrics['held_target']}/{len(rows)} holds, "
              f"{metrics['drops']} drops, {metrics['mean_final_error_deg']:.2f}° mean error", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    benchmark(args.out)


if __name__ == "__main__":
    main()
