"""Matched small-angle trials for evaluating Shadow Hand controllers."""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

from pen_lab import TASK, axis_error, measure_controller
from pen_trials import ANGLES, SPLITS, TURN_AXES, Trial, trials


def set_turn_goal(env, obs, angle_deg, direction):
    start = obs["achieved_goal"]
    target = start.copy()
    delta = np.empty(4)
    axis = np.array(TURN_AXES[direction])
    mujoco.mju_axisAngle2Quat(delta, axis, np.radians(angle_deg))
    # Post-multiplying turns around the pen's own x or y axis. Both are
    # perpendicular to its length, so 8° of rotation moves the pen axis 8°.
    mujoco.mju_mulQuat(target[3:], start[3:], delta)
    env.unwrapped.goal = target
    return {**obs, "desired_goal": target.copy()}


def reset_for_trial(env, trial):
    obs, _ = env.reset(seed=trial.seed)
    return set_turn_goal(env, obs, trial.angle_deg, trial.direction)


def score_trial(env, controller, trial, split):
    obs = reset_for_trial(env, trial)
    initial_error = axis_error(obs["achieved_goal"], obs["desired_goal"])
    error, dropped, held = measure_controller(
        env, controller, env.spec.max_episode_steps, observation=obs
    )
    return {
        "split": split,
        "seed": trial.seed,
        "direction": trial.direction,
        "target_angle_deg": trial.angle_deg,
        "initial_error_deg": round(initial_error, 6),
        "final_error_deg": round(error, 6),
        "dropped": int(dropped),
        "held_target": int(held),
    }


def score_trials(env, controller, split):
    for trial in trials(split):
        yield score_trial(env, controller, trial, split)


def neutral_results(split):
    gym.register_envs(gymnasium_robotics)
    with gym.make(TASK) as env:
        neutral = np.zeros(env.action_space.shape)
        yield from score_trials(env, lambda _obs, _step: neutral, split)


def write_results(out, results):
    with out.open("w", encoding="utf-8", newline="") as stream:
        report = csv.DictWriter(stream, fieldnames=list(results[0]))
        report.writeheader()
        report.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(SPLITS), default="development")
    parser.add_argument("--out", type=Path, help="Optionally save the individual trial results as CSV.")
    args = parser.parse_args()

    results = list(neutral_results(args.split))
    if args.out:
        write_results(args.out, results)

    held = sum(row["held_target"] for row in results)
    drops = sum(row["dropped"] for row in results)
    error = np.mean([row["final_error_deg"] for row in results])
    print(f"Neutral controller · {args.split} · {len(results)} matched turns")
    print(f"Held target: {held}/{len(results)}. Drops: {drops}/{len(results)}.")
    print(f"Mean final pen-axis error: {error:.2f}°.")


if __name__ == "__main__":
    main()
