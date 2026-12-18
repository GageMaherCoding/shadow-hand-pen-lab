"""Re-score all six archived policies and verify the paired benchmark."""

import csv

import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
import torch

from pen_benchmark import score_trials
from pen_lab import TASK
from pen_policies import REPLICATION, replication_policies
from train_pen import policy_controller


ANGLE_TOLERANCE = 1e-5


def archived_trials():
    with (REPLICATION / "paired-trials.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    result = {(int(row["training_seed"]), int(row["test_seed"])): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("The archived benchmark contains duplicate trial IDs")
    return result


def verify():
    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    expected = archived_trials()
    totals = {"standard": [0, 0, 0], "refined": [0, 0, 0]}
    checked = set()
    with gym.make(TASK) as env:
        for policy in replication_policies():
            model = PPO.load(policy.path, device="cpu")
            controller = policy_controller(model, env.unwrapped.dt)
            label = "eureka" if policy.treatment == "refined" else "standard"
            for row in score_trials(env, controller, "replication"):
                key = (policy.seed, row["seed"])
                recorded = expected[key]
                error = abs(row["final_error_deg"] - float(recorded[f"{label}_final_error_deg"]))
                if (row["direction"] != recorded["direction"]
                        or row["target_angle_deg"] != float(recorded["target_angle_deg"])
                        or row["held_target"] != int(recorded[f"{label}_held"])
                        or row["dropped"] != int(recorded[f"{label}_dropped"])
                        or error > ANGLE_TOLERANCE):
                    raise ValueError(f"Replay differs for {policy.treatment}, training/reset seeds {key}")
                checked.add((*key, policy.treatment))
                counts = totals[policy.treatment]
                counts[0] += int(row["held_target"])
                counts[1] += int(row["dropped"])
                counts[2] += 1
    expected_keys = {(*key, treatment) for key in expected for treatment in totals}
    if checked != expected_keys:
        raise ValueError("The replay did not score all archived trials for both treatments")
    for treatment, (holds, drops, turns) in totals.items():
        print(f"{treatment}: {holds}/{turns} holds, {drops} drops")
    print(f"Verified {len(checked)} policy rollouts against the archived trial records.")


if __name__ == "__main__":
    verify()
