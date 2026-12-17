"""Measure saved Shadow Hand policies on matched contact-physics challenges."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean

import gymnasium as gym
import gymnasium_robotics
import mujoco
from stable_baselines3 import PPO
import torch

from pen_benchmark import score_trials, write_results
from pen_contact import PRESETS, PenContactDisturbance
from pen_lab import TASK
from pen_policies import digest, replication_policies
from pen_trials import SPLITS
from train_pen import policy_controller


CONTACT_TEST = "contact_test"


def evaluate_contacts(out: Path, conditions: tuple[str, ...]) -> None:
    policies = replication_policies()
    out.mkdir(parents=True, exist_ok=False)
    design = {
        "split": CONTACT_TEST,
        "reset_seed_start": SPLITS[CONTACT_TEST][0],
        "turns_per_condition": SPLITS[CONTACT_TEST][1],
        "mujoco": mujoco.__version__,
        "gymnasium_robotics": version("gymnasium-robotics"),
        "initial_state": "Nominal seeded reset, then override only pen–hand contact friction",
        "conditions": {name: asdict(PRESETS[name]) for name in conditions},
        "policies": [
            {"training_seed": policy.seed, "reward": policy.treatment, "sha256": digest(policy.path)}
            for policy in policies
        ],
    }
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    trials, summary = [], []
    for policy in policies:
        controller = policy_controller(PPO.load(policy.path, device="cpu"))
        identity = {"training_seed": policy.seed, "reward": policy.treatment}
        baseline = {}
        for condition in conditions:
            with PenContactDisturbance(gym.make(TASK), condition) as env:
                rows = list(score_trials(env, controller, CONTACT_TEST))
            by_seed = {row["seed"]: row for row in rows}
            if condition == "dry":
                baseline = by_seed
            stats = {
                "turns": len(rows),
                "held": sum(row["held_target"] for row in rows),
                "drops": sum(row["dropped"] for row in rows),
                "mean_final_error_deg": round(mean(row["final_error_deg"] for row in rows), 6),
                "gained_holds_vs_dry": sum(row["held_target"] > baseline[seed]["held_target"]
                                          for seed, row in by_seed.items()),
                "lost_holds_vs_dry": sum(row["held_target"] < baseline[seed]["held_target"]
                                        for seed, row in by_seed.items()),
            }
            trials.extend({**identity, "condition": condition, **row} for row in rows)
            summary.append({**identity, "condition": condition, **stats})
            write_results(out / "trials.csv", trials)
            write_results(out / "summary.csv", summary)
            print(
                f"{policy.seed} {policy.treatment} {condition}: held {stats['held']}/{stats['turns']}, "
                f"drops {stats['drops']}, mean error {stats['mean_final_error_deg']:.2f}°",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--disturbances", nargs="+", choices=tuple(name for name in PRESETS if name != "dry"),
        default=tuple(name for name in PRESETS if name != "dry"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.disturbances)) != len(args.disturbances):
        parser.error("Pass each contact disturbance only once.")
    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    evaluate_contacts(args.out, ("dry", *args.disturbances))


if __name__ == "__main__":
    main()
