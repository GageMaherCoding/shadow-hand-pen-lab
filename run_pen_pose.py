"""Evaluate saved Shadow Hand policies on matched pose telemetry faults."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
import torch

from pen_benchmark import write_results
from pen_lab import TASK
from pen_policies import Policy, digest, replication_policies
from pen_pose_benchmark import POSE_SPLITS, score_pose_trials
from pen_sensor import PROFILES
from pen_trials import SPLITS
from train_pen import policy_controller


def evaluate(policies, split, profiles, out):
    out.mkdir(parents=True, exist_ok=False)
    design = {
        "split": split,
        "reset_seed_start": SPLITS[split][0],
        "turns_per_profile": SPLITS[split][1],
        "sensor_seed": "same as the independent simulator reset seed",
        "profiles": {name: asdict(PROFILES[name]) for name in profiles},
        "policies": [
            {"training_seed": policy.seed, "treatment": policy.treatment,
             "file": policy.path.name, "sha256": digest(policy.path)}
            for policy in policies
        ],
    }
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")

    summary = []
    results = []
    with gym.make(TASK) as env:
        for policy in policies:
            controller = policy_controller(PPO.load(policy.path, device="cpu"), env.unwrapped.dt)
            for profile in profiles:
                rows = list(score_pose_trials(env, controller, split, [profile]))
                key = {"training_seed": policy.seed, "treatment": policy.treatment}
                results.extend({**key, **row} for row in rows)
                total = len(rows)
                holds = sum(row["held_target"] for row in rows)
                drops = sum(row["dropped"] for row in rows)
                error = mean(row["final_error_deg"] for row in rows)
                summary.append({
                    **key,
                    "profile": profile,
                    "trials": total,
                    "held": holds,
                    "dropped": drops,
                    "mean_final_error_deg": round(error, 6),
                    "mean_age_steps": round(mean(row["mean_age_steps"] for row in rows), 6),
                })
                print(f"Seed {policy.seed:2d} {policy.treatment:14s} {profile:12s} "
                      f"held {holds:2d}/{total}, drops {drops:2d}, mean {error:.2f}°", flush=True)
                write_results(out / "trials.csv", results)
                write_results(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=POSE_SPLITS, default="pose_development")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=tuple(PROFILES))
    parser.add_argument("--policy", nargs=3, metavar=("TRAINING_SEED", "TREATMENT", "ZIP"),
                        action="append", help="Repeat to evaluate policies other than the frozen replication set.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        policies = ([Policy(int(seed), treatment, Path(path)) for seed, treatment, path in args.policy]
                    if args.policy else replication_policies())
        if len({(policy.seed, policy.treatment) for policy in policies}) != len(policies):
            raise ValueError("Every training seed and treatment pair must identify one policy.")
        if len(set(args.profiles)) != len(args.profiles):
            raise ValueError("Pass each evaluation profile only once.")
        gym.register_envs(gymnasium_robotics)
        torch.set_num_threads(1)
        evaluate(policies, args.split, args.profiles, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
