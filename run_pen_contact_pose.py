"""Run a paired 2×2 experiment crossing grip and pose-telemetry faults."""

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
from pen_contact import PRESETS, PenContactDisturbance
from pen_lab import TASK
from pen_policies import digest, replication_policies
from pen_pose_benchmark import score_pose_trial
from pen_sensor import PROFILES
from pen_trials import SPLITS, trials
from train_pen import policy_controller, summary


SPLIT = "contact_combined"
DRY, WET = "dry", "water_film_medium"
CLEAN, MIXED = "clean", "mixed"


def evaluate(out: Path) -> None:
    policies = replication_policies()
    cases = tuple(trials(SPLIT))
    out.mkdir(parents=True, exist_ok=False)
    design = {
        "split": SPLIT,
        "first_seed": SPLITS[SPLIT][0],
        "trials_per_cell": len(cases),
        "contacts": {name: asdict(PRESETS[name]) for name in (DRY, WET)},
        "telemetry": {name: asdict(PROFILES[name]) for name in (CLEAN, MIXED)},
        "pairing": "Same checkpoint, reset seeds, goals and telemetry RNG across contact cells",
        "policies": [
            {"training_seed": policy.seed, "reward": policy.treatment, "sha256": digest(policy.path)}
            for policy in policies
        ],
    }
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    scores, evidence, interactions = [], [], []
    for policy in policies:
        model = PPO.load(policy.path, device="cpu")
        identity = {"training_seed": policy.seed, "reward": policy.treatment}
        cells = {}
        for contact in (DRY, WET):
            with PenContactDisturbance(gym.make(TASK), contact) as env:
                controller = policy_controller(model, env.unwrapped.dt)
                for telemetry in (CLEAN, MIXED):
                    rows = [score_pose_trial(env, controller, case, SPLIT, telemetry) for case in cases]
                    cells[contact, telemetry] = {row["seed"]: row["held_target"] for row in rows}
                    evidence.extend({**identity, "contact": contact, **row} for row in rows)
                    stats = summary(rows)
                    scores.append({
                        **identity, "contact": contact, "telemetry": telemetry, "trials": len(rows),
                        **stats, "mean_telemetry_age_steps": round(mean(row["mean_age_steps"] for row in rows), 6),
                    })
                    print(f"{policy.seed} {policy.treatment} {contact} + {telemetry}: "
                          f"{stats['held_target']}/{len(rows)} holds, {stats['drops']} drops", flush=True)
        for case in cases:
            dry_clean = cells[DRY, CLEAN][case.seed]
            dry_mixed = cells[DRY, MIXED][case.seed]
            wet_clean = cells[WET, CLEAN][case.seed]
            wet_mixed = cells[WET, MIXED][case.seed]
            interactions.append({
                **identity, "seed": case.seed,
                "dry_clean_hold": dry_clean, "dry_mixed_hold": dry_mixed,
                "wet_clean_hold": wet_clean, "wet_mixed_hold": wet_mixed,
                "paired_interaction_holds": wet_mixed - wet_clean - dry_mixed + dry_clean,
            })
        write_results(out / "trials.csv", evidence)
        write_results(out / "summary.csv", scores)
        write_results(out / "interactions.csv", interactions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    evaluate(args.out)


if __name__ == "__main__":
    main()
