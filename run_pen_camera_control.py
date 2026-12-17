"""Run axis-trained policies on MuJoCo RGB measurements in closed loop."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
import torch

from pen_axis_observation import AxisReading, axis_controller
from pen_benchmark import score_trial, write_results
from pen_camera import estimate_pen
from pen_camera_scenarios import SCENARIOS_BY_NAME, build_lens_effects, scenario_views
from pen_camera_sim import PenCameraRig
from pen_lab import TASK
from pen_policies import Policy, digest
from pen_trials import trials
from train_pen import finger_action


SPLITS = ("camera_control_pilot", "camera_control_test")
DEFAULT_PROFILES = ("truth", "day", "night", "night_task_lamp", "droplets")
LENS_SEED = 7302


class CameraStream:
    def __init__(self, rig, data, scenario, effects):
        self.rig = rig
        self.data = data
        self.scenario = scenario
        self.effects = effects
        self.frames = 0
        self.valid = 0
        self.missing_run = 0
        self.longest_gap = 0

    def measure(self, step):
        self.frames += 1
        images = scenario_views(self.scenario.capture(self.rig, self.data), self.scenario, self.effects)
        observation = estimate_pen(images)
        if observation.estimate is None:
            self.missing_run += 1
            self.longest_gap = max(self.longest_gap, self.missing_run)
            return None
        self.valid += 1
        self.missing_run = 0
        return AxisReading(observation.estimate.center_m, observation.estimate.axis, step)

    def counts(self):
        return {
            "camera_frames": self.frames,
            "valid_frames": self.valid,
            "longest_missing_run": self.longest_gap,
        }


def evaluate(policies, profiles, split, out):
    out.mkdir(parents=True, exist_ok=False)
    selected = [SCENARIOS_BY_NAME[profile] for profile in profiles if profile != "truth"]
    effects = build_lens_effects(selected, seed=LENS_SEED)
    plan = {
        "split": split,
        "reset_seeds": [trial.seed for trial in trials(split)],
        "lens_seed": LENS_SEED,
        "conditions": [asdict(scenario) for scenario in selected],
        "truth_axis_reference": "truth" in profiles,
        "policies": [{"seed": policy.seed, "treatment": policy.treatment,
                      "sha256": digest(policy.path)} for policy in policies],
    }
    (out / "design.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    results = []
    summary = []
    with gym.make(TASK) as env, PenCameraRig(env.unwrapped.model) as rig:
        hand = env.unwrapped
        for policy in policies:
            model = PPO.load(policy.path, device="cpu")
            if set(model.observation_space.spaces) != {"hand", "pen"}:
                raise ValueError(f"{policy.path} needs to be trained with --axis-features.")
            for profile in profiles:
                rows = []
                for trial in trials(split):
                    if profile == "truth":
                        stream = None
                        counts = {"camera_frames": 0, "valid_frames": 0, "longest_missing_run": 0}
                    else:
                        stream = CameraStream(rig, hand.data, SCENARIOS_BY_NAME[profile], effects)
                    controller = axis_controller(
                        model, hand.dt, finger_action, stream.measure if stream is not None else None
                    )
                    result = score_trial(env, controller, trial, split)
                    counts = stream.counts() if stream is not None else counts
                    rows.append({"training_seed": policy.seed, "treatment": policy.treatment,
                                 "condition": profile, **result, **counts})
                results.extend(rows)
                holds = sum(row["held_target"] for row in rows)
                drops = sum(row["dropped"] for row in rows)
                error = mean(row["final_error_deg"] for row in rows)
                frames = sum(row["camera_frames"] for row in rows)
                valid = sum(row["valid_frames"] for row in rows)
                summary.append({
                    "training_seed": policy.seed,
                    "treatment": policy.treatment,
                    "condition": profile,
                    "trials": len(rows),
                    "held": holds,
                    "dropped": drops,
                    "mean_final_error_deg": round(error, 6),
                    "camera_frames": frames,
                    "valid_frames": valid,
                })
                write_results(out / "trials.csv", results)
                write_results(out / "summary.csv", summary)
                print(f"Seed {policy.seed} {profile}: held {holds}/{len(rows)}, "
                      f"drops {drops}, mean {error:.2f}°, camera {valid}/{frames}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", nargs=3, metavar=("TRAINING_SEED", "TREATMENT", "ZIP"),
                        action="append", required=True)
    parser.add_argument("--split", choices=SPLITS, default="camera_control_pilot")
    parser.add_argument("--profiles", nargs="+", choices=("truth", *SCENARIOS_BY_NAME),
                        default=DEFAULT_PROFILES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        policies = [Policy(int(seed), treatment, Path(path)) for seed, treatment, path in args.policy]
        if len(set(args.profiles)) != len(args.profiles):
            raise ValueError("Pass each camera condition only once.")
        if len({(policy.seed, policy.treatment) for policy in policies}) != len(policies):
            raise ValueError("Every training seed and treatment pair must identify one policy.")
        gym.register_envs(gymnasium_robotics)
        torch.set_num_threads(1)
        evaluate(policies, args.profiles, args.split, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
