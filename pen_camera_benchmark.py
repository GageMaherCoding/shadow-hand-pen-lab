"""Measure camera estimates against MuJoCo ground truth on matched pen trajectories."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
import torch

from pen_benchmark import reset_for_trial, write_results
from pen_camera import MARKER_SPAN_METERS, estimate_pen
from pen_camera_scenarios import LENS_SEED, SCENARIOS, TASK_LAMP, build_lens_effects, scenario_views
from pen_camera_sim import DEFAULT_VIEWS, FRAME_SIZE, PenCameraRig
from pen_lab import TASK, measure_controller, pen_axis
from pen_trials import ANGLES, TURN_AXES, Trial
from train_pen import policy_controller


TRIAL_SEEDS = range(9050, 9066)
SAMPLE_STEPS = (0, 20, 50, 100)
AXIS_LIMIT_DEG = 5.0
LAB = Path(__file__).resolve().parent


def camera_trials(seeds: range = TRIAL_SEEDS):
    directions = tuple(TURN_AXES)
    for index, seed in enumerate(seeds):
        angle = ANGLES[index // len(directions) % len(ANGLES)]
        yield Trial(seed, angle, directions[index % len(directions)])


def sample_rollout(env, controller, trial, capture):
    initial = reset_for_trial(env, trial)
    step_number = 0
    capture(trial, step_number, initial["achieved_goal"])

    def capture_at_step(observation):
        nonlocal step_number
        step_number += 1
        if step_number in SAMPLE_STEPS:
            capture(trial, step_number, observation.pen_pose)

    measure_controller(env, controller, SAMPLE_STEPS[-1], initial, on_step=capture_at_step)


def estimate_row(trial, step, pose, scenario: str, views):
    result = estimate_pen(views)
    estimate = result.estimate
    row = {
        "seed": trial.seed,
        "target_angle_deg": trial.angle_deg,
        "direction": trial.direction,
        "step": step,
        "scenario": scenario,
        "status": result.status,
        "axis_error_deg": None,
        "center_error_mm": None,
        "confidence": None,
        "reprojection_rms_px": None,
    }
    if estimate is not None:
        similarity = estimate.axis @ pen_axis(pose[3:])
        row.update(
            axis_error_deg=round(float(np.degrees(np.arccos(np.clip(similarity, -1, 1)))), 6),
            center_error_mm=round(float(1000 * np.linalg.norm(estimate.center_m - pose[:3])), 6),
            confidence=round(estimate.confidence, 6),
            reprojection_rms_px=round(estimate.reprojection_rms_px, 6),
        )
    return row


def _gallery(path, panels):
    rows = (len(panels) + 2) // 3
    gallery = Image.new("RGB", (3 * FRAME_SIZE, rows * (FRAME_SIZE + 32)), "#152032")
    painter = ImageDraw.Draw(gallery)
    font = ImageFont.load_default(size=15)
    for index, (label, rgb) in enumerate(panels.items()):
        column, row = index % 3, index // 3
        x, y = column * FRAME_SIZE, row * (FRAME_SIZE + 32)
        gallery.paste(Image.fromarray(rgb), (x, y))
        painter.text((x + 8, y + FRAME_SIZE + 6), label, fill="#FFFFFF", font=font)
    gallery.save(path)


def summarize_rows(rows, names):
    summaries = {}
    for name in names:
        selected = [row for row in rows if row["scenario"] == name]
        errors = [row["axis_error_deg"] for row in selected if row["status"] == "ok"]
        center = [row["center_error_mm"] for row in selected if row["status"] == "ok"]
        summaries[name] = {
            "samples": len(selected),
            "valid": len(errors),
            "within_5_deg": sum(error <= AXIS_LIMIT_DEG for error in errors),
            "median_axis_error_deg": round(float(np.median(errors)), 3) if errors else None,
            "p95_axis_error_deg": round(float(np.percentile(errors, 95)), 3) if errors else None,
            "median_center_error_mm": round(float(np.median(center)), 3) if center else None,
            "statuses": dict(Counter(row["status"] for row in selected)),
        }
    return summaries


def run(policy_path: Path, output: Path):
    policy = PPO.load(policy_path, device="cpu")
    controller = policy_controller(policy)
    effects = build_lens_effects()
    panels = {}
    evidence = []
    with gym.make(TASK) as env, PenCameraRig(env.unwrapped.model) as rig:
        hand = env.unwrapped

        def measure_frame(trial, step, pose):
            cache = {}
            for scenario in SCENARIOS:
                light_key = (scenario.illumination, scenario.task_lamp)
                if light_key not in cache:
                    cache[light_key] = scenario.capture(rig, hand.data)
                views = scenario_views(cache[light_key], scenario, effects)
                evidence.append(estimate_row(trial, step, pose, scenario.name, views))
                if trial.seed == TRIAL_SEEDS.start and step == 50 and scenario.views == len(DEFAULT_VIEWS):
                    panels[scenario.name] = views[0].rgb

        for trial in camera_trials():
            sample_rollout(env, controller, trial, measure_frame)

    summaries = summarize_rows(evidence, (scenario.name for scenario in SCENARIOS))
    output.mkdir(parents=True, exist_ok=True)
    write_results(output / "frames.csv", evidence)
    if panels:
        _gallery(output / "same-view-conditions.png", panels)
    manifest = {
        "simulator": {"task": TASK, "mujoco": version("mujoco"), "gymnasium_robotics": version("gymnasium-robotics")},
        "policy_sha256": sha256(policy_path.read_bytes()).hexdigest(),
        "trial_seed_range": [TRIAL_SEEDS.start, TRIAL_SEEDS.stop - 1],
        "sample_steps": list(SAMPLE_STEPS),
        "view_azimuth_elevation_deg": DEFAULT_VIEWS,
        "frame_size_px": FRAME_SIZE,
        "marker_span_m": MARKER_SPAN_METERS,
        "lens_mask_seed_start": LENS_SEED,
        "task_lamp": asdict(TASK_LAMP),
        "scenarios": [asdict(scenario) for scenario in SCENARIOS],
        "summary": summaries,
    }
    (output / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for name, result in summaries.items():
        median = result["median_axis_error_deg"]
        median_display = "unavailable" if median is None else f"{median}°"
        print(f"{name}: {result['valid']}/{result['samples']} valid, "
              f"{result['within_5_deg']}/{result['samples']} within 5°, "
              f"median valid error {median_display}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=LAB / "eureka-comparison/policy.zip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    run(args.policy, args.out)


if __name__ == "__main__":
    main()
