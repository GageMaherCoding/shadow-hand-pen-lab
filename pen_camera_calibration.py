"""Measure the effect of a camera mount shift while old calibration is still in use."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from typing import Sequence

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import PPO
import torch

from pen_benchmark import write_results
from pen_camera import CameraView
from pen_camera_benchmark import (
    AXIS_LIMIT_DEG,
    SAMPLE_STEPS,
    camera_trials,
    estimate_row,
    sample_rollout,
    summarize_rows,
)
from pen_camera_sim import DEFAULT_VIEWS, PenCameraRig
from pen_lab import TASK
from train_pen import policy_controller


TRIAL_SEEDS = range(9150, 9166)
AZIMUTH_SHIFTS_DEG = (2, 5)
SHIFTED_CAMERA = 0
HIGH_CONFIDENCE = 0.6
CENTER_LIMIT_MM = 10.0
LAB = Path(__file__).resolve().parent


def shifted_mount(azimuth_delta_deg: float) -> tuple[tuple[float, float], ...]:
    return tuple(
        (azimuth + azimuth_delta_deg, elevation) if index == SHIFTED_CAMERA else (azimuth, elevation)
        for index, (azimuth, elevation) in enumerate(DEFAULT_VIEWS)
    )


def stale_calibration(
    actual: Sequence[CameraView], nominal: Sequence[CameraView],
) -> tuple[CameraView, ...]:
    return tuple(
        CameraView(view.rgb, reference.calibration) if index == SHIFTED_CAMERA else view
        for index, (view, reference) in enumerate(zip(actual, nominal, strict=True))
    )


def _score_case(rows, trial, step, pose, name, views):
    row = estimate_row(trial, step, pose, name, views)
    confidence = row["confidence"]
    wrong = (confidence is not None and confidence >= HIGH_CONFIDENCE
             and (row["axis_error_deg"] > AXIS_LIMIT_DEG or row["center_error_mm"] > CENTER_LIMIT_MM))
    row["high_confidence_out_of_tolerance"] = int(wrong)
    rows.append(row)


def run(policy_path: Path, out: Path):
    model = PPO.load(policy_path, device="cpu")
    controller = policy_controller(model)
    rows = []
    displacement = {}
    with ExitStack() as stack:
        env = stack.enter_context(gym.make(TASK))
        hand = env.unwrapped
        base = stack.enter_context(PenCameraRig(hand.model))
        moved = {shift: stack.enter_context(PenCameraRig(hand.model, shifted_mount(shift)))
                 for shift in AZIMUTH_SHIFTS_DEG}

        def capture(trial, step, pose):
            nominal = base.capture(hand.data)
            _score_case(rows, trial, step, pose, "nominal", nominal)
            for shift, rig in moved.items():
                actual = rig.capture(hand.data)
                if shift not in displacement:
                    old = nominal[SHIFTED_CAMERA].calibration.origin_m
                    new = actual[SHIFTED_CAMERA].calibration.origin_m
                    displacement[shift] = round(float(1000 * np.linalg.norm(new - old)), 3)
                stale = stale_calibration(actual, nominal)
                conditions = {
                    "stale_three": stale,
                    "stale_two": stale[:2],
                    "recalibrated": actual,
                    "skip_moved": actual[1:],
                }
                for condition, views in conditions.items():
                    _score_case(rows, trial, step, pose, f"bump_{shift}deg_{condition}", views)

        for trial in camera_trials(TRIAL_SEEDS):
            sample_rollout(env, controller, trial, capture)

    summary = summarize_rows(rows, dict.fromkeys(row["scenario"] for row in rows))
    for name, result in summary.items():
        result["high_confidence_out_of_tolerance"] = sum(
            row["high_confidence_out_of_tolerance"] for row in rows if row["scenario"] == name
        )
        print(f"{name}: {result['valid']}/{result['samples']} valid, "
              f"median center error {result['median_center_error_mm']} mm, "
              f"{result['high_confidence_out_of_tolerance']} confident out of tolerance")

    out.mkdir(parents=True, exist_ok=True)
    write_results(out / "frames.csv", rows)
    manifest = {
        "policy_sha256": sha256(policy_path.read_bytes()).hexdigest(),
        "trial_seed_range": [TRIAL_SEEDS.start, TRIAL_SEEDS.stop - 1],
        "sample_steps": list(SAMPLE_STEPS),
        "shifted_camera_index": SHIFTED_CAMERA,
        "azimuth_shifts_deg": AZIMUTH_SHIFTS_DEG,
        "actual_camera_displacement_mm": displacement,
        "high_confidence_cutoff": HIGH_CONFIDENCE,
        "position_tolerance_mm": CENTER_LIMIT_MM,
        "axis_tolerance_deg": AXIS_LIMIT_DEG,
        "summary": summary,
    }
    (out / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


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
