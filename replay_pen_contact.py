"""Record a matched dry and disturbed pen turn with the same policy."""

import argparse
from itertools import zip_longest
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
import torch

from pen_benchmark import reset_for_trial, write_results
from pen_contact import PRESETS, PenContactDisturbance, pen_hand_geom_pairs
from pen_lab import TASK, axis_error, measure_controller
from pen_trials import trials
from replay_policy import caption_frame
from run_pen_contact import CONTACT_TEST
from train_pen import policy_controller


VISUAL_STATE = mujoco.mjtState.mjSTATE_PHYSICS


def render_contact_turn(policy, trial, condition, trace=None):
    with (
        PenContactDisturbance(gym.make(TASK), condition) as simulation,
        gym.make(TASK, render_mode="rgb_array", width=480, height=352) as visual,
    ):
        initial = reset_for_trial(simulation, trial)
        visual.reset(seed=trial.seed)
        physical, rendered = simulation.unwrapped, visual.unwrapped
        rendered.goal = initial["desired_goal"].copy()
        state = np.empty(mujoco.mj_stateSize(physical.model, VISUAL_STATE))
        pen_pairs = set(map(frozenset, pen_hand_geom_pairs(physical.model))) if trace is not None else set()
        step_number = 0
        frames = []
        title = f"{condition.replace('_', ' ').capitalize()} · {trial.angle_deg:g}° target · {trial.seed}"

        def frame(error, status):
            mujoco.mj_getState(physical.model, physical.data, state, VISUAL_STATE)
            mujoco.mj_setState(rendered.model, rendered.data, state, VISUAL_STATE)
            mujoco.mj_forward(rendered.model, rendered.data)
            return caption_frame(visual.render(), title, error, status)

        def record(step):
            nonlocal step_number
            step_number += 1
            if step.dropped:
                status = "Pen dropped"
            else:
                status = "In contact" if step.has_contact else "No pen contact"
            frames.append(frame(step.angle_error_deg, status))
            if trace is not None:
                trace.append(contact_trace_row(physical, pen_pairs, condition, step_number, step))

        start = axis_error(initial["achieved_goal"], initial["desired_goal"])
        frames.extend([frame(start, "Starting position")] * 10)
        error, dropped, held = measure_controller(
            simulation, policy_controller(policy), simulation.spec.max_episode_steps,
            observation=initial, on_step=record,
        )
        if dropped:
            status = "Pen dropped"
        else:
            status = "Held the target" if held else "Target not held"
        frames.extend([frame(error, status)] * 20)
    print(f"{condition}: {status.lower()}, final error {error:.6f}°")
    return frames


def contact_trace_row(physical, pen_pairs, condition, step_number, step):
    loads = []
    friction = []
    force = np.empty(6)
    for index, contact in enumerate(physical.data.contact):
        if contact.efc_address < 0 or frozenset(contact.geom) not in pen_pairs:
            continue
        mujoco.mj_contactForce(physical.model, physical.data, index, force)
        loads.append(force[0])
        friction.append(contact.friction[0])
    return {
        "condition": condition,
        "step": step_number,
        "time_s": round(step_number * physical.dt, 6),
        "angle_error_deg": round(step.angle_error_deg, 6),
        "pen_height_mm": round(1_000 * float(step.pen_pose[2]), 6),
        "in_contact": int(step.has_contact),
        "dropped": int(step.dropped),
        "active_pen_contacts": len(loads),
        "normal_load_n": round(float(sum(loads)), 6),
        "minimum_sliding_friction": min(friction) if friction else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--condition", choices=tuple(name for name in PRESETS if name != "dry"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Save true contact forces, pen height, and scored state as CSV.")
    args = parser.parse_args()
    trial = next((trial for trial in trials(CONTACT_TEST) if trial.seed == args.seed), None)
    if trial is None:
        parser.error(f"seed {args.seed} is outside the fixed contact benchmark")
    if not args.policy.is_file() or args.out.suffix.lower() != ".mp4":
        parser.error("provide a saved policy and an MP4 output path")
    if args.trace is not None and args.trace.suffix.lower() != ".csv":
        parser.error("--trace must be a CSV path")

    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    trace = [] if args.trace is not None else None
    dry = render_contact_turn(model, trial, "dry", trace)
    wet = render_contact_turn(model, trial, args.condition, trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=16, codec="libx264", pixelformat="yuv420p") as writer:
        for left, right in zip_longest(dry, wet):
            writer.append_data(np.concatenate((dry[-1] if left is None else left,
                                               wet[-1] if right is None else right), axis=1))
    if args.trace is not None:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        write_results(args.trace, trace)
    print(f"Recorded {args.out}")


if __name__ == "__main__":
    main()
