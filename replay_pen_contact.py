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

from pen_benchmark import reset_for_trial
from pen_contact import PRESETS, PenContactDisturbance
from pen_lab import TASK, axis_error, measure_controller
from pen_trials import trials
from replay_policy import caption_frame
from run_pen_contact import CONTACT_TEST
from train_pen import policy_controller


VISUAL_STATE = mujoco.mjtState.mjSTATE_PHYSICS


def render_contact_turn(policy, trial, condition):
    with (
        PenContactDisturbance(gym.make(TASK), condition) as simulation,
        gym.make(TASK, render_mode="rgb_array", width=480, height=352) as visual,
    ):
        initial = reset_for_trial(simulation, trial)
        visual.reset(seed=trial.seed)
        physical, rendered = simulation.unwrapped, visual.unwrapped
        rendered.goal = initial["desired_goal"].copy()
        state = np.empty(mujoco.mj_stateSize(physical.model, VISUAL_STATE))
        frames = []
        title = f"{condition.replace('_', ' ').capitalize()} · {trial.angle_deg:g}° target · {trial.seed}"

        def frame(error, status):
            mujoco.mj_getState(physical.model, physical.data, state, VISUAL_STATE)
            mujoco.mj_setState(rendered.model, rendered.data, state, VISUAL_STATE)
            mujoco.mj_forward(rendered.model, rendered.data)
            return caption_frame(visual.render(), title, error, status)

        def record(step):
            if step.dropped:
                status = "Pen dropped"
            else:
                status = "In contact" if step.has_contact else "No pen contact"
            frames.append(frame(step.angle_error_deg, status))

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--condition", choices=tuple(name for name in PRESETS if name != "dry"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trial = next((trial for trial in trials(CONTACT_TEST) if trial.seed == args.seed), None)
    if trial is None:
        parser.error(f"seed {args.seed} is outside the fixed contact benchmark")
    if not args.policy.is_file() or args.out.suffix.lower() != ".mp4":
        parser.error("provide a saved policy and an MP4 output path")

    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    dry = render_contact_turn(model, trial, "dry")
    wet = render_contact_turn(model, trial, args.condition)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=16, codec="libx264", pixelformat="yuv420p") as writer:
        for left, right in zip_longest(dry, wet):
            writer.append_data(np.concatenate((dry[-1] if left is None else left,
                                               wet[-1] if right is None else right), axis=1))
    print(f"Recorded {args.out}")


if __name__ == "__main__":
    main()
