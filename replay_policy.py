"""Record a trained Shadow Hand policy on a fixed pen-turn trial."""

import argparse
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from pen_benchmark import SPLITS, reset_for_trial, trials
from pen_lab import TASK, axis_error, measure_controller, pen_axis
from train_pen import policy_controller


def caption_frame(frame, title, error, state):
    height, width = frame.shape[:2]
    canvas = Image.new("RGB", (width, height + 64), "#152032")
    canvas.paste(Image.fromarray(frame), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, height + 8), title, font=ImageFont.load_default(size=20), fill="#FFFFFF")
    draw.text(
        (16, height + 35),
        f"Error {error:.2f}°   |   {state}   |   Ghost pen shows the target",
        font=ImageFont.load_default(size=16),
        fill="#D4E1F0",
    )
    return np.asarray(canvas)


def replay(policy, trial, split, out, label="Shadow Hand"):
    with (
        gym.make(TASK) as env,
        gym.make(TASK, render_mode="rgb_array", width=768, height=576) as visual,
        imageio.get_writer(out, fps=16, codec="libx264", pixelformat="yuv420p") as writer,
    ):
        hand, visual_hand = env.unwrapped, visual.unwrapped
        obs = reset_for_trial(env, trial)
        choose_action = policy_controller(policy, env.unwrapped.dt)
        palm = hand.data.body("robot0:palm")
        start_palm = palm.xmat.reshape(3, 3).copy()
        start_pen = start_palm.T @ pen_axis(obs["achieved_goal"][3:])
        visual.reset(seed=trial.seed)
        visual_hand.goal = obs["desired_goal"].copy()
        title = f"{label} · {trial.angle_deg:g}° target · {split} seed {trial.seed}"

        def frame(error, state):
            # Farama's rendering callback moves the ghost pen and updates its
            # simulator state. Render a copy so that the rollout stays untouched.
            mujoco.mj_copyData(visual_hand.data, visual_hand.model, hand.data)
            return caption_frame(visual.render(), title, error, state)

        start_error = axis_error(obs["achieved_goal"], obs["desired_goal"])
        first = frame(start_error, "Starting position")
        for _ in range(10):
            writer.append_data(first)

        final_pen_pose = obs["achieved_goal"]

        def record(step):
            nonlocal final_pen_pose
            final_pen_pose = step.pen_pose
            state = "Pen dropped" if step.dropped else "In contact" if step.has_contact else "No pen contact"
            writer.append_data(frame(step.angle_error_deg, state))

        error, dropped, held = measure_controller(
            env, choose_action, env.spec.max_episode_steps, observation=obs, on_step=record
        )
        outcome = "Held the target" if held else "Pen dropped" if dropped else "Target not held"
        final_palm = palm.xmat.reshape(3, 3)
        final_pen = final_palm.T @ pen_axis(final_pen_pose[3:])
        in_hand_turn = np.degrees(np.arccos(np.clip(start_pen @ final_pen, -1, 1)))
        palm_turn = np.degrees(np.arccos(np.clip((np.trace(start_palm.T @ final_palm) - 1) / 2, -1, 1)))
        last = frame(error, outcome)
        for _ in range(20):
            writer.append_data(last)

    print(f"{split} seed {trial.seed}: {start_error:.2f}° → {error:.2f}°; {outcome.lower()}")
    print(f"Pen axis changed {in_hand_turn:.2f}° relative to the palm; palm turned {palm_turn:.2f}°.")
    print(f"Replay: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path, help="Local PPO model archive.")
    parser.add_argument("--split", choices=tuple(SPLITS), default="selection")
    parser.add_argument("--seed", required=True, type=int, help="One of the trial seeds in the split.")
    parser.add_argument("--out", required=True, type=Path, help="Output MP4 file.")
    parser.add_argument("--label", default="Shadow Hand", help="Short controller name shown in the replay.")
    args = parser.parse_args()

    trial = next((case for case in trials(args.split) if case.seed == args.seed), None)
    if trial is None:
        parser.error(f"seed {args.seed} is not in the {args.split} split")
    if not args.policy.is_file():
        parser.error(f"policy file does not exist: {args.policy}")
    if args.out.suffix.lower() != ".mp4":
        parser.error("--out must be an MP4 file")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    gym.register_envs(gymnasium_robotics)
    policy = PPO.load(args.policy, device="cpu")
    if policy.action_space.shape != (18,):
        parser.error("expected the trained policy to have 18 finger controls")
    replay(policy, trial, args.split, args.out, args.label)


if __name__ == "__main__":
    main()
