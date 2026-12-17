"""Replay a small Shadow Hand pen turn or score a neutral-action baseline."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np


TASK = "HandManipulatePenRotate-v1"
DEMO_SEED = 7
RAMP_STEPS = 15
DEMO_STEPS = 40
HOLD_STEPS = 10
ANGLE_TOLERANCE_DEG = 5.0
DROP_HEIGHT_METERS = 0.04

# Fixed position commands selected by searching short simulated rollouts.
# The wrist stays at its neutral command throughout the demo.
FINGER_TARGETS = {
    "FFJ3": -0.3083, "FFJ2": 0.3519, "FFJ1": 0.2233,
    "MFJ3": 0.2164, "MFJ2": -0.0386, "MFJ1": 0.3297,
    "RFJ3": 0.5858, "RFJ2": 0.6517, "RFJ1": 0.8,
    "THJ4": 0.1953, "THJ3": -0.2733, "THJ1": -0.1154, "THJ0": -0.6376,
}


def pen_axis(quaternion):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion)
    # The pen's long axis is its local z-axis, the third rotation-matrix column.
    return rotation.reshape(3, 3)[:, 2]


def axis_error(pose, goal):
    cosine = pen_axis(pose[3:]) @ pen_axis(goal[3:])
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def reset_demo(env):
    obs, _ = env.reset(seed=DEMO_SEED)
    start = obs["achieved_goal"]
    goal = start.copy()
    turn = np.empty(4)
    mujoco.mju_axisAngle2Quat(turn, np.array([1.0, 0.0, 0.0]), np.deg2rad(-12.0))
    mujoco.mju_mulQuat(goal[3:], turn, start[3:])
    env.unwrapped.goal = goal
    env.unwrapped._render_callback()
    return axis_error(start, goal)


def finger_commands(model):
    commands = np.zeros(model.nu)
    for joint, target in FINGER_TARGETS.items():
        actuator = model.actuator(f"robot0:A_{joint}").id
        commands[actuator] = target
    return commands


def pen_hand_contact(hand, pen_id, hand_ids):
    geom_bodies = hand.model.geom_bodyid
    for contact in hand.data.contact:
        first, second = geom_bodies[contact.geom1], geom_bodies[contact.geom2]
        if (first == pen_id and second in hand_ids) or (second == pen_id and first in hand_ids):
            return True
    return False


@dataclass
class HoldTracker:
    """Track the current uninterrupted hold and whether the pen ever fell."""

    dropped: bool = False
    consecutive_steps: int = 0

    def update(self, angle_error_deg: float, has_contact: bool, pen_height_m: float) -> None:
        self.dropped = self.dropped or pen_height_m < DROP_HEIGHT_METERS
        if angle_error_deg <= ANGLE_TOLERANCE_DEG and has_contact:
            self.consecutive_steps = min(HOLD_STEPS, self.consecutive_steps + 1)
        else:
            self.consecutive_steps = 0

    @property
    def held_target(self) -> bool:
        return self.consecutive_steps == HOLD_STEPS and not self.dropped


@dataclass(frozen=True)
class PenStep:
    angle_error_deg: float
    has_contact: bool
    dropped: bool
    pen_pose: np.ndarray


def measure_controller(
    env,
    controller,
    steps,
    observation=None,
    on_frame=None,
    *,
    on_step: Callable[[PenStep], None] | None = None,
):
    if steps < 1:
        raise ValueError("A pen rollout needs at least one step.")

    hand = env.unwrapped
    pen_id = hand.model.body("object").id
    hand_ids = {i for i in range(hand.model.nbody) if hand.model.body(i).name.startswith("robot0:")}
    hold = HoldTracker()
    for step in range(steps):
        action = controller(observation, step)
        observation, _, terminated, truncated, _ = env.step(action)
        pose = observation["achieved_goal"]
        error = axis_error(pose, observation["desired_goal"])
        contact = pen_hand_contact(hand, pen_id, hand_ids)
        hold.update(error, contact, float(pose[2]))
        if on_step is not None:
            on_step(PenStep(error, contact, hold.dropped, pose))
        if on_frame is not None:
            on_frame(env.render())
        if terminated or truncated:
            break

    return error, hold.dropped, hold.held_target


def measure(env, commands, steps, on_frame=None):
    def ramp(_observation, step):
        return commands * min(1.0, (step + 1) / RAMP_STEPS)

    return measure_controller(env, ramp, steps, on_frame=on_frame)


def demo(env, record):
    start_error = reset_demo(env)
    commands = finger_commands(env.unwrapped.model)
    if record is None:
        final_error, dropped, held_target = measure(env, commands, DEMO_STEPS)
    else:
        import imageio.v2 as imageio

        with imageio.get_writer(record, fps=16, codec="libx264", pixelformat="yuv420p") as writer:
            first = env.render()
            for _ in range(10):
                writer.append_data(first)
            final_error, dropped, held_target = measure(env, commands, DEMO_STEPS, writer.append_data)
            last = env.render()
            for _ in range(18):
                writer.append_data(last)

    print(f"Scripted turn, seed {DEMO_SEED}: {start_error:.2f}° → {final_error:.2f}° pen-axis error")
    print(f"Dropped: {dropped}. Held target and contact for the last {HOLD_STEPS} steps: {held_target}.")


def baseline(env, episodes, seed):
    neutral = np.zeros(env.action_space.shape)
    results = []
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        results.append(measure(env, neutral, env.spec.max_episode_steps))
    errors, drops, successes = zip(*results, strict=True)
    print(f"Neutral commands, {episodes} official target draws, starting seed {seed}")
    print(f"Held target: {sum(successes)}/{episodes}. Drops: {sum(drops)}/{episodes}.")
    print(f"Mean final pen-axis error: {np.mean(errors):.2f}°.")


def view_demo(env, once):
    import mujoco.viewer

    hand = env.unwrapped
    commands = finger_commands(hand.model)
    reset_demo(env)
    with mujoco.viewer.launch_passive(hand.model, hand.data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            for name, value in hand.mujoco_renderer.default_cam_config.items():
                if isinstance(value, np.ndarray):
                    getattr(window.cam, name)[:] = value
                else:
                    setattr(window.cam, name, value)

        step = 0
        while window.is_running():
            # Pause briefly on the starting and ending poses before replaying.
            with window.lock():
                if step == 0:
                    reset_demo(env)
                elif 15 <= step < 15 + DEMO_STEPS:
                    env.step(commands * min(1.0, (step - 14) / RAMP_STEPS))
            window.sync()
            time.sleep(hand.dt)
            step += 1
            if step == 15 + DEMO_STEPS + 25:
                if once:
                    break
                step = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--view", action="store_true", help="Open the interactive MuJoCo camera view.")
    mode.add_argument("--record", type=Path, metavar="MP4", help="Save a replay of the scripted turn.")
    mode.add_argument("--baseline", type=int, metavar="EPISODES", help="Evaluate neutral commands on native targets.")
    parser.add_argument("--seed", type=int, default=1000, help="First seed for the neutral baseline.")
    parser.add_argument("--once", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.baseline is not None and args.baseline < 1:
        parser.error("baseline needs at least one episode")

    gym.register_envs(gymnasium_robotics)
    render_mode = "rgb_array" if args.record else None
    with gym.make(TASK, render_mode=render_mode, width=768, height=576) as env:
        if args.view:
            view_demo(env, args.once)
        elif args.baseline is not None:
            baseline(env, args.baseline, args.seed)
        else:
            demo(env, args.record)


if __name__ == "__main__":
    main()
