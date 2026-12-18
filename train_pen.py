"""Train CPU PPO on small pen turns with optional reward and sensor experiments."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from pen_axis_observation import AxisObservation, axis_controller
from pen_benchmark import ANGLES, SPLITS, TURN_AXES, score_trials, set_turn_goal, write_results
from pen_lab import TASK, pen_axis
from pen_pose_benchmark import score_pose_trials
from pen_rewards import ShapedReward, load_reward
from pen_sensor import PROFILES, ObservedPen


N_ENVS = 4
N_STEPS = 256
ROLLOUT_SIZE = N_ENVS * N_STEPS


def finger_action(action):
    """Keep Farama's two wrist targets at zero and pass the 18 finger targets."""
    return np.pad(action, (2, 0))


def add_relative_turn(observation):
    current_rotation = np.empty(9)
    mujoco.mju_quat2Mat(current_rotation, observation["achieved_goal"][3:])
    goal_axis = pen_axis(observation["desired_goal"][3:])
    local_goal = current_rotation.reshape(3, 3).T @ goal_axis
    # A straight-ahead goal is [0, 0, 1] in the pen frame. Center and scale
    # this feature so a small turn is visible next to the joint observations.
    relative = (10.0 * (local_goal - np.array([0.0, 0.0, 1.0]))).astype(np.float32)
    return {**observation, "relative_turn": relative}


class SmallTurns(gym.ActionWrapper):
    def __init__(self):
        super().__init__(gym.make(TASK, reward_type="dense"))
        self.action_space = gym.spaces.Box(-1.0, 1.0, (18,), dtype=np.float32)
        self.turn_angles = ANGLES

    def action(self, action):
        return finger_action(action)

    def set_turn_angles(self, angles):
        """Change the target angles sampled from the next episode onward."""
        values = tuple(angles)
        if not values or not all(0 < angle <= 180 for angle in values):
            raise ValueError("turn angles must be a non-empty sequence in (0, 180]")
        self.turn_angles = values

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        angle = float(self.np_random.choice(self.turn_angles))
        direction = str(self.np_random.choice(tuple(TURN_AXES)))
        return set_turn_goal(self, obs, angle, direction), info


class RelativeGoal(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict({
            **env.observation_space.spaces,
            "relative_turn": gym.spaces.Box(-20.0, 20.0, (3,), dtype=np.float32),
        })

    def observation(self, observation):
        return add_relative_turn(observation)


def policy_observation(model, observation):
    if "relative_turn" in model.observation_space.spaces:
        observation = add_relative_turn(observation)
    return {name: observation[name] for name in model.observation_space.spaces}


def policy_controller(model, timestep=None):
    if set(model.observation_space.spaces) == {"hand", "pen"}:
        if timestep is None:
            raise ValueError("An axis policy needs the simulator control timestep.")
        return axis_controller(model, timestep, finger_action)

    def choose(observation, _step):
        action, _ = model.predict(policy_observation(model, observation), deterministic=True)
        return finger_action(action)

    return choose


def evaluate(model, env, split):
    return list(score_trials(env, policy_controller(model, env.unwrapped.dt), split))


def summary(rows):
    return {
        "held_target": sum(row["held_target"] for row in rows),
        "drops": sum(row["dropped"] for row in rows),
        "mean_final_error_deg": float(np.mean([row["final_error_deg"] for row in rows])),
    }


def selection_key(metrics):
    # Held target takes priority over the angle, so a drop is never credited
    # as a successful turn even if the pen lands at a convenient orientation.
    return (metrics["held_target"], -metrics["drops"], -metrics["mean_final_error_deg"])


class RewardReflectionLog(BaseCallback):
    """Average each weighted training-reward term between saved checkpoints."""

    def __init__(self, recipe):
        super().__init__()
        self.sums = dict.fromkeys(recipe, 0.0)
        self.samples = 0

    def _on_step(self):
        for info in self.locals["infos"]:
            for term, value in info["reward_terms"].items():
                self.sums[term] += value
            self.samples += 1
        return True

    def take_means(self):
        values = {
            f"reward_{term}": total / self.samples if self.samples else None
            for term, total in self.sums.items()
        }
        self.sums = dict.fromkeys(self.sums, 0.0)
        self.samples = 0
        return values


def train(args):
    recipe = load_reward(args.reward_spec) if args.reward_spec else None
    args.out.mkdir(parents=True, exist_ok=False)
    reflection_log = RewardReflectionLog(recipe) if recipe else None
    if recipe:
        (args.out / "reward.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    if args.pose_train or args.pose_validate:
        sensor_config = {
            "training_seed": args.seed,
            "training_steps": args.steps,
            "axis_only": args.axis_features,
            "training_profiles": {name: asdict(PROFILES[name]) for name in args.pose_train or []},
            "development_profiles": {name: asdict(PROFILES[name]) for name in args.pose_validate or []},
        }
        (args.out / "pose-config.json").write_text(json.dumps(sensor_config, indent=2) + "\n", encoding="utf-8")

    def make_env(index):
        env = SmallTurns()
        if recipe:
            env = ShapedReward(env, recipe)
        if args.pose_train:
            profiles = (PROFILES[name] for name in args.pose_train)
            env = ObservedPen(env, profiles, seed=args.seed + index)
        if args.axis_features:
            return AxisObservation(env)
        return RelativeGoal(env) if args.goal_features else env

    train_env = DummyVecEnv([lambda index=index: make_env(index) for index in range(N_ENVS)])
    try:
        model = PPO(
            "MultiInputPolicy",
            train_env,
            device="cpu",
            seed=args.seed,
            learning_rate=3e-4,
            n_steps=N_STEPS,
            batch_size=128,
            n_epochs=5,
            gamma=0.98,
            policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.5},
        )
        progress = []
        best_key = None
        best_step = 0
        with gym.make(TASK) as eval_env:
            while True:
                if args.pose_validate:
                    rows = list(score_pose_trials(
                        eval_env, policy_controller(model, eval_env.unwrapped.dt),
                        "pose_development", args.pose_validate
                    ))
                else:
                    rows = evaluate(model, eval_env, "development")
                metrics = summary(rows)
                step = model.num_timesteps
                terms = reflection_log.take_means() if reflection_log else {}
                progress.append({"training_steps": step, **metrics, **terms})
                write_results(args.out / "progress.csv", progress)
                print(
                    f"{step:>7,} steps · development: held {metrics['held_target']}/{len(rows)}, "
                    f"drops {metrics['drops']}/{len(rows)}, mean angle {metrics['mean_final_error_deg']:.2f}°",
                    flush=True,
                )
                key = selection_key(metrics)
                if best_key is None or key > best_key:
                    best_key = key
                    best_step = step
                    model.save(args.out / "best.zip")
                    write_results(args.out / "best-development.csv", rows)
                if step >= args.steps:
                    break
                budget = min(args.eval_every, args.steps - step)
                model.learn(budget, reset_num_timesteps=False, callback=reflection_log)

        model.save(args.out / "final.zip")
        (args.out / "best-step.txt").write_text(f"{best_step}\n", encoding="utf-8")
    finally:
        train_env.close()


def evaluate_only(args):
    model = PPO.load(args.policy, device="cpu")
    with gym.make(TASK) as env:
        rows = evaluate(model, env, args.split)
    metrics = summary(rows)
    write_results(args.out, rows)
    print(
        f"{args.split}: held {metrics['held_target']}/{len(rows)}, "
        f"drops {metrics['drops']}/{len(rows)}, mean angle {metrics['mean_final_error_deg']:.2f}°"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    training = sub.add_parser("train")
    training.add_argument("--steps", type=int, default=204_800)
    training.add_argument("--eval-every", type=int, default=20_480)
    training.add_argument("--seed", type=int, default=19)
    features = training.add_mutually_exclusive_group()
    features.add_argument("--goal-features", action="store_true", help="Include the turn direction in the pen's frame.")
    features.add_argument("--axis-features", action="store_true", help="Train using 3D center and axis measurements and hand encoders.")
    training.add_argument("--reward-spec", type=Path, help="Train from a bounded JSON reward recipe instead of the stock reward.")
    training.add_argument("--pose-train", nargs="+", choices=PROFILES,
                          help="Sample one of these pose fault profiles at each training reset.")
    training.add_argument("--pose-validate", nargs="+", choices=PROFILES,
                          help="Pick checkpoints on these profiles using the reserved pose development split.")
    training.add_argument("--out", required=True, type=Path)
    scoring = sub.add_parser("evaluate")
    scoring.add_argument("--policy", required=True, type=Path)
    scoring.add_argument("--split", choices=tuple(SPLITS), required=True)
    scoring.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "train" and any(value < ROLLOUT_SIZE or value % ROLLOUT_SIZE
                                    for value in (args.steps, args.eval_every)):
        parser.error(f"training and evaluation intervals must be positive multiples of {ROLLOUT_SIZE}")
    if args.mode == "train" and args.pose_validate and len(set(args.pose_validate)) != len(args.pose_validate):
        parser.error("pass each development profile to --pose-validate only once")

    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    if args.mode == "train":
        train(args)
    else:
        evaluate_only(args)


if __name__ == "__main__":
    main()
