"""Compare equal-budget goal curricula from the archived refined policies."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from pen_benchmark import score_trial, write_results
from pen_lab import TASK
from pen_policies import digest
from pen_rewards import ShapedReward, load_reward
from pen_trials import TURN_AXES, Trial
from train_pen import N_ENVS, ROLLOUT_SIZE, RelativeGoal, SmallTurns, policy_controller, summary


ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / "eureka-comparison" / "recipes" / "refined.json"
ARCHIVE = ROOT / "eureka-comparison" / "multi-seed" / "checkpoints"
TRAINING_SEEDS = (23, 41, 67)
ANGLES = (8., 12., 20.)
CONTROLLERS = ("starting", "fixed", "progressive")
FINAL_ANGLES = (12., 20.)
FIRST_RESET = 9600
REPEATS = 6
LEARNING_RATE = 1e-4


def held_out_trials():
    for index, (angle, _, direction) in enumerate(product(FINAL_ANGLES, range(REPEATS), TURN_AXES)):
        yield Trial(FIRST_RESET + index, angle, direction)


def schedule(treatment, steps):
    fractions = (steps // 8, 3 * steps // 8, steps // 2)
    goals = (ANGLES,) * 3 if treatment == "fixed" else (ANGLES[:1], ANGLES[:2], ANGLES)
    return tuple(zip(fractions, goals, strict=True))


def start_checkpoint(seed):
    return ARCHIVE / f"seed-{seed}" / "refined.zip"


def continuation_checkpoint(checkpoint_root, seed, treatment):
    return checkpoint_root / f"seed-{seed}" / f"{treatment}.zip"


def continue_training(seed, treatment, steps, checkpoint_root):
    recipe = load_reward(RECIPE)
    phases = schedule(treatment, steps)

    def make_env():
        env = SmallTurns()
        env.set_turn_angles(phases[0][1])
        return RelativeGoal(ShapedReward(env, recipe))

    training_seed = 1200 + seed
    envs = DummyVecEnv([make_env for _ in range(N_ENVS)])
    try:
        model = PPO.load(start_checkpoint(seed), env=envs, device="cpu", seed=training_seed,
                         learning_rate=LEARNING_RATE)
        initial_steps = model.num_timesteps
        for budget, angles in phases:
            envs.env_method("set_turn_angles", angles)
            model.learn(budget, reset_num_timesteps=False)
            print(f"seed {seed} {treatment}: {model.num_timesteps - initial_steps:,}/{steps:,} steps", flush=True)
        if model.num_timesteps - initial_steps != steps:
            raise RuntimeError("PPO exceeded the planned continuation budget")
        path = continuation_checkpoint(checkpoint_root, seed, treatment)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)
    finally:
        envs.close()


def evaluate(seeds, checkpoint_root, out):
    rows, groups = [], []
    test_cases = tuple(held_out_trials())
    with gym.make(TASK) as env:
        for seed, treatment in product(seeds, CONTROLLERS):
            path = (start_checkpoint(seed) if treatment == "starting" else
                    continuation_checkpoint(checkpoint_root, seed, treatment))
            model = PPO.load(path, device="cpu")
            controller = policy_controller(model, env.unwrapped.dt)
            for case in test_cases:
                rows.append({"training_seed": seed, "treatment": treatment,
                             **score_trial(env, controller, case, "curriculum_test")})
            print(f"scored seed {seed} {treatment}", flush=True)
        for seed, treatment, angle in product((*seeds, "all"), CONTROLLERS, FINAL_ANGLES):
            matching = [
                row for row in rows
                if (seed == "all" or row["training_seed"] == seed)
                and row["treatment"] == treatment and row["target_angle_deg"] == angle
            ]
            groups.append({
                "training_seed": seed, "treatment": treatment,
                "target_angle_deg": angle, "trials": len(matching), **summary(matching),
            })
    write_results(out / "trials.csv", rows)
    write_results(out / "summary.csv", groups)


def train(seeds, steps, out):
    checkpoint_root = out / "checkpoints"
    hashes = []
    for seed, treatment in product(seeds, CONTROLLERS):
        if treatment == "starting":
            path = start_checkpoint(seed)
        else:
            continue_training(seed, treatment, steps, checkpoint_root)
            path = continuation_checkpoint(checkpoint_root, seed, treatment)
        hashes.append({"training_seed": seed, "treatment": treatment, "sha256": digest(path)})
    protocol = {
        "simulator": TASK,
        "mujoco": mujoco.__version__,
        "torch": str(torch.__version__),
        "starting_seeds": seeds,
        "continuation_seeds": [1200 + seed for seed in seeds],
        "steps_per_continuation": steps,
        "learning_rate": LEARNING_RATE,
        "reward_recipe_sha256": digest(RECIPE),
        "schedules": {treatment: schedule(treatment, steps) for treatment in CONTROLLERS[1:]},
        "checkpoint_selection": "Final continuation step before any test",
        "checkpoints": hashes,
        "test_trials": [asdict(case) for case in held_out_trials()],
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    evaluate(seeds, checkpoint_root, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=65_536)
    parser.add_argument("--seeds", type=int, nargs="+", choices=TRAINING_SEEDS, default=TRAINING_SEEDS)
    parser.add_argument("--checkpoints", type=Path, help="Score saved continuations without training.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("training seeds must be unique")
    if args.checkpoints is None and (args.steps < 8 * ROLLOUT_SIZE or args.steps % (8 * ROLLOUT_SIZE)):
        parser.error(f"training budget must be a positive multiple of {8 * ROLLOUT_SIZE}")
    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.checkpoints is None:
        train(args.seeds, args.steps, args.out)
    else:
        evaluate(args.seeds, args.checkpoints, args.out)


if __name__ == "__main__":
    main()
