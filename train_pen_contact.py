"""Compare dry and contact-randomized continuation from the same PPO checkpoints."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from pen_benchmark import score_trials, write_results
from pen_contact import ALL_PRESETS, GENERALIZATION_PRESETS, PenContactDisturbance
from pen_lab import TASK
from pen_policies import Policy, digest, replication_policies
from pen_rewards import ShapedReward, load_reward
from pen_trials import SPLITS
from train_pen import (
    N_ENVS,
    ROLLOUT_SIZE,
    RelativeGoal,
    RewardReflectionLog,
    SmallTurns,
    policy_controller,
    summary,
)


TEST_SPLIT = "contact_generalization"
INITIAL_SEEDS = (23, 41)
PROGRESS_EVERY = 20_480
LEARNING_RATE = 1e-4
TRAINING_CONDITIONS = {
    "dry_continuation": ("dry",),
    "contact_randomization": ("dry", "water_film_light", "water_film_medium", "water_film_heavy"),
}
TEST_CONDITIONS = ("dry", *GENERALIZATION_PRESETS)
RECIPE_PATH = Path(__file__).resolve().parent / "eureka-comparison" / "recipes" / "refined.json"


def fine_tune(initial: Policy, conditions: tuple[str, ...], steps: int, out: Path) -> Path:
    out.mkdir()
    recipe = load_reward(RECIPE_PATH)
    continuation_seed = 1000 + initial.seed

    def environment(index):
        contact = PenContactDisturbance(SmallTurns(), conditions, seed=continuation_seed + index)
        return RelativeGoal(ShapedReward(contact, recipe))

    train_env = DummyVecEnv([lambda index=index: environment(index) for index in range(N_ENVS)])
    try:
        model = PPO.load(initial.path, env=train_env, device="cpu", seed=continuation_seed,
                         learning_rate=LEARNING_RATE)
        start = model.num_timesteps
        progress = []
        reflection = RewardReflectionLog(recipe)
        for stop in range(0, steps, PROGRESS_EVERY):
            budget = min(PROGRESS_EVERY, steps - stop)
            model.learn(budget, reset_num_timesteps=False, callback=reflection)
            continuation_steps = model.num_timesteps - start
            progress.append({
                "initial_steps": start,
                "continuation_steps": continuation_steps,
                **reflection.take_means(),
            })
            write_results(out / "progress.csv", progress)
            print(f"Seed {initial.seed} {out.name}: {continuation_steps:,}/{steps:,} continuation steps", flush=True)
        if model.num_timesteps - start != steps:
            raise RuntimeError("PPO did not use the planned continuation budget.")
        checkpoint = out / "policy.zip"
        model.save(checkpoint)
        return checkpoint
    finally:
        train_env.close()


def score_continuations(checkpoints: list[Policy], out: Path) -> None:
    scores, trials = [], []
    for checkpoint in checkpoints:
        controller = policy_controller(PPO.load(checkpoint.path, device="cpu"))
        for condition in TEST_CONDITIONS:
            with PenContactDisturbance(gym.make(TASK), condition) as env:
                rows = list(score_trials(env, controller, TEST_SPLIT))
            identity = {"initial_training_seed": checkpoint.seed, "checkpoint": checkpoint.treatment,
                        "condition": condition}
            stats = summary(rows)
            scores.append({**identity, "trials": len(rows), **stats})
            trials.extend({**identity, **row} for row in rows)
            write_results(out / "summary.csv", scores)
            write_results(out / "trials.csv", trials)
            print(
                f"Seed {checkpoint.seed} {checkpoint.treatment} {condition}: "
                f"{stats['held_target']}/{len(rows)} holds, {stats['drops']} drops",
                flush=True,
            )


def run(steps: int, out: Path) -> None:
    starts = sorted((policy for policy in replication_policies()
                     if policy.treatment == "refined" and policy.seed in INITIAL_SEEDS),
                    key=lambda policy: policy.seed)
    if tuple(start.seed for start in starts) != INITIAL_SEEDS:
        raise ValueError("Could not find both frozen refined-reward starting checkpoints.")
    out.mkdir(parents=True, exist_ok=False)
    first_seed, trials_per_condition = SPLITS[TEST_SPLIT]
    design = {
        "continuation_steps": steps,
        "learning_rate": LEARNING_RATE,
        "recipe_sha256": digest(RECIPE_PATH),
        "starts": [
            {"initial_training_seed": start.seed, "initial_checkpoint_sha256": digest(start.path),
             "continuation_seed": 1000 + start.seed}
            for start in starts
        ],
        "training_conditions": {
            arm: {name: asdict(ALL_PRESETS[name]) for name in conditions}
            for arm, conditions in TRAINING_CONDITIONS.items()
        },
        "checkpoint_selection": "Final continuation step, frozen before evaluation",
        "test_split": TEST_SPLIT,
        "test_first_seed": first_seed,
        "test_trials_per_condition": trials_per_condition,
        "test_conditions": {name: asdict(ALL_PRESETS[name]) for name in TEST_CONDITIONS},
    }
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    checkpoints = []
    for start in starts:
        seed_dir = out / f"seed-{start.seed}"
        seed_dir.mkdir()
        checkpoints.append(Policy(start.seed, "starting_refined", start.path))
        for arm, conditions in TRAINING_CONDITIONS.items():
            model_path = fine_tune(start, conditions, steps, seed_dir / arm)
            checkpoints.append(Policy(start.seed, arm, model_path))
    frozen = [
        {"initial_training_seed": checkpoint.seed, "checkpoint": checkpoint.treatment,
         "sha256": digest(checkpoint.path)}
        for checkpoint in checkpoints
    ]
    (out / "frozen-checkpoints.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    score_continuations(checkpoints, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=81_920)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < ROLLOUT_SIZE or args.steps % ROLLOUT_SIZE:
        parser.error(f"step budget must be a positive multiple of {ROLLOUT_SIZE}")
    gym.register_envs(gymnasium_robotics)
    torch.set_num_threads(1)
    run(args.steps, args.out)


if __name__ == "__main__":
    main()
