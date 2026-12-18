"""Check the scoring contract and exercise the simulator with saved policies."""

import ast
from collections import Counter
from contextlib import ExitStack
from itertools import product
from pathlib import Path
import subprocess
import sys
import unittest

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import PPO
import torch

from pen_benchmark import ANGLES, SPLITS, TURN_AXES, reset_for_trial, trials
from pen_lab import HoldTracker, TASK, axis_error, measure_controller
from pen_rewards import ShapedReward, load_reward, validate_reward
from run_pen_waypoints import WAYPOINT_DEG, waypoint_observation
from train_pen import RelativeGoal, SmallTurns, policy_controller


LAB = Path(__file__).resolve().parent


class ScoringTests(unittest.TestCase):
    def test_waypoint_limits_the_command_and_preserves_the_scored_goal(self):
        pose = np.array([0., 0., 0., 1., 0., 0., 0.])
        goal = pose.copy()
        turn = np.deg2rad(10)
        goal[3:] = [np.cos(turn), 0., np.sin(turn), 0.]
        observation = {"achieved_goal": pose, "desired_goal": goal}
        command = waypoint_observation(observation)
        self.assertAlmostEqual(axis_error(pose, observation["desired_goal"]), 20.0)
        self.assertAlmostEqual(axis_error(pose, command["desired_goal"]), WAYPOINT_DEG)
        self.assertAlmostEqual(axis_error(command["desired_goal"], goal), 20.0 - WAYPOINT_DEG)

    def test_hold_window_across_state_transitions(self):
        good = (5.0, True, 0.04)
        transitions = tuple(product((5.0, 5.01), (True, False), (0.04, 0.039)))
        for streak, already_dropped in product(range(12), (True, False)):
            prefix = [(7.0, True, 0.039 if already_dropped else 0.04)] + [good] * streak
            for step in transitions:
                history = [*prefix, step]
                tracker = HoldTracker()
                for observation in history:
                    tracker.update(*observation)
                ever_dropped = any(height < 0.04 for _, _, height in history)
                final_window = history[-10:]
                expected_hold = (
                    not ever_dropped and len(final_window) == 10
                    and all(angle <= 5.0 and contact for angle, contact, _ in final_window)
                )
                with self.subTest(streak=streak, already_dropped=already_dropped, step=step):
                    self.assertEqual(tracker.dropped, ever_dropped)
                    self.assertEqual(tracker.held_target, expected_hold)

    def test_splits_use_distinct_starts_and_balance_target_directions(self):
        seen = set()
        for split in SPLITS:
            with self.subTest(split=split):
                cases = list(trials(split))
                ids = {case.seed for case in cases}
                self.assertEqual(len(ids), len(cases))
                self.assertTrue(seen.isdisjoint(ids), f"{split} reuses a benchmark starting pose")
                seen.update(ids)
                expected = len(cases) // (len(ANGLES) * len(TURN_AXES))
                by_target = Counter((case.angle_deg, case.direction) for case in cases)
                self.assertEqual(by_target, dict.fromkeys(product(ANGLES, TURN_AXES), expected))

    def test_benchmark_does_not_import_training_rewards_or_policy_code(self):
        training_only = {"pen_rewards", "train_pen", "stable_baselines3", "torch"}
        for name in ("pen_lab.py", "pen_benchmark.py"):
            with self.subTest(file=name):
                tree = ast.parse((LAB / name).read_text(encoding="utf-8"), filename=name)
                imported = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imported.update(alias.name.split(".")[0] for alias in node.names)
                    if isinstance(node, ast.ImportFrom) and node.module:
                        imported.add(node.module.split(".")[0])
                self.assertFalse(
                    imported & training_only,
                    f"{name} should score simulator observations independently of training.",
                )

    def test_reward_selection_imports_without_simulator_packages(self):
        check = subprocess.run(
            [sys.executable, "-E", "-S", "-c", "import eureka_search"],
            cwd=LAB, capture_output=True, text=True,
        )
        self.assertEqual(check.returncode, 0, check.stderr)


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gym.register_envs(gymnasium_robotics)
        torch.set_num_threads(1)

    def assert_same_observation(self, reference, actual):
        self.assertEqual(set(reference), set(actual))
        for name in reference:
            np.testing.assert_array_equal(reference[name], actual[name], err_msg=name)

    def test_changing_goal_range_preserves_the_seeded_grasp(self):
        with SmallTurns() as env:
            env.set_turn_angles((8.0,))
            early, _ = env.reset(seed=14200)
            env.set_turn_angles((20.0,))
            late, _ = env.reset(seed=14200)
        np.testing.assert_array_equal(early["achieved_goal"], late["achieved_goal"])
        self.assertAlmostEqual(axis_error(early["achieved_goal"], early["desired_goal"]), 8.0)
        self.assertAlmostEqual(axis_error(late["achieved_goal"], late["desired_goal"]), 20.0)

    def test_reward_wrapper_keeps_physics_observations_and_episode_flags(self):
        recipe = load_reward(LAB / "eureka-comparison/recipes/refined.json")
        for seed in (42, 79):
            with self.subTest(seed=seed), ExitStack() as stack:
                stock = stack.enter_context(RelativeGoal(SmallTurns()))
                native = stack.enter_context(RelativeGoal(ShapedReward(SmallTurns(), {"native_rotation": 1})))
                refined = stack.enter_context(RelativeGoal(ShapedReward(SmallTurns(), recipe)))
                ref_obs, _ = stock.reset(seed=seed)
                for env in (native, refined):
                    obs, _ = env.reset(seed=seed)
                    self.assert_same_observation(ref_obs, obs)

                shape = (stock.spec.max_episode_steps, stock.action_space.shape[0])
                actions = np.random.default_rng(seed).uniform(-0.3, 0.3, size=shape)
                for action in actions:
                    ref_obs, ref_reward, ref_end, ref_limit, _ = stock.step(action)
                    for env in (native, refined):
                        obs, reward, ended, limited, info = env.step(action)
                        self.assert_same_observation(ref_obs, obs)
                        self.assertEqual((ended, limited), (ref_end, ref_limit))
                        data, reference = env.unwrapped.data, stock.unwrapped.data
                        np.testing.assert_array_equal(data.qpos, reference.qpos)
                        np.testing.assert_array_equal(data.qvel, reference.qvel)
                        self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
                        if env is native:
                            self.assertEqual(reward, ref_reward)
                    if ref_end or ref_limit:
                        break
                self.assertTrue(ref_end or ref_limit, "The parity check must reach an episode boundary.")

    def test_known_saved_policies_and_observed_steps_agree(self):
        case = next(case for case in trials("test") if case.seed == 4007)
        checkpoints = (
            ("standard-reward/policy.zip", 5.513463, False),
            ("eureka-comparison/policy.zip", 4.163506, True),
        )
        for path, known_angle, known_held in checkpoints:
            with self.subTest(policy=path), gym.make(TASK) as env:
                model = PPO.load(LAB / path, device="cpu")
                start = reset_for_trial(env, case)
                observed = []
                angle, dropped, held = measure_controller(
                    env, policy_controller(model), env.spec.max_episode_steps,
                    observation=start, on_step=observed.append,
                )
                self.assertGreaterEqual(len(observed), 10)
                self.assertEqual(observed[-1].angle_error_deg, angle)
                self.assertEqual(observed[-1].dropped, dropped)
                self.assertFalse(dropped)
                self.assertAlmostEqual(angle, known_angle, delta=0.02)
                self.assertEqual(held, known_held)
                self.assertEqual(held, all(
                    step.angle_error_deg <= 5.0 and step.has_contact for step in observed[-10:]
                ))

    def test_reward_recipes_reject_unknown_terms_and_invalid_weights(self):
        for recipe in ({}, {"pose": 1}, {"axis_error": -1}, {"axis_error": True},
                       {"axis_error": float("nan")}, {"axis_error": 0}):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                validate_reward(recipe)


if __name__ == "__main__":
    unittest.main()
