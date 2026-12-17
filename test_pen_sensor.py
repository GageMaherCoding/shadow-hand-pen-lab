"""Deterministic checks for coherent, episode-local pen measurements."""

import unittest

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from pen_lab import TASK
from pen_rewards import ShapedReward
from pen_sensor import CLEAN, PROFILES, ObservedPen, PenPoseSensor, PoseFault


def observation_at(step):
    pose = np.array([step / 100.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])
    telemetry = np.zeros(61)
    telemetry[48:54] = step
    telemetry[54:] = pose
    return {"achieved_goal": pose, "observation": telemetry, "desired_goal": pose.copy()}


class SensorTests(unittest.TestCase):
    def test_clean_delivers_original_observation(self):
        truth = observation_at(0)
        self.assertIs(PenPoseSensor(CLEAN, 42).observe(truth), truth)

    def test_disturbed_pose_updates_both_copies_without_touching_target(self):
        truth = observation_at(3)
        copy = {key: value.copy() for key, value in truth.items()}
        reading = PenPoseSensor(PROFILES["jitter"], 42).observe(truth)
        np.testing.assert_array_equal(reading["observation"][54:], reading["achieved_goal"])
        np.testing.assert_array_equal(reading["observation"][:54], copy["observation"][:54])
        np.testing.assert_array_equal(reading["desired_goal"], copy["desired_goal"])
        self.assertFalse(np.allclose(reading["achieved_goal"], copy["achieved_goal"]))
        self.assertAlmostEqual(np.linalg.norm(reading["achieved_goal"][3:]), 1.0)
        for key in truth:
            np.testing.assert_array_equal(truth[key], copy[key])

    def test_delay_ages_pose_and_twist_from_the_same_step(self):
        sensor = PenPoseSensor(PoseFault(delay_steps=2), 42)
        for step, measured_step in enumerate((0, 0, 0, 1, 2, 3)):
            reading = sensor.observe(observation_at(step))
            self.assertAlmostEqual(reading["achieved_goal"][0], measured_step / 100)
            np.testing.assert_array_equal(reading["observation"][48:54], measured_step)
            self.assertEqual(sensor.age_steps, step - measured_step)

    def test_outages_hold_a_coherent_sample_then_release_it(self):
        sensor = PenPoseSensor(PoseFault(outage_probability=1, outage_steps=2), 9)
        for step, measured_step in enumerate((0, 0, 0, 3, 3, 3, 6)):
            reading = sensor.observe(observation_at(step))
            self.assertAlmostEqual(reading["achieved_goal"][0], measured_step / 100)
            np.testing.assert_array_equal(reading["observation"][48:54], measured_step)
            self.assertEqual(sensor.in_outage, step != measured_step)

    def test_sensor_randomness_changes_only_with_its_seed(self):
        first = PenPoseSensor(PROFILES["mixed"], 31)
        repeat = PenPoseSensor(PROFILES["mixed"], 31)
        other = PenPoseSensor(PROFILES["mixed"], 32)
        differs = False
        for i in range(40):
            truth = observation_at(i)
            measured = first.observe(truth)
            np.testing.assert_array_equal(measured["observation"], repeat.observe(truth)["observation"])
            self.assertEqual(first.age_steps, repeat.age_steps)
            differs |= not np.array_equal(measured["observation"], other.observe(truth)["observation"])
        self.assertTrue(differs)

    def test_invalid_profiles_fail_before_training(self):
        for kwargs in ({"position_noise_mm": -1}, {"attitude_noise_deg": float("nan")},
                       {"delay_steps": 1.5}, {"outage_probability": 0.1}, {"outage_steps": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PoseFault(**kwargs)

    def test_real_mujoco_reward_and_state_ignore_telemetry_fault(self):
        gym.register_envs(gymnasium_robotics)
        recipe = {"axis_error": 2.0, "axis_progress": 3.0, "held_alignment": 0.22, "drop": 1.5}
        with (
            ShapedReward(gym.make(TASK), recipe) as truth,
            ObservedPen(ShapedReward(gym.make(TASK), recipe), [PROFILES["mixed"]], seed=13) as noisy,
        ):
            truth.reset(seed=13)
            noisy.reset(seed=13)
            changed = False
            for _ in range(16):
                action = np.zeros(truth.action_space.shape)
                ref, ref_reward, ref_end, ref_limit, _ = truth.step(action)
                obs, reward, ended, limited, _ = noisy.step(action)
                changed |= not np.array_equal(ref["achieved_goal"], obs["achieved_goal"])
                self.assertEqual((reward, ended, limited), (ref_reward, ref_end, ref_limit))
                np.testing.assert_array_equal(truth.unwrapped.data.qpos, noisy.unwrapped.data.qpos)
            self.assertTrue(changed)


if __name__ == "__main__":
    unittest.main()
