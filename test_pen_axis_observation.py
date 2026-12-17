"""Enforce the information boundary for the camera-compatible policy."""

import unittest

import mujoco
import numpy as np

from pen_axis_observation import AxisFeatures, AxisReading, reading_from_pose


def raw_observation():
    pose = np.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0])
    return {"observation": np.zeros(61), "achieved_goal": pose.copy(), "desired_goal": pose.copy()}


class AxisObservationTests(unittest.TestCase):
    def test_roll_about_pen_axis_produces_identical_features(self):
        first = raw_observation()
        rolled = raw_observation()
        mujoco.mju_axisAngle2Quat(rolled["achieved_goal"][3:], np.array([0.0, 0.0, 1.0]), 1.6)
        first_input = AxisFeatures(0.04).encode(first, reading_from_pose(first, 0), 0)
        rolled_input = AxisFeatures(0.04).encode(rolled, reading_from_pose(rolled, 0), 0)
        np.testing.assert_allclose(first_input["pen"], rolled_input["pen"], atol=1e-7)

    def test_camera_features_cannot_leak_hidden_pen_telemetry(self):
        clean = raw_observation()
        corrupted = raw_observation()
        corrupted["observation"][48:] = np.nan
        corrupted["achieved_goal"][:] = np.nan
        reading = AxisReading(np.array([0.01, 0.02, 0.1]), np.array([0.0, 0.0, 1.0]), 0)
        expected = AxisFeatures(0.04).encode(clean, reading, 0)
        actual = AxisFeatures(0.04).encode(corrupted, reading, 0)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])
        fallback = AxisFeatures(0.04).encode(corrupted, None, 0)
        self.assertTrue(np.isfinite(fallback["pen"]).all())
        self.assertEqual(fallback["pen"][-1], 0.0)

    def test_no_new_reading_keeps_last_measurement_and_increases_age(self):
        obs = raw_observation()
        features = AxisFeatures(0.04)
        reading = AxisReading(np.array([0.03, 0.01, 0.1]), np.array([0.0, 0.0, 1.0]), 0)
        first = features.encode(obs, reading, 0)["pen"]
        missing = features.encode(obs, None, 2)["pen"]
        np.testing.assert_array_equal(first[:9], missing[:9])
        self.assertEqual(first[-1], 1.0)
        self.assertEqual(missing[-1], 0.0)
        self.assertAlmostEqual(float(missing[-2]), 2 / 25)

    def test_velocity_uses_measurement_time_and_ignores_older_packets(self):
        obs = raw_observation()
        features = AxisFeatures(0.04)
        axis = np.array([0.0, 0.0, 1.0])
        features.encode(obs, AxisReading(np.array([0.0, 0.0, 0.1]), axis, 0), 0)
        state = features.encode(obs, AxisReading(np.array([0.01, 0.0, 0.1]), axis, 2), 3)["pen"]
        self.assertAlmostEqual(float(state[9]), 2 * 0.01 / (2 * 0.04))
        stale = features.encode(obs, AxisReading(np.array([0.1, 0.0, 0.1]), axis, 1), 4)["pen"]
        np.testing.assert_array_equal(state[:15], stale[:15])

    def test_future_or_invalid_readings_are_rejected(self):
        features = AxisFeatures(0.04)
        obs = raw_observation()
        for reading in (AxisReading(np.zeros(3), np.ones(3), 3),
                        AxisReading(np.zeros(3), np.zeros(3), 0)):
            with self.subTest(reading=reading), self.assertRaises(ValueError):
                features.encode(obs, reading, 0)


if __name__ == "__main__":
    unittest.main()
