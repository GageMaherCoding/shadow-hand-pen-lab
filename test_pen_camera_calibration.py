import unittest

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from pen_benchmark import reset_for_trial
from pen_camera import CameraCalibration, CameraView
from pen_camera_calibration import shifted_mount, stale_calibration
from pen_camera_sim import PenCameraRig
from pen_lab import TASK
from pen_trials import Trial


class PenCameraCalibrationTests(unittest.TestCase):
    def test_stale_metadata_does_not_change_pixels_or_other_camera(self):
        calibration = CameraCalibration(
            np.zeros(3), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]),
            220.0, np.full(2, 127.5),
        )
        reference = CameraView(np.zeros((3, 3, 3), dtype=np.uint8), calibration)
        different = CameraCalibration(np.ones(3), calibration.forward, calibration.up,
                                      calibration.focal_px, calibration.principal_px)
        moved = CameraView(np.full((3, 3, 3), 255, dtype=np.uint8), different)
        first, second = stale_calibration((moved, reference), (reference, reference))
        self.assertIs(first.rgb, moved.rgb)
        self.assertIs(first.calibration, calibration)
        self.assertIs(second, reference)

    def test_mujoco_mount_really_moves_only_one_camera(self):
        gym.register_envs(gymnasium_robotics)
        with gym.make(TASK) as env:
            reset_for_trial(env, Trial(9150, 8.0, "local+x"))
            hand = env.unwrapped
            with PenCameraRig(hand.model) as base, PenCameraRig(hand.model, shifted_mount(5)) as moved:
                nominal = base.capture(hand.data)
                actual = moved.capture(hand.data)
        displacement = np.linalg.norm(nominal[0].calibration.origin_m - actual[0].calibration.origin_m)
        expected = 2 * 0.43 * np.cos(np.radians(45)) * np.sin(np.radians(5) / 2)
        self.assertAlmostEqual(displacement, expected, delta=1e-6)
        self.assertFalse(np.array_equal(nominal[0].rgb, actual[0].rgb))
        for reference, unchanged in zip(nominal[1:], actual[1:], strict=True):
            np.testing.assert_array_equal(reference.rgb, unchanged.rgb)
            np.testing.assert_array_equal(reference.calibration.origin_m, unchanged.calibration.origin_m)


if __name__ == "__main__":
    unittest.main()
