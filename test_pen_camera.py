import unittest

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

from pen_benchmark import reset_for_trial
from pen_camera import CameraCalibration, CameraView, MARKER_SPAN_METERS, estimate_pen
from pen_camera_effects import lens_effect
from pen_camera_scenarios import SCENARIOS_BY_NAME, build_lens_effects, scenario_views
from pen_camera_sim import PenCameraRig, TaskLamp
from pen_lab import TASK, pen_axis
from pen_trials import Trial


def _calibration(origin) -> CameraCalibration:
    origin = np.asarray(origin, dtype=float)
    forward = -origin / np.linalg.norm(origin)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return CameraCalibration(origin, forward, up, 220.0, np.full(2, 127.5))


def _synthetic_views(center, axis, span=MARKER_SPAN_METERS):
    colors = (np.array([255, 0, 255]), np.array([255, 255, 0]))
    y, x = np.indices((256, 256))
    for origin in ((0.45, -0.4, 0.4), (-0.37, 0.27, 0.4), (0.32, 0.45, 0.42)):
        camera = _calibration(origin)
        rgb = np.full((256, 256, 3), 150, dtype=np.uint8)
        for sign, color in zip((-1, 1), colors, strict=True):
            px, py = camera.project(center + sign * axis * span / 2)
            rgb[(x - px) ** 2 + (y - py) ** 2 <= 5**2] = color
        yield CameraView(rgb, camera)


class PenCameraTests(unittest.TestCase):
    def setUp(self):
        self.center = np.array([0.018, -0.014, 0.027])
        self.axis = np.array([0.8, 0.2, 0.56])
        self.axis /= np.linalg.norm(self.axis)
        self.views = tuple(_synthetic_views(self.center, self.axis))

    def test_camera_projection_and_ray_are_inverses_in_front(self):
        camera = self.views[0].calibration
        direction = self.center - camera.origin_m
        ray = camera.ray(camera.project(self.center))
        np.testing.assert_allclose(ray, direction / np.linalg.norm(direction), atol=1e-12)
        self.assertIsNone(camera.project(camera.origin_m - camera.forward))

    def test_geometry_recovers_center_and_directed_axis(self):
        observation = estimate_pen(self.views)
        self.assertEqual(observation.status, "ok")
        self.assertIsNotNone(observation.estimate)
        estimate = observation.estimate
        np.testing.assert_allclose(estimate.center_m, self.center, atol=0.002)
        np.testing.assert_allclose(estimate.axis, self.axis, atol=0.012)
        self.assertGreater(estimate.confidence, 0.85)

    def test_one_occluded_view_is_tolerated(self):
        hidden = CameraView(np.zeros_like(self.views[0].rgb), self.views[0].calibration)
        observation = estimate_pen((hidden, *self.views[1:]))
        self.assertEqual(observation.status, "ok")
        self.assertLess(observation.estimate.confidence, 0.67)
        np.testing.assert_allclose(observation.estimate.center_m, self.center, atol=0.002)

    def test_missing_or_duplicate_views_cannot_create_a_pose(self):
        self.assertEqual(estimate_pen(self.views[:1]).status, "insufficient_marker_views")
        observation = estimate_pen((self.views[0], self.views[0]))
        self.assertIsNone(observation.estimate)
        self.assertEqual(observation.status, "inconsistent_geometry")

    def test_implausible_marker_distance_is_rejected(self):
        views = tuple(_synthetic_views(self.center, self.axis, span=0.135))
        observation = estimate_pen(views)
        self.assertIsNone(observation.estimate)
        self.assertEqual(observation.status, "unexpected_marker_spacing")

    def test_lens_defects_are_repeatable_sensor_only_changes(self):
        original = self.views[0].rgb.copy()
        for artifact in ("dust", "droplets", "glare"):
            with self.subTest(artifact=artifact):
                first = lens_effect(artifact, original.shape[:2], 55).apply(self.views[0])
                second = lens_effect(artifact, original.shape[:2], 55).apply(self.views[0])
                np.testing.assert_array_equal(first.rgb, second.rgb)
                np.testing.assert_array_equal(self.views[0].rgb, original)
                self.assertFalse(np.array_equal(first.rgb, original))
                self.assertIs(first.calibration, self.views[0].calibration)

    def test_two_view_ablation_keeps_the_same_lens_maps(self):
        three = SCENARIOS_BY_NAME["glare"]
        two = SCENARIOS_BY_NAME["glare_two_views"]
        effects = build_lens_effects((three, two))
        full_views = scenario_views(self.views, three, effects)
        reduced = scenario_views(self.views, two, effects)
        self.assertEqual(len(reduced), 2)
        for full, partial in zip(full_views[:2], reduced, strict=True):
            np.testing.assert_array_equal(full.rgb, partial.rgb)
        with self.assertRaisesRegex(ValueError, "requires at least 3 camera views"):
            scenario_views(self.views[:2], three, effects)

    def test_mujoco_rgb_lighting_preserves_physics_and_calibration(self):
        gym.register_envs(gymnasium_robotics)
        with gym.make(TASK) as env, PenCameraRig(env.unwrapped.model) as rig:
            pose = reset_for_trial(env, Trial(9000, 8.0, "local+x"))["achieved_goal"]
            hand = env.unwrapped
            state_flag = mujoco.mjtState.mjSTATE_INTEGRATION
            before = np.empty(mujoco.mj_stateSize(hand.model, state_flag))
            after = np.empty_like(before)
            diffuse = hand.model.light_diffuse.copy()
            mujoco.mj_getState(hand.model, hand.data, before, state_flag)
            day = rig.capture(hand.data)
            dark = rig.capture(hand.data, 0.0)
            assisted = rig.capture(hand.data, 0.0, task_lamp=TaskLamp())
            repeated = rig.capture(hand.data)
            mujoco.mj_getState(hand.model, hand.data, after, state_flag)
            np.testing.assert_array_equal(before, after)
            np.testing.assert_array_equal(diffuse, hand.model.light_diffuse)
            for nominal, no_light, once_again in zip(day, dark, repeated, strict=True):
                np.testing.assert_array_equal(nominal.rgb, once_again.rgb)
                np.testing.assert_array_equal(nominal.calibration.origin_m, no_light.calibration.origin_m)
                self.assertLess(no_light.rgb.mean(), nominal.rgb.mean())

            estimate = estimate_pen(day).estimate
            self.assertIsNotNone(estimate)
            self.assertGreater(estimate.axis @ pen_axis(pose[3:]), 0.999)
            np.testing.assert_allclose(estimate.center_m, pose[:3], atol=0.006)
            self.assertEqual(estimate_pen(dark).status, "insufficient_marker_views")
            self.assertEqual(estimate_pen(assisted).status, "ok")


if __name__ == "__main__":
    unittest.main()
