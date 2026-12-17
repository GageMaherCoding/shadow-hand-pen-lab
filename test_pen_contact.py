"""Check that contact scenarios alter only the intended physical interface."""

import unittest

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

from pen_contact import (
    INTEGRATION_STATE,
    PRESETS,
    PenContactDisturbance,
    compile_contact_model,
    pen_hand_geom_pairs,
)
from pen_lab import TASK


class PenContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gym.register_envs(gymnasium_robotics)

    def same_observation(self, left, right):
        self.assertEqual(set(left), set(right))
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])

    def test_dry_wrapper_is_identical_to_stock(self):
        with gym.make(TASK) as stock, PenContactDisturbance(gym.make(TASK), "dry") as dry:
            stock_obs, _ = stock.reset(seed=8000)
            dry_obs, _ = dry.reset(seed=8000)
            self.same_observation(stock_obs, dry_obs)
            actions = np.random.default_rng(75).uniform(-0.3, 0.3, (20, 20))
            for action in actions:
                stock_out = stock.step(action)
                dry_out = dry.step(action)
                self.same_observation(stock_out[0], dry_out[0])
                self.assertEqual(stock_out[1:4], dry_out[1:4])

    def test_explicit_pair_topology_at_dry_friction_preserves_physics(self):
        with gym.make(TASK) as env:
            env.reset(seed=8000)
            hand = env.unwrapped
            alternate = compile_contact_model(hand, PRESETS["dry"])
            alternate_data = mujoco.MjData(alternate)
            state = np.empty(mujoco.mj_stateSize(hand.model, INTEGRATION_STATE))
            mujoco.mj_getState(hand.model, hand.data, state, INTEGRATION_STATE)
            mujoco.mj_setState(alternate, alternate_data, state, INTEGRATION_STATE)
            mujoco.mj_forward(alternate, alternate_data)
            controls = np.random.default_rng(15).uniform(-0.1, 0.1, (12, hand.model.nu))
            for control in controls:
                hand.data.ctrl[:] = control
                alternate_data.ctrl[:] = control
                mujoco.mj_step(hand.model, hand.data, nstep=env.unwrapped.n_substeps)
                mujoco.mj_step(alternate, alternate_data, nstep=env.unwrapped.n_substeps)
                np.testing.assert_allclose(hand.data.qpos, alternate_data.qpos, rtol=0, atol=1e-12)
                np.testing.assert_allclose(hand.data.qvel, alternate_data.qvel, rtol=0, atol=1e-12)

    def test_disturbed_reset_keeps_pose_and_effective_contacts_are_scoped(self):
        with gym.make(TASK) as dry, PenContactDisturbance(gym.make(TASK), "water_film_heavy") as wet:
            dry_obs, _ = dry.reset(seed=8000)
            wet_obs, _ = wet.reset(seed=8000)
            self.same_observation(dry_obs, wet_obs)
            dry_hand, wet_hand = dry.unwrapped, wet.unwrapped
            np.testing.assert_array_equal(dry_hand.data.qpos, wet_hand.data.qpos)
            np.testing.assert_array_equal(dry_hand.data.qvel, wet_hand.data.qvel)
            np.testing.assert_array_equal(dry_hand.model.geom_friction, wet_hand.model.geom_friction)

            affected = set(map(frozenset, pen_hand_geom_pairs(dry_hand.model)))
            expected_pairs = dry_hand.model.npair + len(affected)
            self.assertEqual(wet_hand.model.npair, expected_pairs)
            dry_contacts = {tuple(contact.geom): contact for contact in dry_hand.data.contact}
            wet_contacts = {tuple(contact.geom): contact for contact in wet_hand.data.contact}
            self.assertEqual(dry_contacts.keys(), wet_contacts.keys())
            tested_pen = tested_other = 0
            for geom_pair, dry_contact in dry_contacts.items():
                wet_contact = wet_contacts[geom_pair]
                self.assertEqual(wet_contact.dim, dry_contact.dim)
                if frozenset(geom_pair) in affected:
                    tested_pen += 1
                    friction = dry_contact.friction * PRESETS["water_film_heavy"].friction_scale("")
                else:
                    tested_other += 1
                    friction = dry_contact.friction
                np.testing.assert_allclose(wet_contact.friction, friction, rtol=0, atol=1e-15)
            self.assertGreater(tested_pen, 0)
            self.assertGreater(tested_other, 0)

            actions = np.random.default_rng(75).uniform(-0.3, 0.3, (20, 20))
            for action in actions:
                dry_obs, *_ = dry.step(action)
                wet_obs, *_ = wet.step(action)
            self.assertGreater(np.linalg.norm(dry_obs["achieved_goal"] - wet_obs["achieved_goal"]), 1e-6)

    def test_patchy_grip_leaves_other_contact_pairs_dry(self):
        with gym.make(TASK) as env:
            model = env.unwrapped.model
            dry_pairs = set(map(frozenset, zip(model.pair_geom1, model.pair_geom2, strict=True)))
            for name in ("powder_on_thumb_index", "grit_on_palm"):
                preset = PRESETS[name]
                disturbed = compile_contact_model(env.unwrapped, preset)
                changed = identical = 0
                for pair_id, (first, second) in enumerate(zip(
                    disturbed.pair_geom1, disturbed.pair_geom2, strict=True
                )):
                    if frozenset((first, second)) in dry_pairs:
                        continue
                    finger = next(
                        geom for geom in (first, second) if model.geom(geom).name.startswith("robot0:")
                    )
                    scale = np.array(preset.friction_scale(model.geom(finger).name))
                    base = np.maximum(model.geom_friction[first], model.geom_friction[second])
                    expected = base[[0, 0, 1, 2, 2]] * scale
                    np.testing.assert_array_equal(disturbed.pair_friction[pair_id], expected)
                    changed += int(scale[0] != 1)
                    identical += int(scale[0] == 1)
                self.assertGreater(changed, 0)
                self.assertGreater(identical, 0)

    def test_reset_after_a_disturbed_episode_matches_a_fresh_env(self):
        condition = "water_film_medium"
        with (
            PenContactDisturbance(gym.make(TASK), condition) as reused,
            PenContactDisturbance(gym.make(TASK), condition) as fresh,
        ):
            reused.reset(seed=8000)
            for _ in range(12):
                reused.step(np.zeros(20))
            reused_obs, _ = reused.reset(seed=8001)
            fresh_obs, _ = fresh.reset(seed=8001)
            self.same_observation(reused_obs, fresh_obs)
            for _ in range(12):
                reused_obs, *_ = reused.step(np.zeros(20))
                fresh_obs, *_ = fresh.step(np.zeros(20))
                self.same_observation(reused_obs, fresh_obs)

    def test_randomized_profiles_replay_and_do_not_change_the_reset_distribution(self):
        conditions = ("dry", "water_film_light", "water_film_heavy")
        with (
            PenContactDisturbance(gym.make(TASK), conditions) as first,
            PenContactDisturbance(gym.make(TASK), conditions) as second,
            gym.make(TASK) as dry,
        ):
            seen = set()
            for episode in range(12):
                kwargs = {"seed": 23} if episode == 0 else {}
                first_obs, _ = first.reset(**kwargs)
                second_obs, _ = second.reset(**kwargs)
                dry_obs, _ = dry.reset(**kwargs)
                self.same_observation(first_obs, second_obs)
                self.same_observation(first_obs, dry_obs)
                self.assertEqual(first.condition, second.condition)
                seen.add(first.condition)
                action = np.zeros(20)
                first_step = first.step(action)
                second_step = second.step(action)
                self.same_observation(first_step[0], second_step[0])
            self.assertEqual(seen, set(conditions))


if __name__ == "__main__":
    unittest.main()
