"""Bounded task rewards for the Shadow Hand's local Eureka experiment."""

import json
import math
from pathlib import Path

import gymnasium as gym

from pen_lab import ANGLE_TOLERANCE_DEG, DROP_HEIGHT_METERS, axis_error, pen_hand_contact


REWARD_TERMS = frozenset({
    "native_rotation", "axis_error", "axis_progress", "grip", "held_alignment", "drop",
})
MAX_WEIGHT = 10.0


def validate_reward(recipe):
    """Accept only known reward terms with finite, nonnegative weights."""
    if not isinstance(recipe, dict) or not recipe:
        raise ValueError("A reward recipe must be a nonempty JSON object.")
    if set(recipe) - REWARD_TERMS:
        raise ValueError(f"Unknown reward term. Choose from {', '.join(sorted(REWARD_TERMS))}.")

    weights = {}
    for name, weight in recipe.items():
        if type(weight) not in (int, float) or not 0 <= weight <= MAX_WEIGHT:
            raise ValueError(f"Weight {name!r} must be a number from 0 to {MAX_WEIGHT:g}.")
        weights[name] = float(weight)
    if not any(weights.values()):
        raise ValueError("At least one reward weight must be positive.")
    return weights


def load_reward(path):
    """Read and validate a declarative reward recipe without running its contents."""
    return validate_reward(json.loads(Path(path).read_text(encoding="utf-8")))


class ShapedReward(gym.Wrapper):
    """Replace the scalar reward and log the contribution of each chosen term."""

    def __init__(self, env, recipe):
        super().__init__(env)
        self.weights = validate_reward(recipe)
        self.hand = self.unwrapped
        self.pen_id = self.hand.model.body("object").id
        self.hand_ids = {
            i for i in range(self.hand.model.nbody)
            if self.hand.model.body(i).name.startswith("robot0:")
        }

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        pose = obs["achieved_goal"]
        self.previous_error = axis_error(pose, obs["desired_goal"])
        self.dropped = bool(pose[2] < DROP_HEIGHT_METERS)
        return obs, info

    def step(self, action):
        obs, native_reward, terminated, truncated, info = self.env.step(action)
        pose = obs["achieved_goal"]
        error = axis_error(pose, obs["desired_goal"])
        self.dropped = self.dropped or bool(pose[2] < DROP_HEIGHT_METERS)
        contact = not self.dropped and pen_hand_contact(self.hand, self.pen_id, self.hand_ids)

        # Error and progress are expressed in radians. Contact gates the
        # alignment bonus so a dropped pen cannot earn points for lining up.
        components = {
            "native_rotation": float(native_reward),
            "axis_error": -math.radians(error),
            "axis_progress": math.radians(self.previous_error - error),
            "grip": 0.0 if contact else -1.0,
            "held_alignment": math.exp(-0.5 * (error / ANGLE_TOLERANCE_DEG) ** 2) if contact else 0.0,
            "drop": -float(self.dropped),
        }
        self.previous_error = error
        terms = {name: components[name] * weight for name, weight in self.weights.items()}
        return obs, sum(terms.values()), terminated, truncated, {**info, "reward_terms": terms}
