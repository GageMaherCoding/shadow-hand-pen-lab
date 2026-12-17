"""Roll-free policy observations from hand encoders and a measured pen axis."""

from dataclasses import dataclass
from typing import Callable

import gymnasium as gym
import numpy as np

from pen_lab import pen_axis


HAND_FEATURES = 48
PEN_FEATURES = 17
MAX_AGE = 25


@dataclass(frozen=True, slots=True)
class AxisReading:
    center_m: np.ndarray
    axis: np.ndarray
    sample_step: int


def reading_from_pose(observation, sample_step):
    pose = observation["achieved_goal"]
    return AxisReading(pose[:3], pen_axis(pose[3:]), sample_step)


def fresh_pose_reading(observation, metadata, step):
    if metadata.get("pen_telemetry_outage", False):
        return None
    return reading_from_pose(observation, step - metadata.get("pen_telemetry_age_steps", 0))


class AxisFeatures:
    """Encode measurements causally, with explicit stale/missing input features."""

    def __init__(self, timestep: float):
        if not np.isfinite(timestep) or timestep <= 0:
            raise ValueError("The control timestep must be finite and positive.")
        self.timestep = timestep
        self.last_reading = None
        self.last_velocity = np.zeros(6)

    def _accept(self, reading, step):
        if reading.sample_step > step:
            raise ValueError("A pen measurement cannot be dated in the future.")
        if self.last_reading is not None and reading.sample_step <= self.last_reading.sample_step:
            return
        center, axis = np.asarray(reading.center_m), np.asarray(reading.axis)
        if center.shape != (3,) or axis.shape != (3,) or not np.isfinite(np.r_[center, axis]).all():
            raise ValueError("The camera reading must contain a finite 3D pen center and axis.")
        magnitude = np.linalg.norm(axis)
        if magnitude < 1e-9:
            raise ValueError("The pen axis must have a nonzero direction.")
        reading = AxisReading(center.copy(), axis / magnitude, reading.sample_step)
        if self.last_reading is not None:
            elapsed = (reading.sample_step - self.last_reading.sample_step) * self.timestep
            center_rate = (reading.center_m - self.last_reading.center_m) / elapsed
            axis_rate = (reading.axis - self.last_reading.axis) / elapsed
            self.last_velocity = np.r_[np.clip(center_rate, -0.4, 0.4), np.clip(axis_rate, -12.0, 12.0)]
        self.last_reading = reading

    def encode(self, observation, reading: AxisReading | None, step: int):
        goal = observation["desired_goal"]
        goal_axis = pen_axis(goal[3:])
        if reading is not None:
            self._accept(reading, step)

        if self.last_reading is None:
            center, axis, age = goal[:3], goal_axis, MAX_AGE
        else:
            center, axis = self.last_reading.center_m, self.last_reading.axis
            age = min(MAX_AGE, step - self.last_reading.sample_step)
        velocity = self.last_velocity if age <= 3 else np.zeros(6)
        features = np.r_[
            10 * (center - goal[:3]),
            axis,
            10 * (goal_axis - axis),
            2 * velocity[:3],
            0.25 * velocity[3:],
            age / MAX_AGE,
            float(reading is not None),
        ]
        return {
            "hand": np.asarray(observation["observation"][:HAND_FEATURES], dtype=np.float32),
            "pen": features.astype(np.float32),
        }


def axis_controller(model, timestep, actuator_commands, measure: Callable | None = None):
    def choose(observation, step):
        nonlocal features
        if step == 0:
            features = AxisFeatures(timestep)
        reading = fresh_pose_reading(observation, observation, step) if measure is None else measure(step)
        action, _ = model.predict(features.encode(observation, reading, step), deterministic=True)
        return actuator_commands(action)

    features = AxisFeatures(timestep)
    return choose


class AxisObservation(gym.Wrapper):
    """Use the same feature encoder in PPO training and camera-driven evaluation."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict({
            "hand": gym.spaces.Box(-np.inf, np.inf, shape=(HAND_FEATURES,), dtype=np.float32),
            "pen": gym.spaces.Box(-np.inf, np.inf, shape=(PEN_FEATURES,), dtype=np.float32),
        })
        self.features = AxisFeatures(self.unwrapped.dt)
        self.step_index = 0

    def _encode(self, observation, info):
        reading = fresh_pose_reading(observation, info, self.step_index)
        return self.features.encode(observation, reading, self.step_index)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        self.features = AxisFeatures(self.unwrapped.dt)
        self.step_index = 0
        return self._encode(observation, info), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.step_index += 1
        return self._encode(observation, info), reward, terminated, truncated, info
