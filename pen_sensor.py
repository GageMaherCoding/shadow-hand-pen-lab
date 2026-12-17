"""Faults in the pen telemetry received by a controller."""

from collections import deque
from dataclasses import dataclass
import math

import gymnasium as gym
import mujoco
import numpy as np


POSE = slice(-7, None)
TWIST = slice(-13, -7)
TELEMETRY_SIZE = 61


@dataclass(frozen=True, slots=True)
class PoseFault:
    attitude_noise_deg: float = 0.0
    position_noise_mm: float = 0.0
    attitude_bias_deg: float = 0.0
    delay_steps: int = 0
    outage_probability: float = 0.0
    outage_steps: int = 0

    def __post_init__(self):
        magnitudes = (self.attitude_noise_deg, self.position_noise_mm, self.attitude_bias_deg)
        if any(not math.isfinite(value) or value < 0 for value in magnitudes):
            raise ValueError("Pose noise and bias magnitudes must be finite and nonnegative.")
        if any(type(value) is not int or value < 0 for value in (self.delay_steps, self.outage_steps)):
            raise ValueError("Delay and outage lengths must be nonnegative integer step counts.")
        if not 0 <= self.outage_probability <= 1 or bool(self.outage_probability) != bool(self.outage_steps):
            raise ValueError("Give outages a probability in (0, 1] and a duration, or zero for both.")


CLEAN = PoseFault()
PROFILES = {
    "clean": CLEAN,
    "jitter": PoseFault(attitude_noise_deg=2.0, position_noise_mm=1.0),
    "calibration": PoseFault(attitude_bias_deg=5.0),
    "delay": PoseFault(delay_steps=2),
    "outages": PoseFault(outage_probability=0.06, outage_steps=5),
    "mixed": PoseFault(attitude_noise_deg=2.0, position_noise_mm=1.0, attitude_bias_deg=3.0,
                       delay_steps=1, outage_probability=0.04, outage_steps=4),
    "stress": PoseFault(attitude_noise_deg=4.0, position_noise_mm=2.0, attitude_bias_deg=6.0,
                        delay_steps=2, outage_probability=0.06, outage_steps=6),
}


@dataclass(frozen=True, slots=True)
class PenSample:
    pose: np.ndarray
    twist: np.ndarray
    step: int


def rotation_quaternion(offset_degrees):
    angle = np.linalg.norm(offset_degrees)
    if angle == 0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    quaternion = np.empty(4)
    mujoco.mju_axisAngle2Quat(quaternion, offset_degrees / angle, np.deg2rad(angle))
    return quaternion


class PenPoseSensor:
    """Generate one coherent pen reading per control step, with episode-local state."""

    def __init__(self, fault: PoseFault, seed: int):
        self.fault = fault
        self.step = -1
        self.age_steps = 0
        self.in_outage = False
        self._remaining = 0
        self._received = None
        self._pipeline = deque(maxlen=fault.delay_steps + 1)
        bias_rng, self._sample_rng, self._outage_rng = (
            np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)
        )
        direction = bias_rng.standard_normal(3)
        offset = direction / np.linalg.norm(direction) * fault.attitude_bias_deg
        self._bias = rotation_quaternion(offset)

    def _sample(self, observation, telemetry):
        pose = observation["achieved_goal"].copy()
        pose[:3] += self._sample_rng.standard_normal(3) * (self.fault.position_noise_mm / 1000.0)
        jitter = rotation_quaternion(self._sample_rng.standard_normal(3) * self.fault.attitude_noise_deg)
        offset = np.empty(4)
        mujoco.mju_mulQuat(offset, jitter, self._bias)
        mujoco.mju_mulQuat(pose[3:], offset, observation["achieved_goal"][3:])
        return PenSample(pose, telemetry[TWIST].copy(), self.step)

    def observe(self, observation):
        self.step += 1
        if self.fault == CLEAN:
            return observation
        telemetry = observation["observation"]
        if telemetry.shape != (TELEMETRY_SIZE,) or observation["achieved_goal"].shape != (7,):
            raise ValueError("Expected Farama's 61-value Shadow Hand Pen observation and 7-value pose.")

        self._pipeline.append(self._sample(observation, telemetry))
        if self._received is not None and not self.in_outage and self.fault.outage_probability:
            if self._outage_rng.random() < self.fault.outage_probability:
                self._remaining = self.fault.outage_steps
        self.in_outage = self._remaining > 0
        if self.in_outage:
            self._remaining -= 1
        else:
            self._received = self._pipeline[0]

        sample = self._received
        self.age_steps = self.step - sample.step
        observed = telemetry.copy()
        observed[TWIST] = sample.twist
        observed[POSE] = sample.pose
        return {**observation, "achieved_goal": sample.pose.copy(), "observation": observed}

    def metadata(self):
        return {
            "pen_telemetry_age_steps": self.age_steps,
            "pen_telemetry_outage": self.in_outage,
        }


class ObservedPen(gym.Wrapper):
    """Disturb observations above dynamics and rewards so training uses their true values."""

    def __init__(self, env, training_profiles, seed: int):
        super().__init__(env)
        self._profiles = tuple(training_profiles)
        if not self._profiles:
            raise ValueError("Provide at least one training sensor profile.")
        self._rng = np.random.default_rng(seed)
        self._sensor = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        observation, info = self.env.reset(seed=seed, options=options)
        index = self._rng.integers(len(self._profiles))
        sensor_seed = self._rng.integers(0, 2**32)
        self._sensor = PenPoseSensor(self._profiles[index], sensor_seed)
        perceived = self._sensor.observe(observation)
        return perceived, {**info, **self._sensor.metadata()}

    def step(self, action):
        if self._sensor is None:
            raise RuntimeError("Reset the observation wrapper before sending actions.")
        observation, reward, terminated, truncated, info = self.env.step(action)
        perceived = self._sensor.observe(observation)
        return perceived, reward, terminated, truncated, {**info, **self._sensor.metadata()}
