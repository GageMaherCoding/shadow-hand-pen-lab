"""Measure control under telemetry faults against the simulator's true pen state."""

from statistics import mean

from pen_benchmark import score_trial
from pen_sensor import PROFILES, PenPoseSensor
from pen_trials import trials


POSE_SPLITS = ("pose_development", "pose_test")


def score_pose_trial(env, controller, trial, split, profile):
    sensor = PenPoseSensor(PROFILES[profile], trial.seed)
    ages = []
    outage_ticks = 0

    def choose(truth, step):
        nonlocal outage_ticks
        perceived = sensor.observe(truth)
        ages.append(sensor.age_steps)
        outage_ticks += sensor.in_outage
        return controller({**perceived, **sensor.metadata()}, step)

    result = score_trial(env, choose, trial, split)
    return {
        "profile": profile,
        **result,
        "control_steps": len(ages),
        "mean_age_steps": round(mean(ages), 6),
        "max_age_steps": max(ages),
        "outage_steps": outage_ticks,
    }


def score_pose_trials(env, controller, split, profiles):
    for profile in profiles:
        for trial in trials(split):
            yield score_pose_trial(env, controller, trial, split, profile)
