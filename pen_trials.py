"""Canonical trial layouts shared by evaluation and reward selection."""

from collections.abc import Iterator
from dataclasses import dataclass


SPLITS = {
    "development": (2000, 8),
    "selection": (3000, 16),
    "test": (4000, 24),
    "replication": (6000, 48),
    "pose_development": (7000, 24),
    "pose_test": (7100, 48),
    "contact_test": (8000, 32),
    "contact_combined": (8032, 16),
    "contact_generalization": (8048, 48),
    "camera_control_pilot": (9080, 8),
    "camera_control_test": (9100, 16),
}
ANGLES = (8.0, 12.0)
TURN_AXES = {
    "local+x": (1.0, 0.0, 0.0),
    "local-x": (-1.0, 0.0, 0.0),
    "local+y": (0.0, 1.0, 0.0),
    "local-y": (0.0, -1.0, 0.0),
}


@dataclass(frozen=True)
class Trial:
    seed: int
    angle_deg: float
    direction: str


def trials(split: str) -> Iterator[Trial]:
    start, count = SPLITS[split]
    directions = tuple(TURN_AXES)
    for index in range(count):
        yield Trial(
            seed=start + index,
            angle_deg=ANGLES[index // len(directions) % len(ANGLES)],
            direction=directions[index % len(directions)],
        )
