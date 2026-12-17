"""Shared optical disturbance profiles for measuring or controlling the pen."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco

from pen_camera import CameraView
from pen_camera_effects import LensArtifact, LensEffect, lens_effect
from pen_camera_sim import DEFAULT_VIEWS, FRAME_SIZE, PenCameraRig, TaskLamp


LENS_SEED = 1986
TASK_LAMP = TaskLamp()


@dataclass(frozen=True)
class Scenario:
    name: str
    illumination: float = 1.0
    artifact: LensArtifact | None = None
    views: int = len(DEFAULT_VIEWS)
    task_lamp: bool = False

    def capture(self, rig: PenCameraRig, data: mujoco.MjData) -> tuple[CameraView, ...]:
        lamp = TASK_LAMP if self.task_lamp else None
        return rig.capture(data, self.illumination, task_lamp=lamp)


SCENARIOS = (
    Scenario("day"),
    Scenario("day_two_views", views=2),
    Scenario("dim", illumination=0.12),
    Scenario("night", illumination=0.04),
    Scenario("night_task_lamp", illumination=0.04, task_lamp=True),
    Scenario("dust", artifact="dust"),
    Scenario("droplets", artifact="droplets"),
    Scenario("droplets_two_views", artifact="droplets", views=2),
    Scenario("glare", artifact="glare"),
    Scenario("glare_two_views", artifact="glare", views=2),
)
SCENARIOS_BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}


def build_lens_effects(
    scenarios: Sequence[Scenario] = SCENARIOS, *, frame_size: int = FRAME_SIZE,
    view_count: int = len(DEFAULT_VIEWS), seed: int = LENS_SEED,
) -> dict[LensArtifact, tuple[LensEffect, ...]]:
    kinds = sorted({scenario.artifact for scenario in scenarios if scenario.artifact is not None})
    return {
        kind: tuple(lens_effect(kind, (frame_size, frame_size), seed + index)
                    for index in range(view_count))
        for kind in kinds
    }


def scenario_views(
    views: Sequence[CameraView], scenario: Scenario,
    effects: Mapping[LensArtifact, tuple[LensEffect, ...]],
) -> tuple[CameraView, ...]:
    if len(views) < scenario.views:
        raise ValueError(f"{scenario.name} requires at least {scenario.views} camera views.")
    selected = tuple(views[:scenario.views])
    if scenario.artifact is None:
        return selected
    lens_maps = effects[scenario.artifact][:scenario.views]
    return tuple(effect.apply(view) for effect, view in zip(lens_maps, selected, strict=True))
