"""Render calibrated views of a marked MuJoCo pen without changing its physics."""

from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType

import mujoco
import numpy as np

from pen_camera import CameraCalibration, CameraView, MARKER_SPAN_METERS


FRAME_SIZE = 256
DEFAULT_VIEWS = ((23.0, -45.0), (138.0, -55.0), (257.0, -55.0))
MARKER_RADIUS_METERS = 0.009
_IDENTITY = np.eye(3).reshape(9)
_CAP_RGBA = (
    np.array([0.98, 0.025, 0.98, 1.0], dtype=np.float32),
    np.array([0.98, 0.98, 0.025, 1.0], dtype=np.float32),
)


@dataclass(frozen=True)
class TaskLamp:
    position_m: tuple[float, float, float] = (1.16, 0.73, 0.53)
    aim_m: tuple[float, float, float] = (1.0, 0.90, 0.15)
    diffuse: float = 0.72
    cutoff_deg: float = 44.0

    def add_to(self, scene: mujoco.MjvScene) -> None:
        light = scene.lights[scene.nlight]
        scene.nlight += 1
        light.id = -1
        light.type = mujoco.mjtLightType.mjLIGHT_SPOT
        light.headlight = 0
        light.castshadow = 1
        light.pos[:] = self.position_m
        direction = np.subtract(self.aim_m, self.position_m)
        light.dir[:] = direction / np.linalg.norm(direction)
        light.attenuation[:] = 1.0, 1.0, 0.2
        light.range = 0.9
        light.cutoff = self.cutoff_deg
        light.exponent = 6.0
        light.ambient[:] = 0.03
        light.diffuse[:] = self.diffuse
        light.specular[:] = 0.10


class PenCameraRig:
    def __init__(
        self, model: mujoco.MjModel, view_angles: Sequence[tuple[float, float]] = DEFAULT_VIEWS,
        frame_size: int = FRAME_SIZE,
    ):
        self.pen_id = model.geom("object").id
        self.target_id = model.geom("target").id
        if not np.isclose(model.geom_size[self.pen_id, 1], 0.10):
            raise ValueError("The camera markers are calibrated for the stock Shadow Hand pen.")
        self.renderer = mujoco.Renderer(model, height=frame_size, width=frame_size, max_geom=1000)
        self.cameras = [self._camera(azimuth, elevation) for azimuth, elevation in view_angles]
        self.frame_size = frame_size

    def __enter__(self) -> "PenCameraRig":
        return self

    def __exit__(
        self, _kind: type[BaseException] | None, _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.renderer.close()

    @staticmethod
    def _camera(azimuth: float, elevation: float) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = 1.0, 0.90, 0.15
        camera.distance = 0.43
        camera.azimuth = azimuth
        camera.elevation = elevation
        return camera

    def _decorate(self, data: mujoco.MjData) -> None:
        scene = self.renderer.scene
        for geom in scene.geoms[:scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == self.target_id:
                geom.rgba[3] = 0.0
        center = data.geom_xpos[self.pen_id]
        axis = data.geom_xmat[self.pen_id].reshape(3, 3)[:, 2]
        offset = 0.5 * MARKER_SPAN_METERS * axis
        size = np.array([MARKER_RADIUS_METERS, 0.0, 0.0])
        for position, rgba in zip((center - offset, center + offset), _CAP_RGBA, strict=True):
            marker = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_SPHERE, size, position, _IDENTITY, rgba)
            marker.category = mujoco.mjtCatBit.mjCAT_DECOR

    def _calibration(self) -> CameraCalibration:
        scene = self.renderer.scene
        camera = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
        if camera.orthographic or camera.frustum_center != 0:
            raise RuntimeError("PenCameraRig needs centered perspective cameras.")
        focal = self.frame_size * camera.frustum_near / (camera.frustum_top - camera.frustum_bottom)
        forward, up = camera.forward.astype(float), camera.up.astype(float)
        forward /= np.linalg.norm(forward)
        up -= (up @ forward) * forward
        up /= np.linalg.norm(up)
        center = np.full(2, (self.frame_size - 1) / 2)
        return CameraCalibration(camera.pos.astype(float), forward, up, focal, center)

    def capture(
        self, data: mujoco.MjData, illumination: float = 1.0, *, task_lamp: TaskLamp | None = None,
    ) -> tuple[CameraView, ...]:
        """Render the current state with a fixed camera exposure and scaled scene lights."""
        if not np.isfinite(illumination) or not 0 <= illumination <= 1:
            raise ValueError("Illumination must be finite and between zero and one.")
        views = []
        for camera in self.cameras:
            self.renderer.update_scene(data, camera=camera)
            self._decorate(data)
            scene = self.renderer.scene
            for light in scene.lights[:scene.nlight]:
                light.ambient[:] *= illumination
                light.diffuse[:] *= illumination
                light.specular[:] *= illumination
            if task_lamp is not None:
                task_lamp.add_to(scene)
            views.append(CameraView(self.renderer.render(), self._calibration()))
        return tuple(views)
