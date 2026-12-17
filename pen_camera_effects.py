"""Repeatable image-plane proxies for lens dust, droplets, and glare."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from pen_camera import CameraView


LensArtifact = Literal["dust", "droplets", "glare"]


def _resample(rgb: np.ndarray, source_x: np.ndarray, source_y: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    x = np.clip(source_x, 0, width - 1)
    y = np.clip(source_y, 0, height - 1)
    left = x.astype(np.int32)
    top = y.astype(np.int32)
    horizontal = (x - left).astype(np.float32)[:, :, None]
    vertical = (y - top).astype(np.float32)[:, :, None]
    right = np.minimum(left + 1, width - 1)
    bottom = np.minimum(top + 1, height - 1)
    above = rgb[top, left] * (1 - horizontal) + rgb[top, right] * horizontal
    below = rgb[bottom, left] * (1 - horizontal) + rgb[bottom, right] * horizontal
    return above * (1 - vertical) + below * vertical


@dataclass(frozen=True)
class LensEffect:
    opacity: np.ndarray
    tint_rgb: np.ndarray
    source_pixels: tuple[np.ndarray, np.ndarray] | None = None

    def apply(self, view: CameraView) -> CameraView:
        """Keep the same rig calibration while disturbing the observed pixels."""
        if view.rgb.shape[:2] != self.opacity.shape:
            raise ValueError("Lens effect resolution must match the camera image.")
        rgb = view.rgb if self.source_pixels is None else _resample(view.rgb, *self.source_pixels)
        opacity = self.opacity[:, :, None]
        disturbed = rgb * (1 - opacity) + self.tint_rgb * opacity
        return CameraView(np.rint(disturbed).astype(np.uint8), view.calibration)


def _dust(x, y, width, height, rng) -> LensEffect:
    opacity = np.full(x.shape, 0.14, dtype=np.float32)
    for _ in range(100):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        heading = rng.uniform(0, 2 * np.pi)
        radius = rng.uniform(1.0, 4.8) * min(height, width) / 256
        cross = np.cos(heading) * (x - cx) + np.sin(heading) * (y - cy)
        along = np.sin(heading) * (x - cx) - np.cos(heading) * (y - cy)
        radius_squared = (cross / radius) ** 2 + (along / (0.7 * radius)) ** 2
        opacity = np.maximum(opacity, 0.9 * np.exp(-0.5 * radius_squared))
    return LensEffect(opacity, np.array([180, 164, 143], dtype=np.float32))


def _droplets(x, y, width, height, rng) -> LensEffect:
    source_x, source_y = x.copy(), y.copy()
    opacity = np.zeros(x.shape, dtype=np.float32)
    for _ in range(7):
        cx, cy = rng.uniform(0.14, 0.86) * width, rng.uniform(0.12, 0.88) * height
        radius = rng.uniform(0.055, 0.16) * min(height, width)
        radius_squared = ((x - cx) ** 2 + (y - cy) ** 2) / radius**2
        bowl = np.maximum(0.0, 1.0 - radius_squared)
        source_x += 0.48 * (x - cx) * bowl**2
        source_y += 0.48 * (y - cy) * bowl**2
        bright_edge = 0.5 * np.exp(-0.5 * ((radius_squared - 0.90) / 0.13) ** 2)
        opacity = np.maximum(opacity, np.maximum(bright_edge, 0.15 * bowl))
    return LensEffect(opacity, np.full(3, 243, dtype=np.float32), (source_x, source_y))


def _glare(x, y, width, height, rng) -> LensEffect:
    center_x = width * rng.uniform(0.33, 0.67)
    center_y = height * rng.uniform(0.37, 0.63)
    x_distance = (x - center_x) / (0.24 * width)
    y_distance = (y - center_y) / (0.18 * height)
    veil = 0.98 * np.exp(-0.5 * (x_distance**2 + y_distance**2))
    return LensEffect(veil, np.array([255, 252, 246], dtype=np.float32))


def lens_effect(kind: LensArtifact, image_shape: tuple[int, int], seed: int) -> LensEffect:
    """Create fixed sensor-plane contamination, independent of the scene and target."""
    height, width = image_shape
    y, x = np.indices((height, width), dtype=np.float32)
    rng = np.random.default_rng(seed)
    builder = {"dust": _dust, "droplets": _droplets, "glare": _glare}[kind]
    return builder(x, y, width, height, rng)
