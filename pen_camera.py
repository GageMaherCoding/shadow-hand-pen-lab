"""Estimate a marked pen's center and directed axis from calibrated RGB views."""

from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Sequence

import numpy as np


MARKER_SPAN_METERS = 0.214
MIN_MARKER_PIXELS = 9
MIN_RAY_SINE = 0.2
MAX_REPROJECTION_PX = 3.0
MAX_SPAN_ERROR_METERS = 0.015


@dataclass(frozen=True)
class CameraCalibration:
    origin_m: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    focal_px: float
    principal_px: np.ndarray

    @property
    def right(self) -> np.ndarray:
        return np.cross(self.forward, self.up)

    def project(self, point_m: np.ndarray) -> np.ndarray | None:
        delta = point_m - self.origin_m
        depth = delta @ self.forward
        if depth <= 0:
            return None
        screen = np.array([delta @ self.right, -delta @ self.up])
        return self.principal_px + screen * (self.focal_px / depth)

    def ray(self, pixel: np.ndarray) -> np.ndarray:
        x, y = (pixel - self.principal_px) / self.focal_px
        direction = self.forward + x * self.right - y * self.up
        return direction / np.linalg.norm(direction)


@dataclass(frozen=True)
class CameraView:
    rgb: np.ndarray
    calibration: CameraCalibration


@dataclass(frozen=True)
class PenEstimate:
    center_m: np.ndarray
    axis: np.ndarray
    confidence: float
    reprojection_rms_px: float


@dataclass(frozen=True)
class PenObservation:
    estimate: PenEstimate | None
    status: Literal["ok", "insufficient_marker_views", "inconsistent_geometry", "unexpected_marker_spacing"]


@dataclass(frozen=True)
class _PointEstimate:
    point_m: np.ndarray
    pixel_errors: np.ndarray


def _marker_centers(rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    channels = rgb.astype(np.int16, copy=False)
    centers = []
    red = channels[:, :, 0]
    for dim_channel in (1, 2):
        # Magenta and yellow each combine red with one other bright channel.
        color = channels[:, :, 3 - dim_channel]
        bright = np.minimum(red, color)
        dark = channels[:, :, dim_channel]
        difference = bright - dark
        match = (
            (bright >= 24) & (difference >= 18) & (3 * difference >= bright)
            & (2 * bright >= np.maximum(red, color))
        )
        y, x = np.where(match)
        centers.append(np.array([x.mean(), y.mean()]) if len(x) >= MIN_MARKER_PIXELS else None)
    return centers[0], centers[1]


def _ray_intersection(
    origins: np.ndarray, rays: np.ndarray, indices: np.ndarray,
) -> np.ndarray:
    directions = rays[indices]
    projection = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    system = projection.sum(axis=0)
    targets = (projection @ origins[indices, :, None]).sum(axis=0).reshape(3)
    return np.linalg.solve(system, targets)


def _reprojection_errors(point, cameras, pixels) -> np.ndarray:
    errors = []
    for camera, pixel in zip(cameras, pixels, strict=True):
        projected = camera.project(point)
        errors.append(np.inf if projected is None else np.linalg.norm(projected - pixel))
    return np.asarray(errors)


def _triangulate(cameras: Sequence[CameraCalibration], pixels: Sequence[np.ndarray]) -> _PointEstimate | None:
    origins = np.array([camera.origin_m for camera in cameras])
    rays = np.array([camera.ray(pixel) for camera, pixel in zip(cameras, pixels, strict=True)])
    best = None
    best_score = None
    for first, second in combinations(range(len(cameras)), 2):
        sine = np.linalg.norm(np.cross(rays[first], rays[second]))
        if sine < MIN_RAY_SINE:
            continue
        point = _ray_intersection(origins, rays, np.array([first, second]))
        errors = _reprojection_errors(point, cameras, pixels)
        support = np.flatnonzero(errors <= MAX_REPROJECTION_PX)
        if first not in support or second not in support:
            continue
        point = _ray_intersection(origins, rays, support)
        errors = _reprojection_errors(point, cameras, pixels)[support]
        if errors.max() > MAX_REPROJECTION_PX:
            continue
        score = (len(support), -float(np.mean(errors**2)), sine)
        if best_score is None or score > best_score:
            best = _PointEstimate(point, errors)
            best_score = score
    return best


def estimate_pen(views: Sequence[CameraView], marker_span_m: float = MARKER_SPAN_METERS) -> PenObservation:
    """Triangulate each cap from RGB and calibrations, reporting missing measurements explicitly."""
    detections = [_marker_centers(view.rgb) for view in views]
    endpoints = []
    for marker in range(2):
        pixels = [centers[marker] for centers in detections]
        visible = [(view.calibration, pixel) for view, pixel in zip(views, pixels, strict=True)
                   if pixel is not None]
        if len(visible) < 2:
            return PenObservation(None, "insufficient_marker_views")
        cameras, seen_pixels = zip(*visible, strict=True)
        endpoint = _triangulate(cameras, seen_pixels)
        if endpoint is None:
            return PenObservation(None, "inconsistent_geometry")
        endpoints.append(endpoint)

    magenta, yellow = endpoints
    difference = yellow.point_m - magenta.point_m
    span = np.linalg.norm(difference)
    if abs(span - marker_span_m) > MAX_SPAN_ERROR_METERS:
        return PenObservation(None, "unexpected_marker_spacing")
    errors = np.concatenate([magenta.pixel_errors, yellow.pixel_errors])
    rms = float(np.sqrt(np.mean(errors**2)))
    agreement = min(len(magenta.pixel_errors), len(yellow.pixel_errors)) / len(views)
    confidence = float(agreement * (1 - rms / MAX_REPROJECTION_PX))
    estimate = PenEstimate((magenta.point_m + yellow.point_m) / 2, difference / span, confidence, rms)
    return PenObservation(estimate, "ok")
