"""Geometric Pure Pursuit lane-following controller."""

from __future__ import annotations

import math

import numpy as np

from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
    LaneDetectionError,
)
from src.core.interfaces import DrivingController
from src.core.models import ControlCommand, LaneGeometry


def _validate_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ConfigurationError(f"{name} must be finite and > 0, got {numeric}.")
    return numeric


def _validate_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ConfigurationError(f"{name} must be finite and >= 0, got {numeric}.")
    return numeric


class PurePursuitController(DrivingController):
    """Pure Pursuit controller using calibrated BEV scale and Ackermann steering.

    Centerline coordinates are interpreted as BEV pixels, with the ego at the
    bottom-center. The lane is converted to meters before computing
    ``kappa = 2 * x_target / L_d**2`` and ``delta = atan(wheelbase * kappa)``.
    """

    def __init__(
        self,
        *,
        image_width: float = 240.0,
        image_height: float = 240.0,
        meters_per_pixel: float = 0.13 / 58.5,
        wheelbase_m: float = 0.044,
        max_steering_rad: float = math.radians(19.0),
        lookahead_ratio: float = 0.50,
        min_speed: float = 20.0,
        max_speed: float = 85.0,
        curvature_speed_gain: float = 0.35,
        min_confidence: float = 0.2,
        low_confidence_speed: float = 15.0,
    ) -> None:
        """Initialize the calibrated geometry, steering limit, and speed limits.

        Args:
            image_width: Width of the BEV image in pixels.
            image_height: Height of the BEV image in pixels.
            meters_per_pixel: Physical scale of the BEV image in meters per pixel.
            wheelbase_m: Calibrated front-to-rear axle distance in meters.
            max_steering_rad: Maximum absolute front-wheel angle in radians.
            lookahead_ratio: Lookahead distance as a fraction of BEV image height.
            min_speed: Minimum forward throttle when lane confidence is adequate.
            max_speed: Maximum forward throttle.
            curvature_speed_gain: Speed penalty multiplier per inverse meter of curvature.
            min_confidence: Confidence below which steering is centered for safety.
            low_confidence_speed: Maximum throttle used below ``min_confidence``.

        Raises:
            ConfigurationError: If a dimension, scale, angle, or speed is invalid.
        """
        self._image_width: float = _validate_positive(image_width, "image_width")
        self._image_height: float = _validate_positive(image_height, "image_height")
        self._meters_per_pixel: float = _validate_positive(
            meters_per_pixel, "meters_per_pixel"
        )
        self._wheelbase_m: float = _validate_positive(wheelbase_m, "wheelbase_m")
        self._max_steering_rad: float = _validate_positive(
            max_steering_rad, "max_steering_rad"
        )
        if self._max_steering_rad >= math.pi / 2.0:
            raise ConfigurationError(
                f"max_steering_rad must be < pi/2, got {self._max_steering_rad}."
            )

        ratio = _validate_positive(lookahead_ratio, "lookahead_ratio")
        if ratio > 1.0:
            raise ConfigurationError(
                f"lookahead_ratio must be in (0.0, 1.0], got {lookahead_ratio}."
            )
        self._lookahead_ratio: float = ratio

        self._min_speed: float = _validate_non_negative(min_speed, "min_speed")
        self._max_speed: float = _validate_non_negative(max_speed, "max_speed")
        if self._max_speed > 100.0 or self._min_speed > self._max_speed:
            raise ConfigurationError(
                f"Speed bounds must satisfy 0 <= min_speed ({self._min_speed}) <= "
                f"max_speed ({self._max_speed}) <= 100."
            )

        self._curvature_speed_gain: float = _validate_non_negative(
            curvature_speed_gain, "curvature_speed_gain"
        )

        conf = _validate_non_negative(min_confidence, "min_confidence")
        if conf > 1.0:
            raise ConfigurationError(
                f"min_confidence must be in [0.0, 1.0], got {min_confidence}."
            )
        self._min_confidence: float = conf

        low_spd = _validate_non_negative(low_confidence_speed, "low_confidence_speed")
        if low_spd > 100.0:
            raise ConfigurationError(
                f"low_confidence_speed must be <= 100.0, got {low_confidence_speed}."
            )
        self._low_confidence_speed: float = low_spd

    def reset(self) -> None:
        """Reset controller state; this controller does not retain state."""

    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        """Compute bounded ``ControlCommand`` from ``lane`` using Pure Pursuit geometry."""
        if not isinstance(lane, LaneGeometry):
            raise LaneDetectionError(
                f"lane must be a LaneGeometry, got {type(lane).__name__}."
            )
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise InvalidControlCommandError(
                f"frame_index must be a non-negative integer, got {frame_index}."
            )
        if (
            isinstance(timestamp_sec, bool)
            or not isinstance(timestamp_sec, (int, float))
            or not math.isfinite(float(timestamp_sec))
            or float(timestamp_sec) < 0.0
        ):
            raise InvalidControlCommandError(
                f"timestamp_sec must be finite and >= 0.0, got {timestamp_sec}."
            )

        ts = float(timestamp_sec)
        if lane.centerline_points.shape[0] == 0 or lane.confidence <= 0.0:
            return ControlCommand.stop(frame_index=frame_index, timestamp_sec=ts)

        if lane.confidence < self._min_confidence:
            safety_speed = min(self._low_confidence_speed, self._min_speed)
            return ControlCommand.clamped(
                wheel=50.0,
                speed=safety_speed,
                frame_index=frame_index,
                timestamp_sec=ts,
            )

        target_x_m, target_y_m = self._select_lookahead_point(
            lane.centerline_points
        )

        lookahead_dist_m = max(
            self._meters_per_pixel, math.hypot(target_x_m, target_y_m)
        )
        curvature_m_inv = 2.0 * target_x_m / (lookahead_dist_m * lookahead_dist_m)
        steering_rad = math.atan(self._wheelbase_m * curvature_m_inv)
        steering_rad = min(
            self._max_steering_rad,
            max(-self._max_steering_rad, steering_rad),
        )
        wheel = 50.0 + 50.0 * steering_rad / self._max_steering_rad

        speed_span = self._max_speed - self._min_speed
        penalty = min(
            1.0,
            self._curvature_speed_gain * abs(curvature_m_inv)
            + (1.0 - lane.confidence),
        )
        adaptive_speed = self._max_speed - penalty * speed_span

        return ControlCommand.clamped(
            wheel=wheel,
            speed=adaptive_speed,
            frame_index=frame_index,
            timestamp_sec=ts,
        )

    def _select_lookahead_point(
        self, centerline_points: np.ndarray
    ) -> tuple[float, float]:
        """Select the centerline point nearest the configured lookahead in meters."""
        x_ego = self._image_width / 2.0
        y_ego = max(1.0, self._image_height - 1.0)
        desired_dist_m = (
            self._lookahead_ratio * self._image_height * self._meters_per_pixel
        )

        dx_m = (centerline_points[:, 0] - x_ego) * self._meters_per_pixel
        dy_m = (y_ego - centerline_points[:, 1]) * self._meters_per_pixel
        distances_m = np.hypot(dx_m, dy_m)

        best_idx = int(np.argmin(np.abs(distances_m - desired_dist_m)))
        return (
            float(dx_m[best_idx]),
            float(dy_m[best_idx]),
        )
