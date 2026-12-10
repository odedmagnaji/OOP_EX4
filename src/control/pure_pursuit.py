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
    """Geometric Pure Pursuit controller operating on BEV centerline points.

    Selects a target lookahead point along ``lane.centerline_points`` relative
    to the ego reference at bottom-center ``(image_width / 2, image_height - 1)``,
    computes the circular arc curvature ``kappa = 2 * dx / L_d^2``, and maps
    it to bounded steering ``wheel`` and adaptive forward ``speed`` (no reverse).
    """

    def __init__(
        self,
        *,
        image_width: float = 240.0,
        image_height: float = 240.0,
        lookahead_ratio: float = 0.50,
        steering_gain: float = 35.0,
        min_speed: float = 20.0,
        max_speed: float = 85.0,
        curvature_speed_gain: float = 1.2,
        min_confidence: float = 0.2,
        low_confidence_speed: float = 15.0,
    ) -> None:
        """Initialize geometric lookahead and adaptive speed parameters."""
        self._image_width = _validate_positive(image_width, "image_width")
        self._image_height = _validate_positive(image_height, "image_height")

        ratio = _validate_positive(lookahead_ratio, "lookahead_ratio")
        if ratio > 1.0:
            raise ConfigurationError(
                f"lookahead_ratio must be in (0.0, 1.0], got {lookahead_ratio}."
            )
        self._lookahead_ratio = ratio
        self._steering_gain = _validate_positive(steering_gain, "steering_gain")

        self._min_speed = _validate_non_negative(min_speed, "min_speed")
        self._max_speed = _validate_non_negative(max_speed, "max_speed")
        if self._max_speed > 100.0 or self._min_speed > self._max_speed:
            raise ConfigurationError(
                f"Speed bounds must satisfy 0 <= min_speed ({self._min_speed}) <= "
                f"max_speed ({self._max_speed}) <= 100."
            )

        self._curvature_speed_gain = _validate_non_negative(
            curvature_speed_gain, "curvature_speed_gain"
        )

        conf = _validate_non_negative(min_confidence, "min_confidence")
        if conf > 1.0:
            raise ConfigurationError(
                f"min_confidence must be in [0.0, 1.0], got {min_confidence}."
            )
        self._min_confidence = conf

        low_spd = _validate_non_negative(low_confidence_speed, "low_confidence_speed")
        if low_spd > 100.0:
            raise ConfigurationError(
                f"low_confidence_speed must be <= 100.0, got {low_confidence_speed}."
            )
        self._low_confidence_speed = low_spd

        self._last_target: tuple[float, float] | None = None

    def reset(self) -> None:
        """Clear any cached lookahead target state."""
        self._last_target = None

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
        if lane.confidence < self._min_confidence or lane.centerline_points.shape[0] == 0:
            self._last_target = None
            if lane.confidence <= 0.0:
                return ControlCommand.stop(frame_index=frame_index, timestamp_sec=ts)
            safety_speed = min(self._low_confidence_speed, self._min_speed)
            return ControlCommand.clamped(
                wheel=50.0,
                speed=safety_speed,
                frame_index=frame_index,
                timestamp_sec=ts,
            )

        target_x, target_y = self._select_lookahead_point(lane.centerline_points)
        self._last_target = (target_x, target_y)

        x_ego = self._image_width / 2.0
        y_ego = max(1.0, self._image_height - 1.0)

        lateral_dx = target_x - x_ego
        forward_dy = max(1.0, y_ego - target_y)
        lookahead_dist = max(1.0, math.hypot(lateral_dx, forward_dy))

        # Dimensionless Pure Pursuit curvature: kappa_norm = 2 * dx * H / L_d^2
        kappa_norm = (2.0 * lateral_dx * self._image_height) / (
            lookahead_dist * lookahead_dist
        )

        wheel = 50.0 + self._steering_gain * kappa_norm

        speed_span = self._max_speed - self._min_speed
        penalty = min(1.0, self._curvature_speed_gain * abs(kappa_norm))
        adaptive_speed = self._max_speed - penalty * speed_span

        return ControlCommand.clamped(
            wheel=wheel,
            speed=adaptive_speed,
            frame_index=frame_index,
            timestamp_sec=ts,
        )

    def _select_lookahead_point(self, centerline_points: np.ndarray) -> tuple[float, float]:
        """Select the centerline point closest to the configured lookahead distance."""
        x_ego = self._image_width / 2.0
        y_ego = max(1.0, self._image_height - 1.0)
        desired_dist = self._lookahead_ratio * self._image_height

        dx = centerline_points[:, 0] - x_ego
        dy = y_ego - centerline_points[:, 1]
        dists = np.hypot(dx, dy)

        best_idx = int(np.argmin(np.abs(dists - desired_dist)))
        return (
            float(centerline_points[best_idx, 0]),
            float(centerline_points[best_idx, 1]),
        )
