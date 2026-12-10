"""Adaptive PID lane-following controller with anti-windup and derivative filtering."""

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


def _validate_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ConfigurationError(f"{name} must be finite and >= 0, got {numeric}.")
    return numeric


class PIDLaneController(DrivingController):
    """PID steering controller with anti-windup, derivative LPF, and adaptive speed.

    Combines normalized ``lateral_offset`` and ``heading_error_rad`` into a
    signed tracking error where positive error steers right (``wheel > 50``)
    and negative error steers left (``wheel < 50``). Forward speed adapts
    smoothly to sharp curves, large tracking errors, and low lane confidence,
    and never commands reverse.
    """

    def __init__(
        self,
        *,
        kp: float = 28.0,
        ki: float = 1.5,
        kd: float = 4.5,
        lateral_weight: float = 1.0,
        heading_weight: float = 1.0,
        integral_limit: float = 15.0,
        derivative_alpha: float = 0.35,
        min_speed: float = 20.0,
        max_speed: float = 85.0,
        error_speed_gain: float = 0.5,
        curvature_speed_gain: float = 25.0,
        min_confidence: float = 0.2,
        low_confidence_speed: float = 15.0,
        default_dt_sec: float = 1.0 / 30.0,
        min_dt_sec: float = 1e-4,
    ) -> None:
        """Initialize PID gains, anti-windup limits, and adaptive speed parameters."""
        self._kp: float = _validate_non_negative(kp, "kp")
        self._ki: float = _validate_non_negative(ki, "ki")
        self._kd: float = _validate_non_negative(kd, "kd")
        self._lateral_weight: float = _validate_non_negative(
            lateral_weight, "lateral_weight"
        )
        self._heading_weight: float = _validate_non_negative(
            heading_weight, "heading_weight"
        )
        self._integral_limit: float = _validate_non_negative(
            integral_limit, "integral_limit"
        )

        alpha = _validate_non_negative(derivative_alpha, "derivative_alpha")
        if alpha == 0.0 or alpha > 1.0:
            raise ConfigurationError(
                f"derivative_alpha must be in (0.0, 1.0], got {derivative_alpha}."
            )
        self._derivative_alpha: float = alpha

        self._min_speed: float = _validate_non_negative(min_speed, "min_speed")
        self._max_speed: float = _validate_non_negative(max_speed, "max_speed")
        if self._max_speed > 100.0 or self._min_speed > self._max_speed:
            raise ConfigurationError(
                f"Speed bounds must satisfy 0 <= min_speed ({self._min_speed}) <= "
                f"max_speed ({self._max_speed}) <= 100."
            )

        self._error_speed_gain: float = _validate_non_negative(
            error_speed_gain, "error_speed_gain"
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

        def_dt = _validate_non_negative(default_dt_sec, "default_dt_sec")
        min_dt = _validate_non_negative(min_dt_sec, "min_dt_sec")
        if def_dt <= 0.0 or min_dt <= 0.0:
            raise ConfigurationError("default_dt_sec and min_dt_sec must be > 0.")
        self._default_dt_sec: float = def_dt
        self._min_dt_sec: float = min_dt

        self._integral: float = 0.0
        self._prev_error: float | None = None
        self._filtered_derivative: float = 0.0
        self._prev_timestamp_sec: float | None = None

    def reset(self) -> None:
        """Reset PID integral, derivative filter, and timestamp memory."""
        self._integral = 0.0
        self._prev_error = None
        self._filtered_derivative = 0.0
        self._prev_timestamp_sec = None

    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        """Compute bounded ``ControlCommand`` from ``lane`` using PID + adaptive speed."""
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
        if self._prev_timestamp_sec is None:
            dt_sec = self._default_dt_sec
        else:
            dt_sec = max(self._min_dt_sec, ts - self._prev_timestamp_sec)
        if self._prev_timestamp_sec is None or ts > self._prev_timestamp_sec:
            self._prev_timestamp_sec = ts

        if lane.confidence < self._min_confidence:
            # Freeze the integral and reset derivative on an unreliable lane.
            self._prev_error = None
            self._filtered_derivative = 0.0
            if lane.confidence <= 0.0:
                return ControlCommand.stop(frame_index=frame_index, timestamp_sec=ts)
            safety_speed = min(self._low_confidence_speed, self._min_speed)
            return ControlCommand.clamped(
                wheel=50.0,
                speed=safety_speed,
                frame_index=frame_index,
                timestamp_sec=ts,
            )

        error = (
            self._lateral_weight * lane.lateral_offset
            + self._heading_weight * lane.heading_error_rad
        )

        # Anti-windup: clamp integral state to [-integral_limit, integral_limit].
        self._integral = float(
            np.clip(
                self._integral + error * dt_sec,
                -self._integral_limit,
                self._integral_limit,
            )
        )

        if self._prev_error is None:
            raw_derivative = 0.0
        else:
            raw_derivative = (error - self._prev_error) / dt_sec
        self._prev_error = error

        self._filtered_derivative = (
            self._derivative_alpha * raw_derivative
            + (1.0 - self._derivative_alpha) * self._filtered_derivative
        )

        steering_delta = (
            self._kp * error
            + self._ki * self._integral
            + self._kd * self._filtered_derivative
        )
        wheel = 50.0 + steering_delta

        # Adaptive forward speed: full max_speed on straightaway, smooth slowdown on curves.
        penalty = (
            self._error_speed_gain * abs(error)
            + self._curvature_speed_gain * abs(lane.curvature_rad_inv)
        )
        speed_span = self._max_speed - self._min_speed
        adaptive_speed = self._max_speed - min(1.0, penalty) * speed_span

        return ControlCommand.clamped(
            wheel=wheel,
            speed=adaptive_speed,
            frame_index=frame_index,
            timestamp_sec=ts,
        )
