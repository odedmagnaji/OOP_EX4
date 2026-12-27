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
        steering_speed_gain: float = 0.0,
        k_curvature: float = 0.0,
        curvature_deadband: float = 0.0,
        min_confidence: float = 0.2,
        low_confidence_speed: float = 15.0,
        heading_full_confidence: float = 0.0,
        conflict_heading_scale: float = 1.0,
        conflict_offset_threshold: float = 0.25,
        steering_smoothing_alpha: float = 1.0,
        max_wheel_delta_per_frame: float | None = None,
        turn_ahead_gain: float = 0.0,
        turn_ahead_speed_gain: float = 0.0,
        fast_attack_turn_threshold: float | None = None,
        corner_heading_boost: float = 1.0,
        turn_coast_max_frames: int = 0,
        turn_coast_speed: float = 15.0,
        speed_profile_enabled: bool = False,
        straight_boost_speed: float = 45.0,
        medium_cruise_speed: float = 26.0,
        straight_boost_confirm_frames: int = 3,
        pre_corner_brake_frames: int = 0,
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
        self._steering_speed_gain: float = _validate_non_negative(
            steering_speed_gain, "steering_speed_gain"
        )
        self._k_curvature: float = _validate_non_negative(k_curvature, "k_curvature")
        self._curvature_deadband: float = _validate_non_negative(
            curvature_deadband, "curvature_deadband"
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

        heading_full_conf = _validate_non_negative(
            heading_full_confidence, "heading_full_confidence"
        )
        if heading_full_conf > 1.0:
            raise ConfigurationError(
                f"heading_full_confidence must be in [0.0, 1.0], got {heading_full_confidence}."
            )
        self._heading_full_confidence: float = heading_full_conf

        conflict_scale = _validate_non_negative(
            conflict_heading_scale, "conflict_heading_scale"
        )
        if conflict_scale > 1.0:
            raise ConfigurationError(
                f"conflict_heading_scale must be in [0.0, 1.0], got {conflict_heading_scale}."
            )
        self._conflict_heading_scale: float = conflict_scale

        conflict_thresh = _validate_non_negative(
            conflict_offset_threshold, "conflict_offset_threshold"
        )
        if conflict_thresh > 1.0:
            raise ConfigurationError(
                "conflict_offset_threshold must be in [0.0, 1.0], "
                f"got {conflict_offset_threshold}."
            )
        self._conflict_offset_threshold: float = conflict_thresh

        steer_alpha = _validate_non_negative(
            steering_smoothing_alpha, "steering_smoothing_alpha"
        )
        if steer_alpha == 0.0 or steer_alpha > 1.0:
            raise ConfigurationError(
                "steering_smoothing_alpha must be in (0.0, 1.0], "
                f"got {steering_smoothing_alpha}."
            )
        self._steering_smoothing_alpha: float = steer_alpha

        if max_wheel_delta_per_frame is not None:
            max_delta = _validate_non_negative(
                max_wheel_delta_per_frame, "max_wheel_delta_per_frame"
            )
            if max_delta <= 0.0:
                raise ConfigurationError(
                    "max_wheel_delta_per_frame must be > 0 when provided, "
                    f"got {max_wheel_delta_per_frame}."
                )
            self._max_wheel_delta_per_frame: float | None = max_delta
        else:
            self._max_wheel_delta_per_frame = None

        self._turn_ahead_gain: float = _validate_non_negative(
            turn_ahead_gain, "turn_ahead_gain"
        )
        self._turn_ahead_speed_gain: float = _validate_non_negative(
            turn_ahead_speed_gain, "turn_ahead_speed_gain"
        )
        if fast_attack_turn_threshold is not None:
            fa_thresh = _validate_non_negative(
                fast_attack_turn_threshold, "fast_attack_turn_threshold"
            )
            if fa_thresh == 0.0 or fa_thresh > 1.0:
                raise ConfigurationError(
                    "fast_attack_turn_threshold must be in (0.0, 1.0] or None, "
                    f"got {fast_attack_turn_threshold}."
                )
            self._fast_attack_turn_threshold: float | None = fa_thresh
        else:
            self._fast_attack_turn_threshold = None

        boost = _validate_non_negative(corner_heading_boost, "corner_heading_boost")
        if boost < 1.0:
            raise ConfigurationError(
                f"corner_heading_boost must be >= 1.0, got {corner_heading_boost}."
            )
        self._corner_heading_boost: float = boost

        if (
            isinstance(turn_coast_max_frames, bool)
            or not isinstance(turn_coast_max_frames, int)
            or turn_coast_max_frames < 0
        ):
            raise ConfigurationError(
                f"turn_coast_max_frames must be an int >= 0, got {turn_coast_max_frames}."
            )
        self._turn_coast_max_frames: int = turn_coast_max_frames
        coast_spd = _validate_non_negative(turn_coast_speed, "turn_coast_speed")
        if coast_spd > 100.0:
            raise ConfigurationError(
                f"turn_coast_speed must be <= 100.0, got {turn_coast_speed}."
            )
        self._turn_coast_speed: float = coast_spd

        if not isinstance(speed_profile_enabled, bool):
            raise ConfigurationError("speed_profile_enabled must be a bool.")
        self._speed_profile_enabled: bool = speed_profile_enabled
        boost_spd = _validate_non_negative(straight_boost_speed, "straight_boost_speed")
        if boost_spd > 100.0:
            raise ConfigurationError(
                f"straight_boost_speed must be in [0.0, 100.0], got {straight_boost_speed}."
            )
        self._straight_boost_speed: float = boost_spd
        med_spd = _validate_non_negative(medium_cruise_speed, "medium_cruise_speed")
        if med_spd > 100.0:
            raise ConfigurationError(
                f"medium_cruise_speed must be in [0.0, 100.0], got {medium_cruise_speed}."
            )
        self._medium_cruise_speed: float = med_spd
        if (
            isinstance(straight_boost_confirm_frames, bool)
            or not isinstance(straight_boost_confirm_frames, int)
            or straight_boost_confirm_frames < 1
        ):
            raise ConfigurationError(
                "straight_boost_confirm_frames must be an int >= 1, "
                f"got {straight_boost_confirm_frames}."
            )
        self._straight_boost_confirm_frames: int = straight_boost_confirm_frames
        if (
            isinstance(pre_corner_brake_frames, bool)
            or not isinstance(pre_corner_brake_frames, int)
            or not (0 <= pre_corner_brake_frames <= 5)
        ):
            raise ConfigurationError(
                "pre_corner_brake_frames must be an int in [0, 5], "
                f"got {pre_corner_brake_frames}."
            )
        self._pre_corner_brake_frames: int = pre_corner_brake_frames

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
        self._prev_wheel: float | None = None
        self._last_sharp_turn_wheel: float | None = None
        self._turn_coast_frames_remaining: int = 0
        self._straight_confirm_count: int = 0
        self._prev_speed: float = 0.0
        self._brake_frames_remaining: int = 0
        self._last_speed_zone: str = "off"

    @property
    def last_speed_zone(self) -> str:
        """Most recent speed-profile zone (``'off'``, ``'boost'``, ``'medium'``, or ``'base'``)."""
        return self._last_speed_zone

    def configure_speed_profile(
        self,
        *,
        enabled: bool | None = None,
        straight_boost_speed: float | None = None,
        medium_cruise_speed: float | None = None,
        pre_corner_brake_frames: int | None = None,
    ) -> None:
        """Update opt-in 3-zone speed-profile settings live without touching steering."""
        if enabled is not None:
            if not isinstance(enabled, bool):
                raise ConfigurationError("speed_profile_enabled must be a bool.")
            if enabled != self._speed_profile_enabled:
                self._straight_confirm_count = 0
                self._brake_frames_remaining = 0
                self._last_speed_zone = "base" if enabled else "off"
            self._speed_profile_enabled = enabled
        if straight_boost_speed is not None:
            boost_spd = _validate_non_negative(straight_boost_speed, "straight_boost_speed")
            if boost_spd > 100.0:
                raise ConfigurationError(
                    f"straight_boost_speed must be in [0.0, 100.0], got {straight_boost_speed}."
                )
            self._straight_boost_speed = boost_spd
        if medium_cruise_speed is not None:
            med_spd = _validate_non_negative(medium_cruise_speed, "medium_cruise_speed")
            if med_spd > 100.0:
                raise ConfigurationError(
                    f"medium_cruise_speed must be in [0.0, 100.0], got {medium_cruise_speed}."
                )
            self._medium_cruise_speed = med_spd
        if pre_corner_brake_frames is not None:
            if (
                isinstance(pre_corner_brake_frames, bool)
                or not isinstance(pre_corner_brake_frames, int)
                or not (0 <= pre_corner_brake_frames <= 5)
            ):
                raise ConfigurationError(
                    "pre_corner_brake_frames must be an int in [0, 5], "
                    f"got {pre_corner_brake_frames}."
                )
            self._pre_corner_brake_frames = pre_corner_brake_frames
            if pre_corner_brake_frames == 0:
                self._brake_frames_remaining = 0

    def reset(self) -> None:
        """Reset PID integral, derivative filter, steering smoother, and timestamp memory."""
        self._integral = 0.0
        self._prev_error = None
        self._filtered_derivative = 0.0
        self._prev_timestamp_sec = None
        self._prev_wheel = None
        self._last_sharp_turn_wheel = None
        self._turn_coast_frames_remaining = 0
        self._straight_confirm_count = 0
        self._prev_speed = 0.0
        self._brake_frames_remaining = 0
        self._last_speed_zone = "base" if self._speed_profile_enabled else "off"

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
            # Freeze the integral and reset derivative/smoother on an unreliable lane.
            self._prev_error = None
            self._filtered_derivative = 0.0
            self._prev_wheel = None
            self._straight_confirm_count = 0
            self._brake_frames_remaining = 0
            self._prev_speed = 0.0
            self._last_speed_zone = "base" if self._speed_profile_enabled else "off"
            if (
                self._turn_coast_max_frames > 0
                and self._last_sharp_turn_wheel is not None
                and self._turn_coast_frames_remaining > 0
                and lane.surface_on_mat
            ):
                self._turn_coast_frames_remaining -= 1
                coast_speed = min(self._turn_coast_speed, self._min_speed)
                return ControlCommand.clamped(
                    wheel=self._last_sharp_turn_wheel,
                    speed=coast_speed,
                    frame_index=frame_index,
                    timestamp_sec=ts,
                )
            self._last_sharp_turn_wheel = None
            self._turn_coast_frames_remaining = 0
            if lane.confidence <= 0.0:
                return ControlCommand.stop(frame_index=frame_index, timestamp_sec=ts)
            safety_speed = min(self._low_confidence_speed, self._min_speed)
            return ControlCommand.clamped(
                wheel=50.0,
                speed=safety_speed,
                frame_index=frame_index,
                timestamp_sec=ts,
            )

        raw_curvature = lane.curvature_rad_inv
        abs_curvature = abs(raw_curvature)
        if abs_curvature <= self._curvature_deadband:
            effective_curvature = 0.0
        else:
            effective_curvature = math.copysign(
                abs_curvature - self._curvature_deadband,
                raw_curvature,
            )

        # Suppress Turn-Ahead when it conflicts with a strong detected curve heading,
        # or with a strong lateral offset when heading does NOT agree with Turn-Ahead
        # (e.g., dark background furniture on a straightaway, without blocking hairpin entry).
        ta_conflicts_lane = (
            (
                abs(lane.heading_error_rad) >= 0.25
                and lane.turn_ahead_direction * lane.heading_error_rad < 0.0
            )
            or (
                abs(lane.lateral_offset) >= 0.45
                and lane.turn_ahead_direction * lane.lateral_offset < 0.0
                and lane.turn_ahead_direction * lane.heading_error_rad <= 0.20
            )
        )
        effective_ta_dir = 0.0 if ta_conflicts_lane else lane.turn_ahead_direction
        effective_ta_strength = 0.0 if ta_conflicts_lane else lane.turn_ahead_strength

        directional_ta_active = (
            self._fast_attack_turn_threshold is not None
            and effective_ta_strength >= self._fast_attack_turn_threshold
            and abs(effective_ta_dir) >= 0.15
        )
        sharp_turn_active = (
            self._fast_attack_turn_threshold is not None
            and (
                directional_ta_active
                or abs(lane.heading_error_rad) >= 0.24
                or abs(effective_curvature) >= 0.0020
            )
        )

        # Attenuate heading and derivative influence on low-confidence or
        # conflicting curved edge detections so spurious heading spikes cannot
        # override lateral offset — except during a confirmed sharp turn.
        if (
            not sharp_turn_active
            and self._heading_full_confidence > self._min_confidence
            and lane.confidence < self._heading_full_confidence
        ):
            conf_ratio = float(
                np.clip(
                    (lane.confidence - self._min_confidence)
                    / (self._heading_full_confidence - self._min_confidence),
                    0.0,
                    1.0,
                )
            )
            heading_scale = conf_ratio * conf_ratio
            derivative_scale = conf_ratio
        else:
            heading_scale = self._corner_heading_boost if sharp_turn_active else 1.0
            derivative_scale = 1.0

        if (
            not sharp_turn_active
            and self._conflict_heading_scale < 1.0
            and lane.lateral_offset * lane.heading_error_rad < 0.0
            and lane.confidence < self._heading_full_confidence
        ):
            heading_scale *= self._conflict_heading_scale

        # During a confirmed sharp turn, preserve lateral-offset authority when the
        # car is already drifting toward the inner border so it does not cut across
        # the boundary line; attenuate mildly only on confirmed turn-ahead entry or
        # small centering offsets.
        turn_dir = (
            math.copysign(1.0, effective_ta_dir)
            if directional_ta_active
            else (
                math.copysign(1.0, lane.heading_error_rad)
                if abs(lane.heading_error_rad) > 1e-6
                else 0.0
            )
        )
        if sharp_turn_active and turn_dir != 0.0 and lane.lateral_offset * turn_dir < 0.0:
            if directional_ta_active:
                lateral_scale = 0.50
            elif abs(lane.lateral_offset) >= 0.30:
                lateral_scale = 1.0
            else:
                lateral_scale = 0.65
        else:
            lateral_scale = 1.0

        error = (
            (self._lateral_weight * lateral_scale) * lane.lateral_offset
            + (self._heading_weight * heading_scale) * lane.heading_error_rad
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

        # LaneMath.compute_curvature returns -d2x/dy2 / (1 + (dx/dy)^2)^1.5
        # (positive for left-bending curves, negative for right-bending curves),
        # so steering feedforward subtracts k_curvature * effective_curvature.
        curvature_feedforward = (
            -(self._k_curvature * min(1.0, heading_scale)) * effective_curvature
        )
        turn_ahead_feedforward = (
            self._turn_ahead_gain
            * effective_ta_dir
            * effective_ta_strength
        )

        steering_delta = (
            self._kp * error
            + self._ki * self._integral
            + (self._kd * derivative_scale) * self._filtered_derivative
            + curvature_feedforward
            + turn_ahead_feedforward
        )
        wheel = float(np.clip(50.0 + steering_delta, 0.0, 100.0))
        if self._prev_wheel is not None and not sharp_turn_active:
            if self._steering_smoothing_alpha < 1.0:
                wheel = (
                    self._steering_smoothing_alpha * wheel
                    + (1.0 - self._steering_smoothing_alpha) * self._prev_wheel
                )
            if self._max_wheel_delta_per_frame is not None:
                delta = wheel - self._prev_wheel
                if abs(delta) > self._max_wheel_delta_per_frame:
                    wheel = self._prev_wheel + math.copysign(
                        self._max_wheel_delta_per_frame, delta
                    )
        wheel = float(np.clip(wheel, 0.0, 100.0))
        self._prev_wheel = wheel
        if self._turn_coast_max_frames > 0:
            if sharp_turn_active or wheel <= 20.0 or wheel >= 80.0:
                self._last_sharp_turn_wheel = wheel
                self._turn_coast_frames_remaining = self._turn_coast_max_frames
            else:
                self._last_sharp_turn_wheel = None
                self._turn_coast_frames_remaining = 0

        # Adaptive forward speed: opt-in 3-zone speed profile when enabled,
        # otherwise unchanged continuous adaptive speed formula.
        if self._speed_profile_enabled:
            d_fwd = lane.d_forward
            bend = lane.bend_strength
            abs_wheel_dev = abs(wheel - 50.0)
            is_straight_frame = (
                d_fwd is not None
                and d_fwd >= 0.65
                and abs(lane.lateral_offset) < 0.25
                and abs_wheel_dev < 14.0
                and bend is not None
                and bend < 0.35
            )
            if is_straight_frame:
                self._straight_confirm_count += 1
            else:
                self._straight_confirm_count = 0

            needs_base_brake = (
                d_fwd is None
                or d_fwd < 0.50
                or (bend is not None and bend >= 0.65)
                or abs_wheel_dev >= 35.0
            )
            if needs_base_brake:
                self._straight_confirm_count = 0
                if (
                    self._pre_corner_brake_frames > 0
                    and self._prev_speed > 35.0
                    and self._brake_frames_remaining == 0
                ):
                    self._brake_frames_remaining = self._pre_corner_brake_frames
                if self._brake_frames_remaining > 0:
                    self._brake_frames_remaining -= 1
                    adaptive_speed = 0.0
                else:
                    adaptive_speed = self._min_speed
                self._last_speed_zone = "base"
            elif self._straight_confirm_count >= self._straight_boost_confirm_frames:
                self._brake_frames_remaining = 0
                adaptive_speed = max(self._min_speed, self._straight_boost_speed)
                self._last_speed_zone = "boost"
            else:
                # Open/moderate curve (d_forward >= 0.50, bend < 0.65, |wheel-50| < 35):
                # holds Medium Cruise (e.g. 26%) even when d_forward >= 0.65 & |wheel-50| = 18.
                self._brake_frames_remaining = 0
                adaptive_speed = max(self._min_speed, self._medium_cruise_speed)
                self._last_speed_zone = "medium"
            self._prev_speed = adaptive_speed
        else:
            steering_effort = min(1.0, abs(wheel - 50.0) / 50.0)
            effective_error = (
                max(abs(error), abs(lane.lateral_offset))
                if self._steering_speed_gain > 0.0
                else abs(error)
            )
            penalty = (
                self._error_speed_gain * effective_error
                + self._curvature_speed_gain * abs(effective_curvature)
                + self._steering_speed_gain * steering_effort
                + self._turn_ahead_speed_gain * lane.turn_ahead_strength
            )
            speed_span = self._max_speed - self._min_speed
            adaptive_speed = self._max_speed - min(1.0, penalty) * speed_span
            self._prev_speed = adaptive_speed
            self._last_speed_zone = "off"

        return ControlCommand.clamped(
            wheel=wheel,
            speed=adaptive_speed,
            frame_index=frame_index,
            timestamp_sec=ts,
        )
