"""Reverse-recovery (3-point turn) wrapper for lost-lane situations on the real car."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import statistics
import threading

from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
    LaneDetectionError,
)
from src.core.interfaces import DrivingController
from src.core.models import ControlCommand, LaneGeometry


class RecoveryState(Enum):
    """Lifecycle phase of :class:`ReverseRecoveryController`.

    Attributes:
        TRACKING: Lane is tracked (or never tracked yet); the inner controller drives.
        LOST: A previously tracked lane is currently lost; debouncing before reversing.
        RECOVERING: A timed reverse pulse with opposite steering is in progress.
        HALTED: The consecutive-pulse safety cap was reached; holding a full stop
            until a valid lane is re-acquired.
    """

    TRACKING = "TRACKING"
    LOST = "LOST"
    RECOVERING = "RECOVERING"
    HALTED = "HALTED"


def _validate_float(
    value: float,
    name: str,
    *,
    min_value: float,
    max_value: float,
    min_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ConfigurationError(f"{name} must be finite, got {numeric}.")
    below = numeric < min_value if min_inclusive else numeric <= min_value
    if below or numeric > max_value:
        bracket = "[" if min_inclusive else "("
        raise ConfigurationError(
            f"{name} must be in {bracket}{min_value}, {max_value}], got {numeric}."
        )
    return numeric


def _validate_int(value: int, name: str, *, min_value: int, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an int, got {type(value).__name__}.")
    if not min_value <= value <= max_value:
        raise ConfigurationError(
            f"{name} must be in [{min_value}, {max_value}], got {value}."
        )
    return value


@dataclass(frozen=True, slots=True)
class ReverseRecoveryConfig:
    """Validated tuning for the reverse-recovery state machine.

    Attributes:
        lost_confidence: Lane is "lost" when ``confidence <= lost_confidence``.
        reacquire_confidence: Minimum confidence that counts as a valid tracked lane
            (arms recovery, exits a pulse, and feeds the turn-direction memory).
        lost_debounce_frames: Consecutive lost frames required before a pulse starts.
        pulse_duration_sec: Duration of one reverse pulse in frame-timestamp seconds.
        min_pulse_duration_sec: Minimum reverse pulse duration before a clean
            re-acquire may abort the pulse early.
        pulse_exit_confidence: Minimum lane confidence required on a clean
            re-acquire frame to abort an active pulse.
        pulse_exit_max_offset: Maximum ``|lateral_offset|`` allowed on a clean
            re-acquire frame to abort an active pulse.
        reacquire_confirm_frames: Consecutive clean re-acquire frames required
            after ``min_pulse_duration_sec`` to abort an active pulse.
        max_pulse_frames: Hard frame cap per pulse in case timestamps stall.
        reverse_speed: Reverse throttle magnitude when swinging out of a turn.
        centered_reverse_speed: Gentler reverse magnitude when the lane was straight.
        reverse_steering_offset: Steering offset from ``50`` applied opposite to the
            last turn direction (``50`` = full lock).
        straight_wheel_band: Remembered ``|wheel - 50|`` at or below which the last
            lane is considered straight (reverse centered).
        direction_window_frames: Number of recent confident commands used (via
            median) to infer the last turn direction.
        direction_min_confidence: Minimum lane confidence required to record a
            steering command into turn-direction memory.
        max_consecutive_pulses: Safety cap on reverse pulses without stable tracking;
            afterwards the car holds ``speed=0``.
        stable_frames_to_reset: Consecutive valid frames that re-arm the pulse budget.
    """

    lost_confidence: float = 0.0
    reacquire_confidence: float = 0.25
    lost_debounce_frames: int = 2
    pulse_duration_sec: float = 0.70
    min_pulse_duration_sec: float = 0.25
    pulse_exit_confidence: float = 0.40
    pulse_exit_max_offset: float = 0.85
    reacquire_confirm_frames: int = 2
    max_pulse_frames: int = 30
    reverse_speed: float = 55.0
    centered_reverse_speed: float = 35.0
    reverse_steering_offset: float = 50.0
    straight_wheel_band: float = 6.0
    direction_window_frames: int = 12
    direction_min_confidence: float = 0.45
    max_consecutive_pulses: int = 4
    stable_frames_to_reset: int = 15

    def __post_init__(self) -> None:
        lost = _validate_float(
            self.lost_confidence, "lost_confidence", min_value=0.0, max_value=1.0
        )
        reacquire = _validate_float(
            self.reacquire_confidence,
            "reacquire_confidence",
            min_value=0.0,
            max_value=1.0,
            min_inclusive=False,
        )
        if reacquire <= lost:
            raise ConfigurationError(
                f"reacquire_confidence ({reacquire}) must be > lost_confidence ({lost})."
            )
        object.__setattr__(self, "lost_confidence", lost)
        object.__setattr__(self, "reacquire_confidence", reacquire)
        _validate_int(
            self.lost_debounce_frames, "lost_debounce_frames", min_value=1, max_value=30
        )
        pulse_dur = _validate_float(
            self.pulse_duration_sec,
            "pulse_duration_sec",
            min_value=0.0,
            max_value=3.0,
            min_inclusive=False,
        )
        object.__setattr__(self, "pulse_duration_sec", pulse_dur)
        min_pulse_dur = _validate_float(
            self.min_pulse_duration_sec,
            "min_pulse_duration_sec",
            min_value=0.0,
            max_value=pulse_dur,
        )
        object.__setattr__(self, "min_pulse_duration_sec", min_pulse_dur)
        object.__setattr__(
            self,
            "pulse_exit_confidence",
            _validate_float(
                self.pulse_exit_confidence,
                "pulse_exit_confidence",
                min_value=0.0,
                max_value=1.0,
                min_inclusive=False,
            ),
        )
        object.__setattr__(
            self,
            "pulse_exit_max_offset",
            _validate_float(
                self.pulse_exit_max_offset,
                "pulse_exit_max_offset",
                min_value=0.0,
                max_value=1.0,
                min_inclusive=False,
            ),
        )
        _validate_int(
            self.reacquire_confirm_frames,
            "reacquire_confirm_frames",
            min_value=1,
            max_value=30,
        )
        _validate_int(self.max_pulse_frames, "max_pulse_frames", min_value=1, max_value=300)
        for name in ("reverse_speed", "centered_reverse_speed"):
            object.__setattr__(
                self,
                name,
                _validate_float(
                    getattr(self, name),
                    name,
                    min_value=0.0,
                    max_value=100.0,
                    min_inclusive=False,
                ),
            )
        object.__setattr__(
            self,
            "reverse_steering_offset",
            _validate_float(
                self.reverse_steering_offset,
                "reverse_steering_offset",
                min_value=0.0,
                max_value=50.0,
            ),
        )
        object.__setattr__(
            self,
            "straight_wheel_band",
            _validate_float(
                self.straight_wheel_band,
                "straight_wheel_band",
                min_value=0.0,
                max_value=50.0,
                min_inclusive=False,
            ),
        )
        _validate_int(
            self.direction_window_frames,
            "direction_window_frames",
            min_value=1,
            max_value=60,
        )
        object.__setattr__(
            self,
            "direction_min_confidence",
            _validate_float(
                self.direction_min_confidence,
                "direction_min_confidence",
                min_value=0.0,
                max_value=1.0,
                min_inclusive=False,
            ),
        )
        _validate_int(
            self.max_consecutive_pulses,
            "max_consecutive_pulses",
            min_value=1,
            max_value=10,
        )
        _validate_int(
            self.stable_frames_to_reset,
            "stable_frames_to_reset",
            min_value=1,
            max_value=600,
        )

    @classmethod
    def live_gentle(cls) -> ReverseRecoveryConfig:
        """Return a gentle, short-pulse live safety-net profile.

        Ignores single-frame dropouts (``lost_debounce_frames=2``), uses a
        20-frame turn-direction window so 1-2 noisy frames never flip reverse
        steering, and issues a snappy (``0.32s``) slow (``32%``) opposite-steered
        reverse pulse to rotate the nose inside tight hairpins without backing
        too far up.
        """
        return cls(
            lost_debounce_frames=2,
            pulse_duration_sec=0.32,
            min_pulse_duration_sec=0.16,
            reverse_speed=32.0,
            centered_reverse_speed=24.0,
            reverse_steering_offset=50.0,
            direction_window_frames=20,
            max_consecutive_pulses=3,
            reacquire_confirm_frames=2,
        )


class ReverseRecoveryController(DrivingController):
    """``DrivingController`` decorator adding a bounded 3-point-turn reverse recovery.

    The wrapped controller drives normally. Once a lane has been tracked with at
    least ``reacquire_confidence`` (cold-start guard), a lane loss lasting
    ``lost_debounce_frames`` starts a timed reverse pulse whose steering is
    opposite to the remembered turn direction: after a right turn
    (``wheel > 50``) it reverses with left steering, swinging the nose right
    into the curve, and vice versa; a straight lane reverses centered at a
    gentler speed. A pulse ends immediately when a valid lane is re-acquired or
    when its duration elapses. At most ``max_consecutive_pulses`` pulses are
    issued without ``stable_frames_to_reset`` frames of valid tracking; after
    that the controller holds ``speed=0`` (``HALTED``) so the car can never
    back away indefinitely. The inner controller is reset whenever a pulse ends
    so no integral or derivative state carries over.

    The state is read by the web/UI thread, so state transitions and snapshots
    are guarded by a lock.
    """

    def __init__(
        self,
        inner: DrivingController,
        config: ReverseRecoveryConfig | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        """Wrap ``inner`` with reverse recovery.

        Args:
            inner: Forward driving controller to delegate to while tracking.
            config: Optional recovery tuning; defaults to ``ReverseRecoveryConfig()``.
            enabled: Whether recovery is active; when False this is a pass-through.

        Raises:
            ConfigurationError: If ``inner``, ``config`` or ``enabled`` is invalid.
        """
        if not isinstance(inner, DrivingController):
            raise ConfigurationError("inner must implement DrivingController.")
        if config is not None and not isinstance(config, ReverseRecoveryConfig):
            raise ConfigurationError("config must be a ReverseRecoveryConfig.")
        if not isinstance(enabled, bool):
            raise ConfigurationError("enabled must be a bool.")
        self._inner: DrivingController = inner
        self._config: ReverseRecoveryConfig = (
            config if config is not None else ReverseRecoveryConfig()
        )
        self._enabled: bool = enabled
        self._lock: threading.Lock = threading.Lock()
        self._recent_wheels: deque[float] = deque(
            maxlen=self._config.direction_window_frames
        )
        self._state: RecoveryState = RecoveryState.TRACKING
        self._has_tracked: bool = False
        self._lost_frames: int = 0
        self._stable_frames: int = 0
        self._pulses_used: int = 0
        self._pulse_start_sec: float = 0.0
        self._pulse_frames: int = 0
        self._reacquire_frames: int = 0
        self._pulse_wheel: float = 50.0
        self._pulse_speed: float = self._config.reverse_speed

    @property
    def config(self) -> ReverseRecoveryConfig:
        """Return the immutable recovery configuration."""
        return self._config

    @property
    def inner(self) -> DrivingController:
        """Return the wrapped forward controller."""
        return self._inner

    @property
    def enabled(self) -> bool:
        """Return whether reverse recovery is active."""
        with self._lock:
            return self._enabled

    @property
    def state(self) -> RecoveryState:
        """Return the current recovery state."""
        with self._lock:
            return self._state

    @property
    def pulses_used(self) -> int:
        """Return reverse pulses issued since tracking was last stable."""
        with self._lock:
            return self._pulses_used

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable recovery; disabling aborts any pulse and resets state.

        Raises:
            ConfigurationError: If ``enabled`` is not a bool.
        """
        if not isinstance(enabled, bool):
            raise ConfigurationError("enabled must be a bool.")
        with self._lock:
            if enabled == self._enabled:
                return
            self._enabled = enabled
            was_recovering = self._state is RecoveryState.RECOVERING
            self._clear_locked()
        if was_recovering:
            self._inner.reset()

    def reset(self) -> None:
        """Reset the inner controller and all recovery memory (cold-start guard re-armed)."""
        with self._lock:
            self._clear_locked()
        self._inner.reset()

    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        """Return the inner command, or a reverse/stop command while recovering.

        Raises:
            LaneDetectionError: If ``lane`` is not a ``LaneGeometry``.
            InvalidControlCommandError: If frame metadata is invalid.
        """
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
        with self._lock:
            if not self._enabled:
                enabled = False
            else:
                enabled = True
                override, reset_inner = self._advance_locked(lane, frame_index, ts)
        if not enabled:
            return self._inner.compute_command(lane, frame_index, ts)
        if reset_inner:
            self._inner.reset()
        if override is not None:
            return override

        command = self._inner.compute_command(lane, frame_index, ts)
        with self._lock:
            if self._enabled and self._is_direction_sample(lane):
                self._recent_wheels.append(command.wheel)
        return command

    def _advance_locked(
        self, lane: LaneGeometry, frame_index: int, ts: float
    ) -> tuple[ControlCommand | None, bool]:
        """Advance the state machine; return ``(override_command, reset_inner)``."""
        cfg = self._config
        valid = self._is_valid(lane)
        lost = (
            lane.centerline_points.shape[0] == 0
            or lane.confidence <= cfg.lost_confidence
        )
        reset_inner = False

        if self._state is RecoveryState.RECOVERING:
            elapsed = ts - self._pulse_start_sec
            if elapsed >= cfg.min_pulse_duration_sec and self._is_clean_reacquire(lane):
                self._reacquire_frames += 1
            else:
                self._reacquire_frames = 0

            if self._reacquire_frames >= cfg.reacquire_confirm_frames:
                self._state = RecoveryState.TRACKING
                self._reacquire_frames = 0
                reset_inner = True
            elif (
                elapsed >= cfg.pulse_duration_sec
                or self._pulse_frames >= cfg.max_pulse_frames
            ):
                self._state = RecoveryState.LOST
                self._lost_frames = 0
                self._reacquire_frames = 0
                return (
                    ControlCommand.stop(frame_index=frame_index, timestamp_sec=ts),
                    True,
                )
            else:
                self._pulse_frames += 1
                return (self._reverse_command(frame_index, ts), False)

        if valid:
            self._has_tracked = True
            self._lost_frames = 0
            self._stable_frames += 1
            if self._stable_frames >= cfg.stable_frames_to_reset:
                self._pulses_used = 0
            self._state = RecoveryState.TRACKING
            return (None, reset_inner)

        self._stable_frames = 0
        if self._state is RecoveryState.HALTED:
            return (ControlCommand.stop(frame_index=frame_index, timestamp_sec=ts), reset_inner)
        if not lost:
            # Weak but non-zero detection: let the inner controller creep safely.
            return (None, reset_inner)

        self._lost_frames += 1
        if not self._has_tracked:
            return (None, reset_inner)
        self._state = RecoveryState.LOST
        if self._lost_frames < cfg.lost_debounce_frames:
            return (None, reset_inner)
        if self._pulses_used >= cfg.max_consecutive_pulses:
            self._state = RecoveryState.HALTED
            return (ControlCommand.stop(frame_index=frame_index, timestamp_sec=ts), reset_inner)

        self._start_pulse_locked(ts)
        return (self._reverse_command(frame_index, ts), reset_inner)

    def _start_pulse_locked(self, ts: float) -> None:
        """Begin a reverse pulse steering opposite to the remembered turn direction."""
        cfg = self._config
        remembered = (
            float(statistics.median(self._recent_wheels))
            if self._recent_wheels
            else 50.0
        )
        turn = remembered - 50.0
        if abs(turn) <= cfg.straight_wheel_band:
            self._pulse_wheel = 50.0
            self._pulse_speed = cfg.centered_reverse_speed
        else:
            direction = 1.0 if turn > 0.0 else -1.0
            self._pulse_wheel = 50.0 - direction * cfg.reverse_steering_offset
            self._pulse_speed = cfg.reverse_speed
        self._state = RecoveryState.RECOVERING
        self._pulses_used += 1
        self._pulse_start_sec = ts
        self._pulse_frames = 1
        self._reacquire_frames = 0
        self._lost_frames = 0

    def _reverse_command(self, frame_index: int, ts: float) -> ControlCommand:
        return ControlCommand.reverse(
            wheel=self._pulse_wheel,
            speed=self._pulse_speed,
            frame_index=frame_index,
            timestamp_sec=ts,
        )

    def _is_valid(self, lane: LaneGeometry) -> bool:
        return (
            lane.centerline_points.shape[0] > 0
            and lane.confidence >= self._config.reacquire_confidence
        )

    def _is_direction_sample(self, lane: LaneGeometry) -> bool:
        min_conf = max(
            self._config.reacquire_confidence,
            self._config.direction_min_confidence,
        )
        return lane.centerline_points.shape[0] > 0 and lane.confidence >= min_conf

    def _is_clean_reacquire(self, lane: LaneGeometry) -> bool:
        min_conf = max(
            self._config.reacquire_confidence,
            self._config.pulse_exit_confidence,
        )
        return (
            lane.centerline_points.shape[0] > 0
            and lane.confidence >= min_conf
            and abs(lane.lateral_offset) <= self._config.pulse_exit_max_offset
        )

    def _clear_locked(self) -> None:
        self._recent_wheels.clear()
        self._state = RecoveryState.TRACKING
        self._has_tracked = False
        self._lost_frames = 0
        self._stable_frames = 0
        self._pulses_used = 0
        self._pulse_start_sec = 0.0
        self._pulse_frames = 0
        self._reacquire_frames = 0
        self._pulse_wheel = 50.0
        self._pulse_speed = self._config.reverse_speed
