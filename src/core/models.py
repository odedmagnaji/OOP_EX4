"""Validated domain data models for the autonomous RC car control pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
    InvalidFrameError,
    LaneDetectionError,
    SimulationBoundsError,
)


def _ensure_finite_float(
    value: float,
    name: str,
    exc_type: type[Exception],
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate that a numeric value is a real finite float within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise exc_type(f"{name} must be a numeric value, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise exc_type(f"{name} must be finite, got {numeric}.")
    if min_value is not None and numeric < min_value:
        raise exc_type(f"{name} must be >= {min_value}, got {numeric}.")
    if max_value is not None and numeric > max_value:
        raise exc_type(f"{name} must be <= {max_value}, got {numeric}.")
    return numeric


def _ensure_non_negative_int(
    value: int,
    name: str,
    exc_type: type[Exception],
) -> int:
    """Validate that a value is a non-negative integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise exc_type(f"{name} must be an integer, got {type(value).__name__}.")
    integer = int(value)
    if integer < 0:
        raise exc_type(f"{name} must be >= 0, got {integer}.")
    return integer


def _validate_point_array(
    points: np.ndarray,
    name: str,
    exc_type: type[Exception],
    *,
    allow_empty: bool = False,
) -> np.ndarray:
    """Validate and convert an (N, 2) coordinate array to contiguous float64."""
    if not isinstance(points, np.ndarray):
        raise exc_type(f"{name} must be a numpy.ndarray, got {type(points).__name__}.")
    if points.ndim != 2 or points.shape[1] != 2:
        raise exc_type(f"{name} must have shape (N, 2), got {points.shape}.")
    if not allow_empty and points.shape[0] == 0:
        raise exc_type(f"{name} must not be empty.")
    arr = np.asarray(points, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise exc_type(f"{name} must contain only finite values.")
    return arr


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Immutable container for a single FPV video frame and its timing metadata.

    Attributes:
        image: BGR/RGB image array of shape ``(H, W, 3)`` and dtype ``uint8``.
        frame_index: Zero-based sequential frame counter (``>= 0``).
        timestamp_sec: Capture or simulation timestamp in seconds (``>= 0.0``).
        source_id: Non-empty identifier of the producing frame source.
        capture_monotonic_sec: Optional ``time.monotonic()`` capture timestamp for
            live-frame latency/staleness measurement.
    """

    image: np.ndarray
    frame_index: int
    timestamp_sec: float
    source_id: str = "default"
    capture_monotonic_sec: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image, np.ndarray):
            raise InvalidFrameError(
                f"Frame image must be a numpy.ndarray, got {type(self.image).__name__}."
            )
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise InvalidFrameError(
                f"Frame image must have shape (H, W, 3), got {self.image.shape}."
            )
        if self.image.shape[0] <= 0 or self.image.shape[1] <= 0:
            raise InvalidFrameError(
                f"Frame image dimensions must be positive, got {self.image.shape[:2]}."
            )
        if self.image.dtype != np.uint8:
            raise InvalidFrameError(
                f"Frame image dtype must be uint8, got {self.image.dtype}."
            )
        object.__setattr__(
            self,
            "frame_index",
            _ensure_non_negative_int(self.frame_index, "frame_index", InvalidFrameError),
        )
        object.__setattr__(
            self,
            "timestamp_sec",
            _ensure_finite_float(
                self.timestamp_sec, "timestamp_sec", InvalidFrameError, min_value=0.0
            ),
        )
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise InvalidFrameError("source_id must be a non-empty string.")
        if self.capture_monotonic_sec is not None:
            object.__setattr__(
                self,
                "capture_monotonic_sec",
                _ensure_finite_float(
                    self.capture_monotonic_sec,
                    "capture_monotonic_sec",
                    InvalidFrameError,
                    min_value=0.0,
                ),
            )

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return int(self.image.shape[1])

    @property
    def shape(self) -> tuple[int, int, int]:
        """Frame shape as ``(height, width, channels)``."""
        return (self.height, self.width, 3)


@dataclass(frozen=True, slots=True)
class LaneGeometry:
    """Detected lane centerline geometry and normalized control errors.

    Attributes:
        centerline_points: ``(N, 2)`` float64 coordinates ``(x, y)`` of the centerline.
        poly_coeffs: 1D float64 polynomial coefficients ``x = f(y)`` (length >= 2).
        lateral_offset: Normalized lateral offset in ``[-1.0, 1.0]`` (positive = lane right of center).
        heading_error_rad: Heading angle error in radians (positive = lane tilts right ahead).
        confidence: Detection confidence score in ``[0.0, 1.0]``.
        left_points: Optional ``(M, 2)`` left lane boundary coordinates.
        right_points: Optional ``(K, 2)`` right lane boundary coordinates.
        curvature_rad_inv: Signed lane curvature at the lookahead row (1/px or 1/m).
        is_extrapolated: True when centerline was inferred from a single lane boundary.
    """

    centerline_points: np.ndarray
    poly_coeffs: np.ndarray
    lateral_offset: float
    heading_error_rad: float
    confidence: float
    left_points: np.ndarray | None = None
    right_points: np.ndarray | None = None
    curvature_rad_inv: float = 0.0
    is_extrapolated: bool = False
    turn_ahead_direction: float = 0.0
    turn_ahead_strength: float = 0.0
    surface_on_mat: bool = True
    d_forward: float | None = None
    bend_strength: float | None = None

    def __post_init__(self) -> None:
        center = _validate_point_array(
            self.centerline_points,
            "centerline_points",
            LaneDetectionError,
            allow_empty=True,
        )
        object.__setattr__(self, "centerline_points", center)

        if not isinstance(self.poly_coeffs, np.ndarray):
            raise LaneDetectionError(
                f"poly_coeffs must be a numpy.ndarray, got {type(self.poly_coeffs).__name__}."
            )
        if self.poly_coeffs.ndim != 1 or self.poly_coeffs.shape[0] < 2:
            raise LaneDetectionError(
                f"poly_coeffs must be 1D with length >= 2, got shape {self.poly_coeffs.shape}."
            )
        coeffs = np.asarray(self.poly_coeffs, dtype=np.float64)
        if not np.all(np.isfinite(coeffs)):
            raise LaneDetectionError("poly_coeffs must contain only finite values.")
        object.__setattr__(self, "poly_coeffs", coeffs)

        object.__setattr__(
            self,
            "lateral_offset",
            _ensure_finite_float(
                self.lateral_offset,
                "lateral_offset",
                LaneDetectionError,
                min_value=-1.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "heading_error_rad",
            _ensure_finite_float(
                self.heading_error_rad, "heading_error_rad", LaneDetectionError
            ),
        )
        object.__setattr__(
            self,
            "confidence",
            _ensure_finite_float(
                self.confidence,
                "confidence",
                LaneDetectionError,
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "curvature_rad_inv",
            _ensure_finite_float(
                self.curvature_rad_inv, "curvature_rad_inv", LaneDetectionError
            ),
        )
        object.__setattr__(
            self,
            "turn_ahead_direction",
            _ensure_finite_float(
                self.turn_ahead_direction,
                "turn_ahead_direction",
                LaneDetectionError,
                min_value=-1.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "turn_ahead_strength",
            _ensure_finite_float(
                self.turn_ahead_strength,
                "turn_ahead_strength",
                LaneDetectionError,
                min_value=0.0,
                max_value=1.0,
            ),
        )
        if self.d_forward is not None:
            object.__setattr__(
                self,
                "d_forward",
                _ensure_finite_float(
                    self.d_forward,
                    "d_forward",
                    LaneDetectionError,
                    min_value=0.0,
                    max_value=1.0,
                ),
            )
        if self.bend_strength is not None:
            object.__setattr__(
                self,
                "bend_strength",
                _ensure_finite_float(
                    self.bend_strength,
                    "bend_strength",
                    LaneDetectionError,
                    min_value=0.0,
                    max_value=1.0,
                ),
            )
        if self.left_points is not None:
            object.__setattr__(
                self,
                "left_points",
                _validate_point_array(
                    self.left_points, "left_points", LaneDetectionError, allow_empty=True
                ),
            )
        if self.right_points is not None:
            object.__setattr__(
                self,
                "right_points",
                _validate_point_array(
                    self.right_points, "right_points", LaneDetectionError, allow_empty=True
                ),
            )
        if not isinstance(self.is_extrapolated, bool):
            raise LaneDetectionError("is_extrapolated must be a bool.")
        if not isinstance(self.surface_on_mat, bool):
            raise LaneDetectionError("surface_on_mat must be a bool.")


@dataclass(frozen=True, slots=True)
class ControlCommand:
    """Bounded steering and throttle command for the RC car.

    Forward-only by default: ``speed`` must lie in ``[0.0, 100.0]``. Reverse
    motion is an explicit opt-in (``allow_reverse=True``, normally created via
    :meth:`reverse`) which widens ``speed`` to the signed range
    ``[-100.0, 100.0]`` where negative values command reverse throttle. This
    keeps every forward-only controller unable to emit reverse by accident.

    Attributes:
        wheel: Steering command in ``[0.0, 100.0]`` (``50.0`` straight, ``< 50`` left, ``> 50`` right).
        speed: Throttle command in ``[0.0, 100.0]``, or ``[-100.0, 100.0]``
            when ``allow_reverse`` is True (negative = reverse).
        frame_index: Associated frame index (``>= 0``).
        timestamp_sec: Associated timestamp in seconds (``>= 0.0``).
        allow_reverse: Opt-in flag permitting a negative (reverse) ``speed``.
    """

    wheel: float
    speed: float
    frame_index: int = 0
    timestamp_sec: float = 0.0
    allow_reverse: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_reverse, bool):
            raise InvalidControlCommandError("allow_reverse must be a bool.")
        object.__setattr__(
            self,
            "wheel",
            _ensure_finite_float(
                self.wheel,
                "wheel",
                InvalidControlCommandError,
                min_value=0.0,
                max_value=100.0,
            ),
        )
        object.__setattr__(
            self,
            "speed",
            _ensure_finite_float(
                self.speed,
                "speed",
                InvalidControlCommandError,
                min_value=-100.0 if self.allow_reverse else 0.0,
                max_value=100.0,
            ),
        )
        object.__setattr__(
            self,
            "frame_index",
            _ensure_non_negative_int(
                self.frame_index, "frame_index", InvalidControlCommandError
            ),
        )
        object.__setattr__(
            self,
            "timestamp_sec",
            _ensure_finite_float(
                self.timestamp_sec,
                "timestamp_sec",
                InvalidControlCommandError,
                min_value=0.0,
            ),
        )

    @classmethod
    def clamped(
        cls,
        wheel: float,
        speed: float,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> ControlCommand:
        """Create a ControlCommand by clamping finite wheel and speed to ``[0.0, 100.0]``."""
        w = _ensure_finite_float(wheel, "wheel", InvalidControlCommandError)
        s = _ensure_finite_float(speed, "speed", InvalidControlCommandError)
        return cls(
            wheel=min(100.0, max(0.0, w)),
            speed=min(100.0, max(0.0, s)),
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )

    @classmethod
    def reverse(
        cls,
        wheel: float,
        speed: float,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> ControlCommand:
        """Create an explicit reverse command with reverse throttle magnitude ``speed``.

        Args:
            wheel: Steering command in ``[0.0, 100.0]``.
            speed: Reverse throttle magnitude in ``(0.0, 100.0]``.
            frame_index: Associated frame index (``>= 0``).
            timestamp_sec: Associated timestamp in seconds (``>= 0.0``).

        Returns:
            A ``ControlCommand`` with ``allow_reverse=True`` and ``speed = -speed``.

        Raises:
            InvalidControlCommandError: If ``speed`` is not in ``(0.0, 100.0]``
                or any other field is invalid.
        """
        magnitude = _ensure_finite_float(
            speed,
            "reverse speed",
            InvalidControlCommandError,
            min_value=0.0,
            max_value=100.0,
        )
        if magnitude <= 0.0:
            raise InvalidControlCommandError(
                f"reverse speed must be > 0.0, got {magnitude}."
            )
        return cls(
            wheel=wheel,
            speed=-magnitude,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            allow_reverse=True,
        )

    @classmethod
    def stop(cls, frame_index: int = 0, timestamp_sec: float = 0.0) -> ControlCommand:
        """Create a neutral emergency-stop command (``wheel=50.0, speed=0.0``)."""
        return cls(
            wheel=50.0,
            speed=0.0,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )

    @property
    def normalized_steering(self) -> float:
        """Normalized steering in ``[-1.0, 1.0]`` where ``0.0`` is straight."""
        return (self.wheel - 50.0) / 50.0

    @property
    def normalized_throttle(self) -> float:
        """Normalized signed throttle in ``[-1.0, 1.0]`` (negative only for reverse)."""
        return self.speed / 100.0

    @property
    def is_reverse(self) -> bool:
        """Return True when this command requests reverse motion (``speed < 0``)."""
        return self.speed < 0.0


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Simulated or estimated kinematic state of the RC vehicle in world coordinates.

    Attributes:
        x: World X position in meters.
        y: World Y position in meters.
        heading_rad: Vehicle yaw angle in radians (``0.0`` along ``+x``, CCW positive).
        velocity_mps: Forward linear speed in meters per second (``>= 0.0``).
        steering_angle_rad: Effective front wheel steering angle in radians.
        timestamp_sec: Simulation clock time in seconds (``>= 0.0``).
        laps_completed: Number of full laps completed (``>= 0``).
        off_track_frames: Cumulative frames spent outside track boundaries (``>= 0``).
        is_on_track: Whether the vehicle center is currently inside the lane.
    """

    x: float
    y: float
    heading_rad: float
    velocity_mps: float
    steering_angle_rad: float = 0.0
    timestamp_sec: float = 0.0
    laps_completed: int = 0
    off_track_frames: int = 0
    is_on_track: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "x", _ensure_finite_float(self.x, "x", SimulationBoundsError)
        )
        object.__setattr__(
            self, "y", _ensure_finite_float(self.y, "y", SimulationBoundsError)
        )
        object.__setattr__(
            self,
            "heading_rad",
            _ensure_finite_float(self.heading_rad, "heading_rad", SimulationBoundsError),
        )
        object.__setattr__(
            self,
            "velocity_mps",
            _ensure_finite_float(
                self.velocity_mps, "velocity_mps", SimulationBoundsError, min_value=0.0
            ),
        )
        object.__setattr__(
            self,
            "steering_angle_rad",
            _ensure_finite_float(
                self.steering_angle_rad, "steering_angle_rad", SimulationBoundsError
            ),
        )
        object.__setattr__(
            self,
            "timestamp_sec",
            _ensure_finite_float(
                self.timestamp_sec, "timestamp_sec", SimulationBoundsError, min_value=0.0
            ),
        )
        object.__setattr__(
            self,
            "laps_completed",
            _ensure_non_negative_int(
                self.laps_completed, "laps_completed", SimulationBoundsError
            ),
        )
        object.__setattr__(
            self,
            "off_track_frames",
            _ensure_non_negative_int(
                self.off_track_frames, "off_track_frames", SimulationBoundsError
            ),
        )
        if not isinstance(self.is_on_track, bool):
            raise SimulationBoundsError("is_on_track must be a bool.")


@dataclass(frozen=True, slots=True)
class RaceMetrics:
    """Aggregated performance and accuracy metrics for an autonomous race or benchmark.

    Attributes:
        total_frames: Total number of processed frames (``>= 0``).
        elapsed_sec: Total run duration in seconds (``>= 0.0``).
        laps_completed: Completed full track laps (``>= 0``).
        off_track_frames: Count of frames where vehicle left the lane (``>= 0``).
        mean_abs_lateral_offset: Mean absolute normalized lateral error (``>= 0.0``).
        max_abs_lateral_offset: Peak absolute normalized lateral error (``>= 0.0``).
        mean_fps: Measured processing throughput in frames per second (``>= 0.0``).
        lap_times_sec: Tuple of individual completed lap durations in seconds.
    """

    total_frames: int = 0
    elapsed_sec: float = 0.0
    laps_completed: int = 0
    off_track_frames: int = 0
    mean_abs_lateral_offset: float = 0.0
    max_abs_lateral_offset: float = 0.0
    mean_fps: float = 0.0
    lap_times_sec: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "total_frames",
            _ensure_non_negative_int(
                self.total_frames, "total_frames", ConfigurationError
            ),
        )
        object.__setattr__(
            self,
            "elapsed_sec",
            _ensure_finite_float(
                self.elapsed_sec, "elapsed_sec", ConfigurationError, min_value=0.0
            ),
        )
        object.__setattr__(
            self,
            "laps_completed",
            _ensure_non_negative_int(
                self.laps_completed, "laps_completed", ConfigurationError
            ),
        )
        object.__setattr__(
            self,
            "off_track_frames",
            _ensure_non_negative_int(
                self.off_track_frames, "off_track_frames", ConfigurationError
            ),
        )
        mean_lat = _ensure_finite_float(
            self.mean_abs_lateral_offset,
            "mean_abs_lateral_offset",
            ConfigurationError,
            min_value=0.0,
        )
        max_lat = _ensure_finite_float(
            self.max_abs_lateral_offset,
            "max_abs_lateral_offset",
            ConfigurationError,
            min_value=0.0,
        )
        if max_lat < mean_lat:
            raise ConfigurationError(
                f"max_abs_lateral_offset ({max_lat}) cannot be less than "
                f"mean_abs_lateral_offset ({mean_lat})."
            )
        object.__setattr__(self, "mean_abs_lateral_offset", mean_lat)
        object.__setattr__(self, "max_abs_lateral_offset", max_lat)
        object.__setattr__(
            self,
            "mean_fps",
            _ensure_finite_float(
                self.mean_fps, "mean_fps", ConfigurationError, min_value=0.0
            ),
        )
        validated_laps = tuple(
            _ensure_finite_float(t, "lap_time", ConfigurationError, min_value=0.0)
            for t in self.lap_times_sec
        )
        object.__setattr__(self, "lap_times_sec", validated_laps)

    @property
    def passed_min_criteria(self) -> bool:
        """Return True if at least 1 lap was completed within 60s with zero off-track frames."""
        return (
            self.laps_completed >= 1
            and self.elapsed_sec <= 60.0
            and self.off_track_frames == 0
        )
