"""Validated immutable configuration and status models for the web UI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.core.exceptions import ConfigurationError

RunMode = Literal["sim", "video", "live"]
TrackName = Literal["lab_pink", "lab_white_1", "lab_white_2"]
ControllerName = Literal["pid", "pure_pursuit"]
SessionState = Literal["IDLE", "PREVIEW", "RUNNING", "STOPPED", "ERROR"]

VALID_MODES: tuple[RunMode, ...] = ("sim", "video", "live")
VALID_TRACKS: tuple[TrackName, ...] = ("lab_pink", "lab_white_1", "lab_white_2")
VALID_CONTROLLERS: tuple[ControllerName, ...] = ("pid", "pure_pursuit")

MIN_THROTTLE_LIMIT: int = 135
MAX_THROTTLE_LIMIT: int = 220
DEFAULT_MAX_THROTTLE: int = 160

MIN_FORWARD_THROTTLE_LIMIT: int = 128
MAX_FORWARD_THROTTLE_LIMIT: int = 190
DEFAULT_THROTTLE_MIN_FORWARD: int = 146

MIN_TRIM_LIMIT: int = -40
MAX_TRIM_LIMIT: int = 40
DEFAULT_TRIM: int = -16

DEFAULT_CAR_IP: str = "172.16.11.1"
DEFAULT_CONTROL_PORT: int = 23458
DEFAULT_RTSP_URL: str = "rtsp://172.16.11.1/live/ch00_1"


def validate_int_bounds(value: int, name: str, *, min_value: int, max_value: int) -> int:
    """Validate an integer parameter within inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < min_value or value > max_value:
        raise ConfigurationError(
            f"{name} must be in [{min_value}, {max_value}], got {value}."
        )
    return value


@dataclass(frozen=True, slots=True)
class SessionConfig:
    """Validated configuration for starting or running a pipeline session."""

    mode: RunMode = "sim"
    track: TrackName = "lab_pink"
    video_path: str = ""
    controller: ControllerName = "pid"
    max_throttle: int = DEFAULT_MAX_THROTTLE
    throttle_min_forward: int = DEFAULT_THROTTLE_MIN_FORWARD
    trim: int = DEFAULT_TRIM
    record: bool = False
    reverse_recovery: bool = True
    car_ip: str = DEFAULT_CAR_IP
    control_port: int = DEFAULT_CONTROL_PORT
    rtsp_url: str = DEFAULT_RTSP_URL
    pace_realtime: bool = True
    start_in_preview: bool = False
    max_drive_duration_sec: float | None = 60.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ConfigurationError(
                f"mode must be one of {VALID_MODES}, got {self.mode!r}."
            )
        if self.track not in VALID_TRACKS:
            raise ConfigurationError(
                f"track must be one of {VALID_TRACKS}, got {self.track!r}."
            )
        if self.controller not in VALID_CONTROLLERS:
            raise ConfigurationError(
                f"controller must be one of {VALID_CONTROLLERS}, got {self.controller!r}."
            )
        if not isinstance(self.video_path, str):
            raise ConfigurationError("video_path must be a string.")
        if self.mode == "video" and not self.video_path.strip():
            raise ConfigurationError("video_path is required when mode is 'video'.")

        validate_int_bounds(
            self.max_throttle,
            "max_throttle",
            min_value=MIN_THROTTLE_LIMIT,
            max_value=MAX_THROTTLE_LIMIT,
        )
        validate_int_bounds(
            self.throttle_min_forward,
            "throttle_min_forward",
            min_value=MIN_FORWARD_THROTTLE_LIMIT,
            max_value=MAX_FORWARD_THROTTLE_LIMIT,
        )
        if self.throttle_min_forward > self.max_throttle:
            raise ConfigurationError(
                "throttle_min_forward must be <= max_throttle."
            )
        validate_int_bounds(
            self.trim,
            "trim",
            min_value=MIN_TRIM_LIMIT,
            max_value=MAX_TRIM_LIMIT,
        )
        if not isinstance(self.record, bool):
            raise ConfigurationError("record must be a bool.")
        if not isinstance(self.reverse_recovery, bool):
            raise ConfigurationError("reverse_recovery must be a bool.")
        if not isinstance(self.car_ip, str) or not self.car_ip.strip():
            raise ConfigurationError("car_ip must be a non-empty string.")
        validate_int_bounds(self.control_port, "control_port", min_value=1, max_value=65535)
        if not isinstance(self.rtsp_url, str) or not self.rtsp_url.strip():
            raise ConfigurationError("rtsp_url must be a non-empty string.")
        if not isinstance(self.pace_realtime, bool):
            raise ConfigurationError("pace_realtime must be a bool.")
        if not isinstance(self.start_in_preview, bool):
            raise ConfigurationError("start_in_preview must be a bool.")
        if self.max_drive_duration_sec is not None:
            if (
                isinstance(self.max_drive_duration_sec, bool)
                or not isinstance(self.max_drive_duration_sec, (int, float))
                or float(self.max_drive_duration_sec) <= 0.0
            ):
                raise ConfigurationError(
                    "max_drive_duration_sec must be > 0.0 or None, "
                    f"got {self.max_drive_duration_sec}."
                )
            object.__setattr__(
                self, "max_drive_duration_sec", float(self.max_drive_duration_sec)
            )


@dataclass(frozen=True, slots=True)
class SessionStatus:
    """Immutable telemetry and lifecycle snapshot exposed via ``/api/status``."""

    state: SessionState = "IDLE"
    motors_armed: bool = False
    mode: RunMode = "sim"
    track: TrackName = "lab_pink"
    video_path: str = ""
    controller: ControllerName = "pid"
    max_throttle: int = DEFAULT_MAX_THROTTLE
    throttle_min_forward: int = DEFAULT_THROTTLE_MIN_FORWARD
    trim: int = DEFAULT_TRIM
    record: bool = False
    reverse_recovery: bool = True
    recovery_state: str = "TRACKING"
    recovery_pulses: int = 0
    fps: float = 0.0
    loop_ms: float = 0.0
    frame_index: int = 0
    frame_age_ms: float = 0.0
    dropped_frames: int = 0
    lateral_offset: float = 0.0
    confidence: float = 0.0
    wheel: float = 50.0
    speed: float = 0.0
    off_track_frames: int = 0
    laps_completed: int = 0
    error_message: str | None = None
    stop_reason: str = ""
    recording_dir: str | None = None
    drive_elapsed_sec: float = 0.0
    max_drive_duration_sec: float | None = 60.0

    def to_dict(self) -> dict[str, str | int | float | bool | None]:
        """Serialize status into a JSON-compatible dictionary."""
        return {
            "state": self.state,
            "motors_armed": self.motors_armed,
            "mode": self.mode,
            "track": self.track,
            "video_path": self.video_path,
            "controller": self.controller,
            "max_throttle": self.max_throttle,
            "throttle_min_forward": self.throttle_min_forward,
            "trim": self.trim,
            "record": self.record,
            "reverse_recovery": self.reverse_recovery,
            "recovery_state": self.recovery_state,
            "recovery_pulses": self.recovery_pulses,
            "fps": round(self.fps, 2),
            "loop_ms": round(self.loop_ms, 2),
            "frame_index": self.frame_index,
            "frame_age_ms": round(self.frame_age_ms, 1),
            "dropped_frames": self.dropped_frames,
            "lateral_offset": round(self.lateral_offset, 4),
            "confidence": round(self.confidence, 3),
            "wheel": round(self.wheel, 2),
            "speed": round(self.speed, 2),
            "off_track_frames": self.off_track_frames,
            "laps_completed": self.laps_completed,
            "error_message": self.error_message,
            "stop_reason": self.stop_reason,
            "recording_dir": self.recording_dir,
            "drive_elapsed_sec": round(self.drive_elapsed_sec, 2),
            "max_drive_duration_sec": self.max_drive_duration_sec,
        }


@dataclass(frozen=True, slots=True)
class RecordingItem:
    """Metadata for a recorded MP4 clip stored safely under ``outputs/``."""

    run_id: str
    filename: str
    rel_path: str
    url: str
    size_bytes: int
    modified_ts: float

    def to_dict(self) -> dict[str, str | int | float]:
        """Serialize recording metadata into a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "filename": self.filename,
            "rel_path": self.rel_path,
            "url": self.url,
            "size_bytes": self.size_bytes,
            "modified_ts": self.modified_ts,
        }
