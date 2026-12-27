"""Thread-safe background pipeline lifecycle and telemetry manager."""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
from pathlib import Path
import threading
import time

import numpy as np

from src.control.pid import PIDLaneController
from src.control.pure_pursuit import PurePursuitController
from src.control.recovery import (
    RecoveryState,
    ReverseRecoveryConfig,
    ReverseRecoveryController,
)
from src.core.exceptions import ConfigurationError, MediaIOError, RCControlError
from src.core.interfaces import DrivingController, FrameSource, VehicleActuator
from src.core.models import ControlCommand, FramePacket, LaneGeometry
from src.engine.race_engine import RaceEngine
from src.io.actuators import NullActuator
from src.io.rc_car import TechFPVActuator, TechFPVCarConfig
from src.io.video_source import OpenCVVideoSource, create_live_video_source
from src.sim.fpv_camera import FPVCameraRenderer
from src.sim.presets import (
    LabControlProfile,
    TechFPVSimProfile,
    create_lab_pipeline,
)
from src.sim.simulator import FPVSimulator
from src.sim.track import RaceTrackMap
from src.web.models import (
    ControllerName,
    MAX_BOOST_SPEED_PCT,
    MAX_FORWARD_THROTTLE_LIMIT,
    MAX_MEDIUM_SPEED_PCT,
    MAX_PRE_CORNER_BRAKE_FRAMES,
    MAX_THROTTLE_LIMIT,
    MAX_TRIM_LIMIT,
    MIN_BOOST_SPEED_PCT,
    MIN_FORWARD_THROTTLE_LIMIT,
    MIN_MEDIUM_SPEED_PCT,
    MIN_THROTTLE_LIMIT,
    MIN_TRIM_LIMIT,
    RecordingItem,
    SessionConfig,
    SessionState,
    SessionStatus,
    VALID_CONTROLLERS,
    validate_int_bounds,
)
from src.web.pipeline_adapters import (
    ArmableActuator,
    ArmableController,
    LiveSwitchableController,
    LiveTelemetryRenderer,
    ToggleableRecorder,
    encode_jpeg,
)

LiveSourceFactory = Callable[[SessionConfig], FrameSource]
LiveActuatorFactory = Callable[[SessionConfig], VehicleActuator]

_SIM_FRAME_SIZE: tuple[int, int] = (320, 240)
_LIVE_FRAME_SIZE: tuple[int, int] = (640, 360)
_LIVE_MAX_FRAME_AGE_MS: float = 150.0
_WHEELBASE_M: float = 0.044
_MAX_STEERING_DEG: float = 19.0
_LOGGER = logging.getLogger(__name__)


def _default_live_source_factory(config: SessionConfig) -> FrameSource:
    """Open the live RTSP/UDP camera stream at 640x360 with 150 ms stale-frame skip."""
    return create_live_video_source(
        config.rtsp_url,
        target_size=_LIVE_FRAME_SIZE,
        fallback_fps=25.0,
        max_frame_age_sec=_LIVE_MAX_FRAME_AGE_MS / 1000.0,
        prefer_ffmpeg_pipe=True,
    )


def _build_rc_config(config: SessionConfig) -> TechFPVCarConfig:
    """Build a ``TechFPVCarConfig`` from web UI session settings."""
    return TechFPVCarConfig(
        car_ip=config.car_ip,
        control_port=config.control_port,
        rtsp_url=config.rtsp_url,
        steering_center=128 + config.trim,
        throttle_min_forward=config.throttle_min_forward,
        throttle_max_forward=config.max_throttle,
    )


def _default_live_actuator_factory(config: SessionConfig) -> VehicleActuator:
    """Create the UDP heartbeat actuator for the Tech FPV RC car."""
    return TechFPVActuator(_build_rc_config(config))


class PipelineManager:
    """Manages a single background ``RaceEngine`` worker and live web telemetry."""

    def __init__(
        self,
        *,
        outputs_root: Path | str = Path("outputs"),
        live_source_factory: LiveSourceFactory | None = None,
        live_actuator_factory: LiveActuatorFactory | None = None,
    ) -> None:
        """Initialize the manager with safe ``outputs/`` root and optional factories."""
        self._outputs_root: Path = Path(outputs_root).resolve()
        self._outputs_root.mkdir(parents=True, exist_ok=True)
        self._live_source_factory: LiveSourceFactory = (
            live_source_factory
            if live_source_factory is not None
            else _default_live_source_factory
        )
        self._live_actuator_factory: LiveActuatorFactory = (
            live_actuator_factory
            if live_actuator_factory is not None
            else _default_live_actuator_factory
        )

        self._lock: threading.Lock = threading.Lock()
        self._frame_cond: threading.Condition = threading.Condition(self._lock)
        self._stop_event: threading.Event = threading.Event()
        self._worker: threading.Thread | None = None

        self._config: SessionConfig = SessionConfig()
        self._state: SessionState = "IDLE"
        self._motors_armed: bool = False
        self._drive_started_mono: float | None = None
        self._drive_elapsed_sec: float = 0.0
        self._error_message: str | None = None
        self._stop_reason: str = ""
        self._recording_dir: str | None = None

        self._fps: float = 0.0
        self._loop_ms: float = 0.0
        self._frame_age_ms: float = 0.0
        self._frame_index: int = 0
        self._last_frame_index: int | None = None
        self._last_frame_wall: float | None = None
        self._dropped_frames: int = 0
        self._lateral_offset: float = 0.0
        self._confidence: float = 0.0
        self._wheel: float = 50.0
        self._speed: float = 0.0
        self._off_track_frames: int = 0
        self._laps_completed: int = 0
        self._recovery_state: str = RecoveryState.TRACKING.value
        self._recovery_pulses: int = 0
        self._zone_total_frames: int = 0
        self._zone_boost_frames: int = 0
        self._zone_medium_frames: int = 0
        self._zone_base_frames: int = 0
        self._zone_full_lock_frames: int = 0

        self._frame_seq: int = 0
        self._latest_overlay: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_seq: int = -1
        self._active_base_renderer: object | None = None
        self._active_detector: object | None = None
        self._active_engine: RaceEngine | None = None

        self._active_controller: LiveSwitchableController | None = None
        self._active_pid_controller: PIDLaneController | None = None
        self._active_recovery: ReverseRecoveryController | None = None
        self._active_armable_controller: ArmableController | None = None
        self._active_armable_actuator: ArmableActuator | None = None
        self._active_actuator: VehicleActuator | None = None
        self._active_recorder: ToggleableRecorder | None = None
        self._active_simulator: FPVSimulator | None = None

    @property
    def outputs_root(self) -> Path:
        """Resolved root directory for recorded outputs."""
        return self._outputs_root

    def get_status(self) -> SessionStatus:
        """Return an immutable snapshot of the current session state and telemetry."""
        with self._lock:
            frame_age_ms = (
                self._frame_age_ms
                if self._frame_age_ms > 0.0
                else (
                    max(0.0, (time.monotonic() - self._last_frame_wall) * 1000.0)
                    if self._last_frame_wall is not None and self._state in ("RUNNING", "PREVIEW")
                    else 0.0
                )
            )
            drive_elapsed = (
                max(0.0, time.monotonic() - self._drive_started_mono)
                if self._drive_started_mono is not None and self._state == "RUNNING"
                else self._drive_elapsed_sec
            )
            z_total = max(1, self._zone_total_frames)
            z_scale = 100.0 / float(z_total) if self._zone_total_frames > 0 else 0.0
            return SessionStatus(
                state=self._state,
                motors_armed=self._motors_armed,
                mode=self._config.mode,
                track=self._config.track,
                video_path=self._config.video_path,
                controller=self._config.controller,
                max_throttle=self._config.max_throttle,
                throttle_min_forward=self._config.throttle_min_forward,
                trim=self._config.trim,
                record=self._config.record,
                reverse_recovery=self._config.reverse_recovery,
                recovery_state=self._recovery_state,
                recovery_pulses=self._recovery_pulses,
                fps=self._fps,
                loop_ms=self._loop_ms,
                frame_index=self._frame_index,
                frame_age_ms=frame_age_ms,
                dropped_frames=self._dropped_frames,
                lateral_offset=self._lateral_offset,
                confidence=self._confidence,
                wheel=self._wheel,
                speed=self._speed,
                off_track_frames=self._off_track_frames,
                laps_completed=self._laps_completed,
                error_message=self._error_message,
                stop_reason=self._stop_reason,
                recording_dir=self._recording_dir,
                drive_elapsed_sec=drive_elapsed,
                max_drive_duration_sec=self._config.max_drive_duration_sec,
                speed_profile_enabled=self._config.speed_profile_enabled,
                straight_boost_speed=self._config.straight_boost_speed,
                medium_cruise_speed=self._config.medium_cruise_speed,
                pre_corner_brake_frames=self._config.pre_corner_brake_frames,
                zone_boost_pct=self._zone_boost_frames * z_scale,
                zone_medium_pct=self._zone_medium_frames * z_scale,
                zone_base_pct=self._zone_base_frames * z_scale,
                zone_full_lock_pct=self._zone_full_lock_frames * z_scale,
            )

    def _encode_latest_jpeg_unlocked(self, seq: int, overlay: np.ndarray | None) -> bytes | None:
        """Lazily encode the latest overlay to JPEG outside the control loop."""
        if overlay is None:
            return None
        jpeg = encode_jpeg(overlay)
        with self._lock:
            if self._frame_seq == seq and jpeg is not None:
                self._latest_jpeg = jpeg
                self._latest_jpeg_seq = seq
        return jpeg

    def get_latest_jpeg(self) -> tuple[int, bytes | None]:
        """Return ``(sequence_number, jpeg_bytes)`` for the latest rendered frame."""
        with self._lock:
            seq = self._frame_seq
            if self._latest_jpeg is not None and self._latest_jpeg_seq == seq:
                return (seq, self._latest_jpeg)
            overlay = self._latest_overlay
        return (seq, self._encode_latest_jpeg_unlocked(seq, overlay))

    def wait_for_frame(self, last_seq: int, timeout: float = 0.5) -> tuple[int, bytes | None]:
        """Wait up to ``timeout`` seconds for a newer JPEG frame than ``last_seq``."""
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            seq = self._frame_seq
            if self._latest_jpeg is not None and self._latest_jpeg_seq == seq:
                return (seq, self._latest_jpeg)
            overlay = self._latest_overlay
        return (seq, self._encode_latest_jpeg_unlocked(seq, overlay))

    def start(self, config: SessionConfig) -> SessionStatus:
        """Stop any previous session and start a new background pipeline run."""
        if not isinstance(config, SessionConfig):
            raise ConfigurationError("config must be a SessionConfig.")

        resolved_video: str = config.video_path
        if config.mode == "video":
            resolved_video = str(self._resolve_input_video(config.video_path))
            config = SessionConfig(
                mode=config.mode,
                track=config.track,
                video_path=resolved_video,
                controller=config.controller,
                max_throttle=config.max_throttle,
                throttle_min_forward=config.throttle_min_forward,
                trim=config.trim,
                record=config.record,
                reverse_recovery=config.reverse_recovery,
                car_ip=config.car_ip,
                control_port=config.control_port,
                rtsp_url=config.rtsp_url,
                pace_realtime=config.pace_realtime,
                start_in_preview=config.start_in_preview,
                max_drive_duration_sec=config.max_drive_duration_sec,
                speed_profile_enabled=config.speed_profile_enabled,
                straight_boost_speed=config.straight_boost_speed,
                medium_cruise_speed=config.medium_cruise_speed,
                pre_corner_brake_frames=config.pre_corner_brake_frames,
            )

        self.stop()

        initial_state: SessionState = "PREVIEW" if config.start_in_preview else "RUNNING"
        with self._lock:
            self._config = config
            self._state = initial_state
            self._motors_armed = not config.start_in_preview
            self._drive_started_mono = None if config.start_in_preview else time.monotonic()
            self._drive_elapsed_sec = 0.0
            self._error_message = None
            self._stop_reason = ""
            self._recording_dir = None
            self._fps = 0.0
            self._loop_ms = 0.0
            self._frame_age_ms = 0.0
            self._frame_index = 0
            self._last_frame_index = None
            self._last_frame_wall = None
            self._dropped_frames = 0
            self._lateral_offset = 0.0
            self._confidence = 0.0
            self._wheel = 50.0
            self._speed = 0.0
            self._off_track_frames = 0
            self._laps_completed = 0
            self._recovery_state = RecoveryState.TRACKING.value
            self._recovery_pulses = 0
            self._zone_total_frames = 0
            self._zone_boost_frames = 0
            self._zone_medium_frames = 0
            self._zone_base_frames = 0
            self._zone_full_lock_frames = 0
            self._stop_event.clear()

            worker = threading.Thread(
                target=self._worker_loop,
                args=(config,),
                name="web-pipeline-worker",
                daemon=True,
            )
            self._worker = worker
            worker.start()

        return self.get_status()

    def drive(self) -> SessionStatus:
        """Transition an active Preview session to Driving without reopening the stream.

        Resets controller and reverse-recovery state cleanly, arms the motors,
        and starts recording if ``record`` is enabled.
        """
        with self._lock:
            if self._state == "RUNNING":
                return self.get_status()
            if self._state != "PREVIEW":
                raise ConfigurationError(
                    f"Cannot switch to drive mode from state {self._state!r}."
                )
            self._state = "RUNNING"
            self._motors_armed = True
            self._drive_started_mono = time.monotonic()
            self._drive_elapsed_sec = 0.0
            self._recovery_state = RecoveryState.TRACKING.value
            self._recovery_pulses = 0
            self._zone_total_frames = 0
            self._zone_boost_frames = 0
            self._zone_medium_frames = 0
            self._zone_base_frames = 0
            self._zone_full_lock_frames = 0
            armable_ctrl = self._active_armable_controller
            armable_act = self._active_armable_actuator
            active_rec = self._active_recorder
            should_record = self._config.record

        if armable_ctrl is not None:
            armable_ctrl.arm()
        if armable_act is not None:
            armable_act.arm()
        if active_rec is not None and should_record:
            active_rec.set_enabled(True)

        return self.get_status()

    def pause(self) -> SessionStatus:
        """Return an active Driving session to Preview/Standby without closing the stream.

        Immediately locks motors to neutral STOP, resets controller/recovery state,
        and pauses recording.
        """
        with self._lock:
            if self._state == "PREVIEW":
                return self.get_status()
            if self._state != "RUNNING":
                raise ConfigurationError(
                    f"Cannot switch to preview mode from state {self._state!r}."
                )
            self._state = "PREVIEW"
            self._motors_armed = False
            if self._drive_started_mono is not None:
                self._drive_elapsed_sec = max(
                    0.0, time.monotonic() - self._drive_started_mono
                )
            self._drive_started_mono = None
            self._speed = 0.0
            self._wheel = 50.0
            self._recovery_state = RecoveryState.TRACKING.value
            self._recovery_pulses = 0
            self._zone_total_frames = 0
            self._zone_boost_frames = 0
            self._zone_medium_frames = 0
            self._zone_base_frames = 0
            self._zone_full_lock_frames = 0
            armable_ctrl = self._active_armable_controller
            armable_act = self._active_armable_actuator
            active_rec = self._active_recorder

        if armable_act is not None:
            armable_act.disarm()
        if armable_ctrl is not None:
            armable_ctrl.disarm()
        if active_rec is not None:
            active_rec.set_enabled(False)

        return self.get_status()

    def stop(self) -> SessionStatus:
        """Signal the active worker to stop cleanly and wait for shutdown."""
        with self._lock:
            worker = self._worker
            should_log_stop = self._state in ("RUNNING", "PREVIEW")
            if should_log_stop and not self._stop_reason:
                self._stop_reason = "user_stop"
            stop_reason = self._stop_reason
            self._stop_event.set()
            actuator = self._active_actuator

        if actuator is not None:
            try:
                actuator.emergency_stop()
            except Exception:
                pass

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=3.0)

        with self._lock:
            if self._state in ("RUNNING", "PREVIEW"):
                self._state = "STOPPED"
            self._motors_armed = False
            self._worker = None

        if should_log_stop and stop_reason:
            _LOGGER.warning("Session stopped: %s", stop_reason)
        return self.get_status()

    def estop(self) -> SessionStatus:
        """Immediately command neutral stop (128) on the actuator and halt the run."""
        with self._lock:
            if self._state in ("RUNNING", "PREVIEW"):
                self._stop_reason = "estop"
            self._motors_armed = False
            actuator = self._active_actuator
            self._stop_event.set()

        if actuator is not None:
            try:
                actuator.emergency_stop()
            except Exception:
                pass

        return self.stop()

    def update_config(
        self,
        *,
        controller: ControllerName | None = None,
        max_throttle: int | None = None,
        throttle_min_forward: int | None = None,
        trim: int | None = None,
        record: bool | None = None,
        reverse_recovery: bool | None = None,
        speed_profile_enabled: bool | None = None,
        straight_boost_speed: int | None = None,
        medium_cruise_speed: int | None = None,
        pre_corner_brake_frames: int | None = None,
    ) -> SessionStatus:
        """Apply live tuning updates without restarting the active pipeline."""
        with self._lock:
            cfg = self._config
            new_controller = cfg.controller if controller is None else controller
            if new_controller not in VALID_CONTROLLERS:
                raise ConfigurationError(
                    f"controller must be one of {VALID_CONTROLLERS}, got {new_controller!r}."
                )
            new_max_throttle = (
                cfg.max_throttle
                if max_throttle is None
                else validate_int_bounds(
                    max_throttle,
                    "max_throttle",
                    min_value=MIN_THROTTLE_LIMIT,
                    max_value=MAX_THROTTLE_LIMIT,
                )
            )
            new_throttle_min_forward = (
                cfg.throttle_min_forward
                if throttle_min_forward is None
                else validate_int_bounds(
                    throttle_min_forward,
                    "throttle_min_forward",
                    min_value=MIN_FORWARD_THROTTLE_LIMIT,
                    max_value=MAX_FORWARD_THROTTLE_LIMIT,
                )
            )
            new_trim = (
                cfg.trim
                if trim is None
                else validate_int_bounds(
                    trim,
                    "trim",
                    min_value=MIN_TRIM_LIMIT,
                    max_value=MAX_TRIM_LIMIT,
                )
            )
            if record is not None and not isinstance(record, bool):
                raise ConfigurationError("record must be a bool.")
            new_record = cfg.record if record is None else record
            if reverse_recovery is not None and not isinstance(reverse_recovery, bool):
                raise ConfigurationError("reverse_recovery must be a bool.")
            new_reverse_recovery = (
                cfg.reverse_recovery if reverse_recovery is None else reverse_recovery
            )
            if speed_profile_enabled is not None and not isinstance(speed_profile_enabled, bool):
                raise ConfigurationError("speed_profile_enabled must be a bool.")
            new_speed_profile_enabled = (
                cfg.speed_profile_enabled
                if speed_profile_enabled is None
                else speed_profile_enabled
            )
            new_straight_boost_speed = (
                cfg.straight_boost_speed
                if straight_boost_speed is None
                else validate_int_bounds(
                    straight_boost_speed,
                    "straight_boost_speed",
                    min_value=MIN_BOOST_SPEED_PCT,
                    max_value=MAX_BOOST_SPEED_PCT,
                )
            )
            new_medium_cruise_speed = (
                cfg.medium_cruise_speed
                if medium_cruise_speed is None
                else validate_int_bounds(
                    medium_cruise_speed,
                    "medium_cruise_speed",
                    min_value=MIN_MEDIUM_SPEED_PCT,
                    max_value=MAX_MEDIUM_SPEED_PCT,
                )
            )
            new_pre_corner_brake_frames = (
                cfg.pre_corner_brake_frames
                if pre_corner_brake_frames is None
                else validate_int_bounds(
                    pre_corner_brake_frames,
                    "pre_corner_brake_frames",
                    min_value=0,
                    max_value=MAX_PRE_CORNER_BRAKE_FRAMES,
                )
            )

            updated = SessionConfig(
                mode=cfg.mode,
                track=cfg.track,
                video_path=cfg.video_path,
                controller=new_controller,
                max_throttle=new_max_throttle,
                throttle_min_forward=new_throttle_min_forward,
                trim=new_trim,
                record=new_record,
                reverse_recovery=new_reverse_recovery,
                car_ip=cfg.car_ip,
                control_port=cfg.control_port,
                rtsp_url=cfg.rtsp_url,
                pace_realtime=cfg.pace_realtime,
                start_in_preview=cfg.start_in_preview,
                max_drive_duration_sec=cfg.max_drive_duration_sec,
                speed_profile_enabled=new_speed_profile_enabled,
                straight_boost_speed=new_straight_boost_speed,
                medium_cruise_speed=new_medium_cruise_speed,
                pre_corner_brake_frames=new_pre_corner_brake_frames,
            )
            self._config = updated
            armed_now = self._motors_armed
            active_ctrl = self._active_controller
            active_pid = self._active_pid_controller
            active_recovery = self._active_recovery
            active_act = self._active_actuator
            active_rec = self._active_recorder

        if active_ctrl is not None and controller is not None:
            active_ctrl.set_active(new_controller)
        if active_pid is not None and (
            speed_profile_enabled is not None
            or straight_boost_speed is not None
            or medium_cruise_speed is not None
            or pre_corner_brake_frames is not None
        ):
            active_pid.configure_speed_profile(
                enabled=speed_profile_enabled,
                straight_boost_speed=(
                    float(new_straight_boost_speed)
                    if straight_boost_speed is not None
                    else None
                ),
                medium_cruise_speed=(
                    float(new_medium_cruise_speed)
                    if medium_cruise_speed is not None
                    else None
                ),
                pre_corner_brake_frames=pre_corner_brake_frames,
            )
        if active_recovery is not None and reverse_recovery is not None:
            active_recovery.set_enabled(new_reverse_recovery)
        if active_act is not None and (
            max_throttle is not None
            or throttle_min_forward is not None
            or trim is not None
        ):
            if isinstance(active_act, TechFPVActuator):
                active_act.update_config(_build_rc_config(updated))
            else:
                update_fn = getattr(active_act, "update_config", None)
                if callable(update_fn):
                    update_fn(_build_rc_config(updated))
        if active_rec is not None and record is not None:
            active_rec.set_enabled(new_record and armed_now)

        return self.get_status()

    def list_recordings(self) -> list[RecordingItem]:
        """List all recorded MP4 clips inside ``outputs/`` sorted newest first."""
        if not self._outputs_root.exists():
            return []
        items: list[RecordingItem] = []
        for path in self._outputs_root.rglob("*.mp4"):
            if not path.is_file():
                continue
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(self._outputs_root):
                    continue
                stat = resolved.stat()
                rel = resolved.relative_to(self._outputs_root)
            except OSError:
                continue
            rel_posix = rel.as_posix()
            run_id = rel.parts[1] if len(rel.parts) >= 2 and rel.parts[0] == "runs" else rel.parent.as_posix()
            items.append(
                RecordingItem(
                    run_id=run_id,
                    filename=resolved.name,
                    rel_path=rel_posix,
                    url=f"/outputs/{rel_posix}",
                    size_bytes=stat.st_size,
                    modified_ts=stat.st_mtime,
                )
            )
        items.sort(key=lambda item: item.modified_ts, reverse=True)
        return items

    def resolve_output_video(self, rel_path: str) -> Path:
        """Validate and resolve a relative MP4 path strictly inside ``outputs/``."""
        if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
            raise ConfigurationError("Invalid recording path.")
        candidate = Path(rel_path.strip())
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ConfigurationError("Path traversal outside outputs/ is not allowed.")
        resolved = (self._outputs_root / candidate).resolve()
        if not resolved.is_relative_to(self._outputs_root):
            raise ConfigurationError("Path traversal outside outputs/ is not allowed.")
        if resolved.suffix.lower() != ".mp4" or not resolved.is_file():
            raise MediaIOError(f"Recording not found: {rel_path}")
        return resolved

    def shutdown(self) -> None:
        """Stop any running session and ensure the RC car is safely stopped."""
        self.estop()

    def _resolve_input_video(self, raw_path: str) -> Path:
        """Resolve an existing local video file path for replay mode."""
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            raise ConfigurationError("video_path must be a non-empty file path.")
        candidate = Path(raw_path.strip())
        if not candidate.is_absolute():
            # Allow relative paths like "runs/..." inside outputs/ as well as repo-relative paths.
            in_outputs = (self._outputs_root / candidate).resolve()
            if in_outputs.is_relative_to(self._outputs_root) and in_outputs.is_file():
                return in_outputs
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise MediaIOError(f"Video file not found: {raw_path}")
        return resolved

    def _worker_loop(self, config: SessionConfig) -> None:
        """Build and execute the Sense-Plan-Act pipeline with guaranteed cleanup."""
        source: FrameSource | None = None
        actuator: VehicleActuator | None = None
        recorder: ToggleableRecorder | None = None
        simulator: FPVSimulator | None = None

        try:
            profile = (
                LabControlProfile.for_web_sim()
                if config.mode == "sim"
                else LabControlProfile()
            )
            if config.mode == "sim":
                track = RaceTrackMap(track_preset=config.track, distractors=True)
                camera = FPVCameraRenderer.from_tech_fpv(
                    track,
                    profile=TechFPVSimProfile(),
                    frame_size=_SIM_FRAME_SIZE,
                )
                _, detector, pid_ctrl, base_renderer, kinematics = create_lab_pipeline(
                    frame_size=_SIM_FRAME_SIZE,
                    profile=profile,
                )
                simulator = FPVSimulator(
                    track=track,
                    camera=camera,
                    kinematics=kinematics,
                    fps=TechFPVSimProfile().fps,
                    max_sim_sec=3600.0,
                )
                source = simulator
                actuator = simulator
            elif config.mode == "video":
                source = OpenCVVideoSource(config.video_path, fallback_fps=20.0)
                _, detector, pid_ctrl, base_renderer, _ = create_lab_pipeline(
                    frame_size=source.frame_size,
                    profile=profile,
                )
                actuator = NullActuator()
            else:
                source = self._live_source_factory(config)
                _, detector, pid_ctrl, base_renderer, _ = create_lab_pipeline(
                    frame_size=source.frame_size,
                    profile=profile,
                    use_blackhat_dark_filter=True,
                )
                actuator = self._live_actuator_factory(config)

            pure_pursuit = PurePursuitController(
                image_width=float(profile.bev_size[0]),
                image_height=float(profile.bev_size[1]),
                meters_per_pixel=profile.lane_width_m / profile.bev_lane_width_px,
                wheelbase_m=_WHEELBASE_M,
                max_steering_rad=(
                    profile.max_steering_rad
                    if config.mode == "sim"
                    else math.radians(_MAX_STEERING_DEG)
                ),
                lookahead_ratio=0.55 if config.mode == "live" else profile.lookahead_ratio,
                min_speed=profile.min_speed,
                max_speed=profile.max_speed,
                curvature_speed_gain=0.35,
            )
            pid_ctrl.configure_speed_profile(
                enabled=config.speed_profile_enabled,
                straight_boost_speed=float(config.straight_boost_speed),
                medium_cruise_speed=float(config.medium_cruise_speed),
                pre_corner_brake_frames=config.pre_corner_brake_frames,
            )
            switchable = LiveSwitchableController(
                pid_controller=pid_ctrl,
                pure_pursuit_controller=pure_pursuit,
                initial=config.controller,
            )
            recovery: ReverseRecoveryController | None = (
                ReverseRecoveryController(
                    switchable,
                    config=ReverseRecoveryConfig.live_gentle(),
                    enabled=config.reverse_recovery,
                )
                if config.mode == "live"
                else None
            )
            active_engine_controller: DrivingController = (
                recovery if recovery is not None else switchable
            )
            pace_sec = (
                1.0 / source.fps
                if config.pace_realtime and config.mode in ("sim", "video")
                else 0.0
            )
            renderer = LiveTelemetryRenderer(
                base_renderer,
                on_frame=self._on_frame,
                pace_interval_sec=pace_sec,
                stop_event=self._stop_event,
                is_preview=self._is_preview_active,
            )

            with self._lock:
                armed_now = self._motors_armed
                armable_controller = ArmableController(
                    active_engine_controller,
                    armed=armed_now,
                )
                armable_actuator = ArmableActuator(
                    actuator,
                    armed=armed_now,
                )
                recorder = ToggleableRecorder(
                    fps=source.fps,
                    frame_size=source.frame_size,
                    outputs_root=self._outputs_root,
                    enabled=(self._config.record and armed_now),
                    async_write=(config.mode == "live"),
                    on_dir_change=self._on_recording_dir_change,
                )
                self._active_controller = switchable
                self._active_pid_controller = pid_ctrl
                self._active_recovery = recovery
                self._active_armable_controller = armable_controller
                self._active_armable_actuator = armable_actuator
                self._active_actuator = armable_actuator
                self._active_recorder = recorder
                self._active_simulator = simulator
                self._active_base_renderer = base_renderer
                self._active_detector = detector

            def _stop_or_timeout() -> bool:
                if self._stop_event.is_set():
                    return True
                with self._lock:
                    limit = self._config.max_drive_duration_sec
                    started = self._drive_started_mono
                    running = self._state == "RUNNING" and self._motors_armed
                    if running and limit is not None and started is not None:
                        elapsed = time.monotonic() - started
                        if elapsed >= limit:
                            self._drive_elapsed_sec = elapsed
                            if not self._stop_reason:
                                self._stop_reason = (
                                    "time_limit_60s"
                                    if math.isclose(limit, 60.0, abs_tol=1e-3)
                                    else f"time_limit_{limit:.1f}s"
                                )
                            self._stop_event.set()
                            return True
                return False

            engine = RaceEngine(
                source=source,
                detector=detector,
                controller=armable_controller,
                actuator=armable_actuator,
                renderer=renderer,
                recorder=recorder,
                live_frame_timeout_sec=0.75,
                max_frame_age_ms=_LIVE_MAX_FRAME_AGE_MS if config.mode == "live" else None,
                stop_condition=_stop_or_timeout,
                close_source=True,
                close_actuator=True,
            )
            with self._lock:
                self._active_engine = engine
            engine.run(reset_source=config.mode != "live")

            with self._lock:
                if self._state in ("RUNNING", "PREVIEW"):
                    if not self._stop_event.is_set():
                        if (
                            config.mode == "live"
                            and bool(getattr(source, "is_live", False))
                            and not bool(getattr(source, "stream_finished", True))
                        ):
                            self._stop_reason = "stale_timeout"
                        else:
                            self._stop_reason = "stream_eof"
                        completed_reason = self._stop_reason
                    else:
                        completed_reason = ""
                    self._state = "STOPPED"
                    self._motors_armed = False
                else:
                    completed_reason = ""
            if completed_reason:
                _LOGGER.warning("Session stopped: %s", completed_reason)
        except RCControlError as exc:
            with self._lock:
                self._state = "ERROR"
                self._motors_armed = False
                self._error_message = str(exc)
                self._stop_reason = f"error: {exc}"
            _LOGGER.error("Session stopped: %s", self._stop_reason)
        except Exception as exc:
            with self._lock:
                self._state = "ERROR"
                self._motors_armed = False
                self._error_message = f"{type(exc).__name__}: {exc}"
                self._stop_reason = f"error: {type(exc).__name__}: {exc}"
            _LOGGER.exception("Session stopped: %s", self._stop_reason)
        finally:
            if recorder is not None:
                try:
                    recorder.finalize()
                except Exception:
                    pass
            if actuator is not None:
                try:
                    actuator.emergency_stop()
                except Exception:
                    pass
                try:
                    actuator.close()
                except Exception:
                    pass
            if source is not None and source is not actuator:
                try:
                    source.close()
                except Exception:
                    pass
            with self._lock:
                self._active_controller = None
                self._active_pid_controller = None
                self._active_recovery = None
                self._active_armable_controller = None
                self._active_armable_actuator = None
                self._active_actuator = None
                self._active_recorder = None
                self._active_simulator = None
                self._active_base_renderer = None
                self._active_detector = None
                self._active_engine = None

    def _is_preview_active(self) -> bool:
        with self._lock:
            return self._state == "PREVIEW"

    def _on_recording_dir_change(self, path_str: str | None) -> None:
        with self._lock:
            self._recording_dir = path_str

    def _on_frame(
        self,
        overlay: np.ndarray,
        frame: FramePacket,
        lane: LaneGeometry | None,
        command: ControlCommand,
    ) -> None:
        """Publish the latest annotated overlay (lazy JPEG) and update live telemetry."""
        now = time.monotonic()
        with self._frame_cond:
            if self._last_frame_wall is not None:
                dt = max(1e-6, now - self._last_frame_wall)
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps <= 0.0 else (0.8 * self._fps + 0.2 * inst_fps)
                inst_loop_ms = dt * 1000.0
                self._loop_ms = (
                    inst_loop_ms
                    if self._loop_ms <= 0.0
                    else (0.8 * self._loop_ms + 0.2 * inst_loop_ms)
                )
            if self._active_engine is not None and self._active_engine.last_control_latency_ms > 0.0:
                self._frame_age_ms = self._active_engine.last_control_latency_ms
            elif frame.capture_monotonic_sec is not None:
                self._frame_age_ms = max(0.0, (now - frame.capture_monotonic_sec) * 1000.0)
            if self._last_frame_index is not None and frame.frame_index > self._last_frame_index + 1:
                self._dropped_frames += frame.frame_index - self._last_frame_index - 1

            self._last_frame_index = frame.frame_index
            self._last_frame_wall = now
            self._frame_index = frame.frame_index
            if lane is not None:
                self._lateral_offset = lane.lateral_offset
                self._confidence = lane.confidence
            self._wheel = command.wheel
            self._speed = command.speed
            if self._state == "RUNNING" and self._motors_armed:
                self._zone_total_frames += 1
                if command.wheel <= 2.0 or command.wheel >= 98.0:
                    self._zone_full_lock_frames += 1
                pid_zone = (
                    self._active_pid_controller.last_speed_zone
                    if (
                        self._active_pid_controller is not None
                        and self._config.speed_profile_enabled
                        and self._config.controller == "pid"
                        and command.speed >= 0.0
                    )
                    else "off"
                )
                if pid_zone == "boost":
                    self._zone_boost_frames += 1
                elif pid_zone == "medium":
                    self._zone_medium_frames += 1
                elif pid_zone == "base":
                    self._zone_base_frames += 1
                elif command.speed >= 30.0:
                    self._zone_boost_frames += 1
                elif command.speed > 16.0:
                    self._zone_medium_frames += 1
                elif command.speed >= 0.0:
                    self._zone_base_frames += 1
            if self._active_recovery is not None:
                self._recovery_state = self._active_recovery.state.value
                self._recovery_pulses = self._active_recovery.pulses_used
            if self._active_simulator is not None:
                sim_state = self._active_simulator.state
                self._off_track_frames = sim_state.off_track_frames
                self._laps_completed = sim_state.laps_completed

            calibrated = False
            if self._config.mode == "live" and self._active_detector is not None:
                cal_fn = getattr(self._active_detector, "calibrate_surface_from_frame", None)
                if self._state == "PREVIEW" and callable(cal_fn):
                    calibrated = bool(cal_fn(frame))
                else:
                    calibrated = bool(
                        getattr(self._active_detector, "is_surface_calibrated", False)
                    )

            set_metrics = getattr(self._active_base_renderer, "set_live_metrics", None)
            if callable(set_metrics) and self._config.mode == "live":
                drive_elapsed_now = (
                    max(0.0, now - self._drive_started_mono)
                    if self._drive_started_mono is not None and self._state == "RUNNING"
                    else None
                )
                set_metrics(
                    loop_ms=self._loop_ms,
                    age_ms=self._frame_age_ms,
                    fps=self._fps,
                    calibrated=calibrated,
                    drive_elapsed_sec=drive_elapsed_now,
                    drive_limit_sec=self._config.max_drive_duration_sec,
                )

            self._latest_overlay = overlay
            self._latest_jpeg = None
            self._frame_seq += 1
            self._frame_cond.notify_all()
