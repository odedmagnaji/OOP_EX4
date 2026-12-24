"""OOP pipeline adapters for live controller swapping, streaming, and recording."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError
from src.core.interfaces import (
    DrivingController,
    FrameRenderer,
    TelemetrySink,
    VehicleActuator,
)
from src.core.models import ControlCommand, FramePacket, LaneGeometry
from src.io.rc_car import TechFPVActuator, TechFPVCarConfig
from src.io.recorder import RaceSessionRecorder
from src.web.models import ControllerName, VALID_CONTROLLERS


class LiveSwitchableController(DrivingController):
    """Thread-safe ``DrivingController`` allowing hot-swapping between PID and Pure Pursuit."""

    def __init__(
        self,
        *,
        pid_controller: DrivingController,
        pure_pursuit_controller: DrivingController,
        initial: ControllerName = "pid",
    ) -> None:
        """Initialize with both controller instances and an initial selection."""
        if not isinstance(pid_controller, DrivingController):
            raise ConfigurationError("pid_controller must implement DrivingController.")
        if not isinstance(pure_pursuit_controller, DrivingController):
            raise ConfigurationError(
                "pure_pursuit_controller must implement DrivingController."
            )
        if initial not in VALID_CONTROLLERS:
            raise ConfigurationError(
                f"initial controller must be one of {VALID_CONTROLLERS}, got {initial!r}."
            )
        self._controllers: dict[ControllerName, DrivingController] = {
            "pid": pid_controller,
            "pure_pursuit": pure_pursuit_controller,
        }
        self._active: ControllerName = initial
        self._lock: threading.Lock = threading.Lock()

    @property
    def active_name(self) -> ControllerName:
        """Return the currently active controller name."""
        with self._lock:
            return self._active

    def set_active(self, name: ControllerName) -> None:
        """Hot-swap the active controller and reset it cleanly if changed."""
        if name not in VALID_CONTROLLERS:
            raise ConfigurationError(
                f"controller must be one of {VALID_CONTROLLERS}, got {name!r}."
            )
        with self._lock:
            if name != self._active:
                self._active = name
                self._controllers[name].reset()

    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        """Delegate command computation to the currently selected controller."""
        with self._lock:
            return self._controllers[self._active].compute_command(
                lane, frame_index, timestamp_sec
            )

    def reset(self) -> None:
        """Reset both controllers so switching starts from a clean state."""
        with self._lock:
            for controller in self._controllers.values():
                controller.reset()


class ArmableController(DrivingController):
    """Thread-safe ``DrivingController`` gate that holds neutral STOP while disarmed."""

    def __init__(
        self,
        inner: DrivingController,
        *,
        armed: bool = True,
    ) -> None:
        """Wrap ``inner`` controller with an arm/disarm standby gate."""
        if not isinstance(inner, DrivingController):
            raise ConfigurationError("inner must implement DrivingController.")
        if not isinstance(armed, bool):
            raise ConfigurationError("armed must be a bool.")
        self._inner: DrivingController = inner
        self._armed: bool = armed
        self._lock: threading.Lock = threading.Lock()

    @property
    def armed(self) -> bool:
        """Return whether the controller is armed to produce driving commands."""
        with self._lock:
            return self._armed

    def arm(self) -> None:
        """Reset inner controller state cleanly and allow driving commands."""
        with self._lock:
            if not self._armed:
                self._inner.reset()
                self._armed = True

    def disarm(self) -> None:
        """Lock controller to neutral STOP and reset inner state cleanly."""
        with self._lock:
            self._armed = False
            self._inner.reset()

    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        """Return neutral STOP while disarmed, else delegate to ``inner``."""
        with self._lock:
            if not self._armed:
                return ControlCommand.stop(
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                )
            return self._inner.compute_command(lane, frame_index, timestamp_sec)

    def reset(self) -> None:
        """Reset the wrapped controller."""
        with self._lock:
            self._inner.reset()


class ArmableActuator(VehicleActuator):
    """Defense-in-depth ``VehicleActuator`` wrapper that strictly sends STOP while disarmed."""

    def __init__(
        self,
        inner: VehicleActuator,
        *,
        armed: bool = True,
    ) -> None:
        """Wrap ``inner`` actuator with a thread-safe motor lock."""
        if not isinstance(inner, VehicleActuator):
            raise ConfigurationError("inner must implement VehicleActuator.")
        if not isinstance(armed, bool):
            raise ConfigurationError("armed must be a bool.")
        self._inner: VehicleActuator = inner
        self._armed: bool = armed
        self._lock: threading.Lock = threading.Lock()

    @property
    def armed(self) -> bool:
        """Return whether motors are armed to receive non-stop commands."""
        with self._lock:
            return self._armed

    def arm(self) -> None:
        """Allow driving commands to pass through to the wrapped actuator."""
        with self._lock:
            self._armed = True

    def disarm(self) -> None:
        """Lock motors to STOP and immediately transmit a neutral stop command."""
        with self._lock:
            self._armed = False
        try:
            self._inner.apply_command(ControlCommand.stop())
        except Exception:
            pass

    def apply_command(self, command: ControlCommand) -> None:
        """Forward ``command`` when armed, or strictly enforce neutral STOP when disarmed."""
        with self._lock:
            safe_command = (
                command
                if self._armed
                else ControlCommand.stop(
                    frame_index=command.frame_index,
                    timestamp_sec=command.timestamp_sec,
                )
            )
        self._inner.apply_command(safe_command)

    def emergency_stop(self) -> None:
        """Disarm and immediately trigger ``emergency_stop()`` on the inner actuator."""
        with self._lock:
            self._armed = False
        self._inner.emergency_stop()

    def update_config(self, config: TechFPVCarConfig) -> None:
        """Forward live RC configuration updates to the wrapped actuator if supported."""
        if isinstance(self._inner, TechFPVActuator):
            self._inner.update_config(config)
        else:
            update_fn = getattr(self._inner, "update_config", None)
            if callable(update_fn):
                update_fn(config)

    def close(self) -> None:
        """Disarm and close the wrapped actuator."""
        with self._lock:
            self._armed = False
        self._inner.close()


FrameCallback = Callable[[np.ndarray, FramePacket, LaneGeometry | None, ControlCommand], None]


class LiveTelemetryRenderer(FrameRenderer):
    """``FrameRenderer`` wrapper that forwards annotated frames and optional pacing."""

    def __init__(
        self,
        inner: FrameRenderer,
        *,
        on_frame: FrameCallback,
        pace_interval_sec: float = 0.0,
        stop_event: threading.Event | None = None,
        is_preview: Callable[[], bool] | None = None,
    ) -> None:
        """Wrap ``inner`` renderer to publish overlay frames and throttle playback if requested."""
        if not isinstance(inner, FrameRenderer):
            raise ConfigurationError("inner must implement FrameRenderer.")
        self._inner: FrameRenderer = inner
        self._on_frame: FrameCallback = on_frame
        self._pace_interval_sec: float = max(0.0, float(pace_interval_sec))
        self._stop_event: threading.Event | None = stop_event
        self._is_preview: Callable[[], bool] | None = is_preview
        self._last_render_time: float | None = None

    def render(
        self,
        frame: FramePacket,
        lane: LaneGeometry | None,
        command: ControlCommand,
    ) -> np.ndarray:
        """Render overlay image, publish it via ``on_frame``, and apply optional pacing."""
        overlay = self._inner.render(frame, lane, command)
        if self._is_preview is not None and self._is_preview():
            self._draw_preview_badge(overlay)
        self._on_frame(overlay, frame, lane, command)
        if self._pace_interval_sec > 0.0:
            now = time.perf_counter()
            if self._last_render_time is not None:
                remaining = self._pace_interval_sec - (now - self._last_render_time)
                if remaining > 0.0:
                    if self._stop_event is not None:
                        self._stop_event.wait(remaining)
                    else:
                        time.sleep(remaining)
            self._last_render_time = time.perf_counter()
        return overlay

    @staticmethod
    def _draw_preview_badge(canvas: np.ndarray) -> None:
        """Draw a high-contrast ``PREVIEW (MOTORS LOCKED)`` badge at bottom-left."""
        h, w = canvas.shape[:2]
        label = "PREVIEW (MOTORS LOCKED)"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55 if w >= 480 else 0.45
        thickness = 2 if w >= 480 else 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
        pad_x, pad_y = 10, 6
        box_w = min(w - 12, text_w + 2 * pad_x)
        box_h = min(h - 12, text_h + baseline + 2 * pad_y)
        if box_w <= 20 or box_h <= 14:
            return
        x1 = 6
        y2 = h - 6
        y1 = max(6, y2 - box_h)
        x2 = min(w - 6, x1 + box_w)
        roi = canvas[y1:y2, x1:x2]
        backdrop = np.full_like(roi, (18, 28, 48))
        cv2.addWeighted(roi, 0.35, backdrop, 0.65, 0.0, dst=roi)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 180, 255), thickness=2)
        cv2.putText(
            canvas,
            label,
            (x1 + pad_x, y2 - pad_y - baseline + 2),
            font,
            scale,
            (0, 215, 255),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )


class ToggleableRecorder(TelemetrySink):
    """Thread-safe ``TelemetrySink`` that starts/stops ``RaceSessionRecorder`` live."""

    def __init__(
        self,
        *,
        fps: float,
        frame_size: tuple[int, int],
        outputs_root: Path,
        enabled: bool = False,
        async_write: bool = False,
        on_dir_change: Callable[[str | None], None] | None = None,
    ) -> None:
        """Configure lazy/toggleable session recording inside ``outputs_root``."""
        self._fps: float = float(fps)
        self._frame_size: tuple[int, int] = frame_size
        self._outputs_root: Path = outputs_root
        self._enabled: bool = bool(enabled)
        self._async_write: bool = bool(async_write)
        self._on_dir_change: Callable[[str | None], None] | None = on_dir_change
        self._lock: threading.Lock = threading.Lock()
        self._inner: RaceSessionRecorder | None = None

    @property
    def enabled(self) -> bool:
        """Return whether recording is currently enabled."""
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable recording; disabling finalizes any open recorder."""
        if not isinstance(enabled, bool):
            raise ConfigurationError("enabled must be a bool.")
        with self._lock:
            self._enabled = enabled
            if not enabled and self._inner is not None:
                self._finalize_locked()

    def record_frame(
        self,
        original_frame: FramePacket,
        overlay_frame: np.ndarray,
        command: ControlCommand,
    ) -> None:
        """Record a frame when enabled, lazily opening a run directory if needed."""
        with self._lock:
            if not self._enabled:
                if self._inner is not None:
                    self._finalize_locked()
                return
            if self._inner is None:
                run_id = time.strftime("run_%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
                run_dir = self._outputs_root / "runs" / run_id
                self._inner = RaceSessionRecorder(
                    fps=self._fps,
                    frame_size=self._frame_size,
                    output_dir=run_dir,
                    async_write=self._async_write,
                )
                if self._on_dir_change is not None:
                    self._on_dir_change(str(run_dir))
            self._inner.record_frame(original_frame, overlay_frame, command)

    def finalize(self) -> None:
        """Flush and close any active ``RaceSessionRecorder`` idempotently."""
        with self._lock:
            self._finalize_locked()

    def _finalize_locked(self) -> None:
        if self._inner is not None:
            try:
                self._inner.finalize()
            finally:
                self._inner = None
                if self._on_dir_change is not None:
                    self._on_dir_change(None)


def encode_jpeg(image: np.ndarray, quality: int = 80) -> bytes | None:
    """Encode a BGR uint8 frame to JPEG bytes for MJPEG streaming."""
    ok, buf = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        return None
    return buf.tobytes()
