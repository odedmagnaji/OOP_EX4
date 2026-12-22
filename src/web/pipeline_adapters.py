"""OOP pipeline adapters for live controller swapping, streaming, and recording."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError
from src.core.interfaces import DrivingController, FrameRenderer, TelemetrySink
from src.core.models import ControlCommand, FramePacket, LaneGeometry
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
    ) -> None:
        """Wrap ``inner`` renderer to publish overlay frames and throttle playback if requested."""
        if not isinstance(inner, FrameRenderer):
            raise ConfigurationError("inner must implement FrameRenderer.")
        self._inner: FrameRenderer = inner
        self._on_frame: FrameCallback = on_frame
        self._pace_interval_sec: float = max(0.0, float(pace_interval_sec))
        self._stop_event: threading.Event | None = stop_event
        self._last_render_time: float | None = None

    def render(
        self,
        frame: FramePacket,
        lane: LaneGeometry | None,
        command: ControlCommand,
    ) -> np.ndarray:
        """Render overlay image, publish it via ``on_frame``, and apply optional pacing."""
        overlay = self._inner.render(frame, lane, command)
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


class ToggleableRecorder(TelemetrySink):
    """Thread-safe ``TelemetrySink`` that starts/stops ``RaceSessionRecorder`` live."""

    def __init__(
        self,
        *,
        fps: float,
        frame_size: tuple[int, int],
        outputs_root: Path,
        enabled: bool = False,
        on_dir_change: Callable[[str | None], None] | None = None,
    ) -> None:
        """Configure lazy/toggleable session recording inside ``outputs_root``."""
        self._fps: float = float(fps)
        self._frame_size: tuple[int, int] = frame_size
        self._outputs_root: Path = outputs_root
        self._enabled: bool = bool(enabled)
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
