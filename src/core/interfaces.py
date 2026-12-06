"""Abstract Base Class interfaces defining the Sense-Plan-Act pipeline contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

import numpy as np

from src.core.models import ControlCommand, FramePacket, LaneGeometry


class FrameSource(ABC):
    """Abstract provider of sequential FPV frames (video file, camera, or simulator)."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal frame rate in frames per second."""

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int]:
        """Frame dimensions as ``(width, height)`` in pixels."""

    @abstractmethod
    def read_frame(self) -> FramePacket | None:
        """Read and return the next FramePacket, or None when the stream ends."""

    @abstractmethod
    def reset(self) -> None:
        """Reset the frame source back to the start of the stream/episode."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying media handles or camera resources."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class LaneDetector(ABC):
    """Abstract detector that extracts lane centerline geometry from an FPV frame."""

    @abstractmethod
    def detect(self, frame: FramePacket) -> LaneGeometry:
        """Process ``frame`` and return the detected ``LaneGeometry``."""


class DrivingController(ABC):
    """Abstract controller mapping lane geometry to steering and throttle commands."""

    @abstractmethod
    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        """Compute a bounded ``ControlCommand`` for the current lane observation."""

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal controller state (e.g., PID integral/derivative memory)."""


class VehicleActuator(ABC):
    """Abstract actuator dispatching control commands to a simulated or physical RC car."""

    @abstractmethod
    def apply_command(self, command: ControlCommand) -> None:
        """Send steering and speed commands to the target vehicle."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately halt forward motion and center steering."""

    @abstractmethod
    def close(self) -> None:
        """Disconnect and release actuator hardware or transport resources."""

    def __enter__(self) -> VehicleActuator:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class FrameRenderer(ABC):
    """Abstract renderer producing diagnostic HUD overlays without mutating input frames."""

    @abstractmethod
    def render(
        self,
        frame: FramePacket,
        lane: LaneGeometry | None,
        command: ControlCommand,
    ) -> np.ndarray:
        """Return a new BGR uint8 image annotated with lane overlay and HUD telemetry."""


class TelemetrySink(ABC):
    """Abstract recorder persisting original frames, overlay frames, and CSV commands."""

    @abstractmethod
    def record_frame(
        self,
        original_frame: FramePacket,
        overlay_frame: np.ndarray,
        command: ControlCommand,
    ) -> None:
        """Record one synchronized frame and control command sample."""

    @abstractmethod
    def finalize(self) -> None:
        """Flush buffers and close all output video and CSV files."""

    def __enter__(self) -> TelemetrySink:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.finalize()
