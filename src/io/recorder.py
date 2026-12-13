"""Synchronized multi-file recorder for original video, overlay video, and CSV telemetry."""

from __future__ import annotations

import csv
from datetime import datetime
import math
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np

from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
    InvalidFrameError,
    MediaIOError,
)
from src.core.interfaces import TelemetrySink
from src.core.models import ControlCommand, FramePacket


class RaceSessionRecorder(TelemetrySink):
    """Records synchronized ``original.mp4``, ``overlay.mp4``, and ``telemetry.csv``.

    All three artifacts are written inside a dedicated run directory at the
    exact ``fps`` and ``frame_size`` of the source. CSV headers strictly follow
    ``time,frame,wheel,speed`` with ``newline=""`` for Windows compatibility.
    """

    CSV_HEADERS: tuple[str, str, str, str] = ("time", "frame", "wheel", "speed")

    def __init__(
        self,
        *,
        fps: float,
        frame_size: tuple[int, int],
        output_dir: str | Path | None = None,
        run_id: str | None = None,
        fourcc: str = "mp4v",
    ) -> None:
        """Create the run directory and open synchronized video and CSV writers."""
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(float(fps))
            or float(fps) <= 0.0
        ):
            raise ConfigurationError(f"fps must be finite and > 0, got {fps}.")
        if (
            len(frame_size) != 2
            or isinstance(frame_size[0], bool)
            or isinstance(frame_size[1], bool)
            or not isinstance(frame_size[0], int)
            or not isinstance(frame_size[1], int)
            or frame_size[0] <= 0
            or frame_size[1] <= 0
        ):
            raise ConfigurationError(
                f"frame_size must be a positive (width, height) tuple, got {frame_size}."
            )
        if not isinstance(fourcc, str) or len(fourcc) != 4:
            raise ConfigurationError(
                f"fourcc must be a 4-character codec string, got {fourcc!r}."
            )

        self._fps = float(fps)
        self._frame_size = (frame_size[0], frame_size[1])
        self._recorded_frames = 0
        self._finalized = False

        if output_dir is not None:
            self._run_dir = Path(output_dir)
        else:
            effective_id = (
                run_id.strip()
                if isinstance(run_id, str) and run_id.strip()
                else datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
            )
            self._run_dir = Path("outputs") / "runs" / effective_id

        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._original_path = self._run_dir / "original.mp4"
        self._overlay_path = self._run_dir / "overlay.mp4"
        self._csv_path = self._run_dir / "telemetry.csv"

        codec = cv2.VideoWriter_fourcc(*fourcc)
        self._original_writer: cv2.VideoWriter | None = None
        self._overlay_writer: cv2.VideoWriter | None = None
        self._csv_file: TextIO | None = None
        self._csv_writer: csv.writer[str] | None = None

        try:
            orig_writer = cv2.VideoWriter(
                str(self._original_path), codec, self._fps, self._frame_size
            )
            if not orig_writer.isOpened():
                orig_writer.release()
                raise MediaIOError(
                    f"Failed to open VideoWriter for {self._original_path} with codec {fourcc!r}."
                )
            self._original_writer = orig_writer

            ovl_writer = cv2.VideoWriter(
                str(self._overlay_path), codec, self._fps, self._frame_size
            )
            if not ovl_writer.isOpened():
                ovl_writer.release()
                raise MediaIOError(
                    f"Failed to open VideoWriter for {self._overlay_path} with codec {fourcc!r}."
                )
            self._overlay_writer = ovl_writer

            self._csv_file = self._csv_path.open("w", encoding="utf-8", newline="")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(self.CSV_HEADERS)
        except Exception:
            self.finalize()
            raise

    @property
    def run_dir(self) -> Path:
        """Directory containing the three synchronized output files."""
        return self._run_dir

    @property
    def original_video_path(self) -> Path:
        """Path to ``original.mp4``."""
        return self._original_path

    @property
    def overlay_video_path(self) -> Path:
        """Path to ``overlay.mp4``."""
        return self._overlay_path

    @property
    def telemetry_csv_path(self) -> Path:
        """Path to ``telemetry.csv``."""
        return self._csv_path

    @property
    def recorded_frames(self) -> int:
        """Number of synchronized frames written so far."""
        return self._recorded_frames

    @property
    def fps(self) -> float:
        """Configured output video frame rate in frames per second."""
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """Configured output video frame size ``(width, height)``."""
        return self._frame_size

    def record_frame(
        self,
        original_frame: FramePacket,
        overlay_frame: np.ndarray,
        command: ControlCommand,
    ) -> None:
        """Write one synchronized original frame, overlay frame, and CSV row."""
        if self._finalized:
            raise MediaIOError("Cannot record_frame after RaceSessionRecorder.finalize().")
        if not isinstance(original_frame, FramePacket):
            raise InvalidFrameError(
                f"original_frame must be a FramePacket, got {type(original_frame).__name__}."
            )
        if not isinstance(command, ControlCommand):
            raise InvalidControlCommandError(
                f"command must be a ControlCommand, got {type(command).__name__}."
            )
        if (
            not isinstance(overlay_frame, np.ndarray)
            or overlay_frame.ndim != 3
            or overlay_frame.shape[2] != 3
            or overlay_frame.dtype != np.uint8
        ):
            raise InvalidFrameError(
                "overlay_frame must be a (H, W, 3) uint8 numpy.ndarray."
            )

        expected_w, expected_h = self._frame_size
        if (original_frame.width, original_frame.height) != (expected_w, expected_h):
            raise InvalidFrameError(
                f"original_frame size {(original_frame.width, original_frame.height)} "
                f"does not match recorder frame_size {self._frame_size}."
            )
        if (overlay_frame.shape[1], overlay_frame.shape[0]) != (expected_w, expected_h):
            raise InvalidFrameError(
                f"overlay_frame size {(overlay_frame.shape[1], overlay_frame.shape[0])} "
                f"does not match recorder frame_size {self._frame_size}."
            )

        assert self._original_writer is not None
        assert self._overlay_writer is not None
        assert self._csv_writer is not None

        self._original_writer.write(original_frame.image)
        self._overlay_writer.write(overlay_frame)
        self._csv_writer.writerow(
            [
                f"{command.timestamp_sec:.6f}",
                command.frame_index,
                f"{command.wheel:.4f}",
                f"{command.speed:.4f}",
            ]
        )
        self._recorded_frames += 1

    def finalize(self) -> None:
        """Flush CSV buffers and close all video and CSV handles idempotently."""
        if self._finalized:
            return
        self._finalized = True

        if self._original_writer is not None:
            self._original_writer.release()
            self._original_writer = None
        if self._overlay_writer is not None:
            self._overlay_writer.release()
            self._overlay_writer = None
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
