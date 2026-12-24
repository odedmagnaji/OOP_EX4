"""Synchronized multi-file recorder for original video, overlay video, and CSV telemetry."""

from __future__ import annotations

import csv
from datetime import datetime
import math
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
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
    _verified_fourccs: set[str] = set()

    def __init__(
        self,
        *,
        fps: float,
        frame_size: tuple[int, int],
        output_dir: str | Path | None = None,
        run_id: str | None = None,
        fourcc: str = "avc1",
        async_write: bool = False,
        max_queue_size: int = 8,
    ) -> None:
        """Create the run directory and open synchronized video and CSV writers.

        Args:
            async_write: When True, offload video/CSV encoding to a bounded
                non-blocking background thread that drops frames when full
                rather than stalling the control loop.
            max_queue_size: Maximum queued frames when ``async_write=True``.
        """
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(float(fps))
            or float(fps) <= 0.0
        ):
            raise ConfigurationError(f"fps must be finite and > 0, got {fps}.")
        if (
            not isinstance(frame_size, tuple)
            or len(frame_size) != 2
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
        if not isinstance(fourcc, str) or len(fourcc) != 4 or not fourcc.isascii():
            raise ConfigurationError(
                f"fourcc must be a 4-character codec string, got {fourcc!r}."
            )
        if not isinstance(async_write, bool):
            raise ConfigurationError("async_write must be a bool.")
        if (
            isinstance(max_queue_size, bool)
            or not isinstance(max_queue_size, int)
            or max_queue_size < 1
        ):
            raise ConfigurationError(
                f"max_queue_size must be an int >= 1, got {max_queue_size}."
            )

        self._fps: float = float(fps)
        self._frame_size: tuple[int, int] = (frame_size[0], frame_size[1])
        self._async_write: bool = async_write
        self._max_queue_size: int = max_queue_size
        self._recorded_frames: int = 0
        self._dropped_frames: int = 0
        self._finalized: bool = False
        self._last_frame_index: int | None = None
        self._last_timestamp_sec: float | None = None
        self._state_lock: threading.Lock = threading.Lock()
        self._write_queue: queue.Queue[
            tuple[np.ndarray, np.ndarray, float, int, float, float] | None
        ] | None = None
        self._writer_thread: threading.Thread | None = None
        self._writer_error: BaseException | None = None

        if output_dir is not None:
            self._run_dir: Path = Path(output_dir)
        else:
            effective_id = (
                run_id.strip()
                if isinstance(run_id, str) and run_id.strip()
                else datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
            )
            self._run_dir = Path("outputs") / "runs" / effective_id

        try:
            self._run_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise MediaIOError(f"Failed to create recording directory {self._run_dir}.") from exc
        self._original_path: Path = self._run_dir / "original.mp4"
        self._overlay_path: Path = self._run_dir / "overlay.mp4"
        self._csv_path: Path = self._run_dir / "telemetry.csv"
        self._requested_fourcc: str = fourcc
        self._fourcc: str = fourcc

        self._original_writer: cv2.VideoWriter | None = None
        self._overlay_writer: cv2.VideoWriter | None = None
        self._csv_file: TextIO | None = None
        self._csv_writer: csv.writer[str] | None = None

        try:
            if self._async_write:
                # Defer codec probing and VideoWriter creation to the background
                # thread so enabling recording on Drive never stalls the control loop.
                self._write_queue = queue.Queue(maxsize=self._max_queue_size)
                self._writer_thread = threading.Thread(
                    target=self._writer_loop,
                    name="race-session-recorder-writer",
                    daemon=True,
                )
                self._writer_thread.start()
            else:
                self._open_writers()
        except BaseException as exc:
            try:
                self.finalize()
            except Exception as cleanup_error:
                exc.add_note(f"Recorder cleanup also failed: {cleanup_error}")
            if isinstance(exc, MediaIOError):
                raise
            if isinstance(exc, Exception):
                raise MediaIOError(
                    f"Failed to initialize recording in {self._run_dir}."
                ) from exc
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
        with self._state_lock:
            return self._recorded_frames

    @property
    def dropped_frames(self) -> int:
        """Number of frames dropped when ``async_write`` queue was full."""
        with self._state_lock:
            return self._dropped_frames

    @property
    def async_write(self) -> bool:
        """Return True when video/CSV writing is offloaded to a background thread."""
        return self._async_write

    @property
    def fps(self) -> float:
        """Configured output video frame rate in frames per second."""
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """Configured output video frame size ``(width, height)``."""
        return self._frame_size

    @property
    def fourcc(self) -> str:
        """Verified video codec tag selected for the MP4 outputs."""
        return self._fourcc

    @property
    def is_finalized(self) -> bool:
        """Return True after all output handles have been closed."""
        return self._finalized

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
        if command.frame_index != original_frame.frame_index:
            raise InvalidControlCommandError(
                f"command frame_index {command.frame_index} does not match "
                f"original frame_index {original_frame.frame_index}."
            )
        if not math.isclose(
            command.timestamp_sec,
            original_frame.timestamp_sec,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise InvalidControlCommandError(
                "command timestamp_sec does not match original frame timestamp_sec."
            )
        if (
            self._last_frame_index is not None
            and original_frame.frame_index <= self._last_frame_index
        ):
            raise InvalidFrameError(
                "original_frame.frame_index must be strictly increasing; "
                f"got {original_frame.frame_index} after {self._last_frame_index}."
            )
        if (
            self._last_timestamp_sec is not None
            and original_frame.timestamp_sec < self._last_timestamp_sec
        ):
            raise InvalidFrameError(
                "original_frame timestamps must be non-decreasing."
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

        if self._async_write and self._write_queue is not None:
            with self._state_lock:
                writer_error = self._writer_error
            if writer_error is not None:
                raise MediaIOError(
                    f"Background recorder failed: {writer_error}"
                ) from writer_error
            payload = (
                original_frame.image.copy(),
                overlay_frame.copy(),
                original_frame.timestamp_sec,
                original_frame.frame_index,
                command.wheel,
                command.speed,
            )
            try:
                self._write_queue.put_nowait(payload)
            except queue.Full:
                with self._state_lock:
                    self._dropped_frames += 1
            self._last_frame_index = original_frame.frame_index
            self._last_timestamp_sec = original_frame.timestamp_sec
            return

        if (
            self._original_writer is None
            or self._overlay_writer is None
            or self._csv_writer is None
        ):
            raise MediaIOError("Recording output handles are not open.")

        self._write_frame_sync(
            original_frame.image,
            overlay_frame,
            original_frame.timestamp_sec,
            original_frame.frame_index,
            command.wheel,
            command.speed,
        )
        self._last_frame_index = original_frame.frame_index
        self._last_timestamp_sec = original_frame.timestamp_sec

    def _write_frame_sync(
        self,
        original_image: np.ndarray,
        overlay_image: np.ndarray,
        timestamp_sec: float,
        frame_index: int,
        wheel: float,
        speed: float,
    ) -> None:
        if (
            self._original_writer is None
            or self._overlay_writer is None
            or self._csv_writer is None
        ):
            raise MediaIOError("Recording output handles are not open.")
        try:
            if (
                not self._original_writer.isOpened()
                or not self._overlay_writer.isOpened()
            ):
                raise MediaIOError(
                    "A video writer failed before recording the next frame."
                )
            self._original_writer.write(original_image)
            self._overlay_writer.write(overlay_image)
            self._csv_writer.writerow(
                [
                    repr(timestamp_sec),
                    frame_index,
                    repr(wheel),
                    repr(speed),
                ]
            )
        except MediaIOError:
            raise
        except Exception as exc:
            raise MediaIOError(
                f"Failed to write synchronized frame {frame_index}."
            ) from exc
        with self._state_lock:
            self._recorded_frames += 1

    def _open_writers(self) -> None:
        """Probe codec and open synchronized original/overlay VideoWriters and CSV."""
        selected = self._select_verified_fourcc(self._requested_fourcc)
        self._fourcc = selected
        codec = cv2.VideoWriter_fourcc(*selected)
        original_writer = cv2.VideoWriter(
            str(self._original_path), codec, self._fps, self._frame_size
        )
        self._original_writer = original_writer
        if not original_writer.isOpened():
            raise MediaIOError(
                f"Failed to open VideoWriter for {self._original_path} with "
                f"codec {selected!r}."
            )

        overlay_writer = cv2.VideoWriter(
            str(self._overlay_path), codec, self._fps, self._frame_size
        )
        self._overlay_writer = overlay_writer
        if not overlay_writer.isOpened():
            raise MediaIOError(
                f"Failed to open VideoWriter for {self._overlay_path} with "
                f"codec {selected!r}."
            )

        self._csv_file = self._csv_path.open("w", encoding="utf-8", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(self.CSV_HEADERS)

    def _writer_loop(self) -> None:
        """Open writers lazily on the worker thread, then drain queued frames."""
        assert self._write_queue is not None
        try:
            self._open_writers()
        except BaseException as exc:
            with self._state_lock:
                if self._writer_error is None:
                    self._writer_error = exc
            return
        while True:
            item = self._write_queue.get()
            if item is None:
                return
            try:
                self._write_frame_sync(*item)
            except BaseException as exc:
                with self._state_lock:
                    if self._writer_error is None:
                        self._writer_error = exc
                return

    def finalize(self) -> None:
        """Flush CSV buffers and close all video and CSV handles idempotently."""
        if self._finalized:
            return
        self._finalized = True

        errors: list[BaseException] = []
        if self._writer_thread is not None and self._write_queue is not None:
            if self._writer_thread.is_alive():
                try:
                    self._write_queue.put(None, timeout=2.0)
                except queue.Full:
                    pass
                self._writer_thread.join(timeout=10.0)
            self._writer_thread = None
            with self._state_lock:
                if self._writer_error is not None:
                    errors.append(self._writer_error)
        if self._original_writer is not None:
            try:
                self._original_writer.release()
            except BaseException as exc:
                errors.append(exc)
            finally:
                self._original_writer = None
        if self._overlay_writer is not None:
            try:
                self._overlay_writer.release()
            except BaseException as exc:
                errors.append(exc)
            finally:
                self._overlay_writer = None
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
            except BaseException as exc:
                errors.append(exc)
            try:
                self._csv_file.close()
            except BaseException as exc:
                errors.append(exc)
            finally:
                self._csv_file = None
                self._csv_writer = None

        if self._recorded_frames > 0:
            for path in (self._original_path, self._overlay_path):
                try:
                    self._apply_faststart(path)
                    self._verify_video(path)
                except BaseException as exc:
                    errors.append(exc)

        if errors:
            details = "; ".join(str(error) for error in errors)
            error = MediaIOError(f"Failed to finalize synchronized recording: {details}")
            raise error from errors[0]

    def _select_verified_fourcc(self, preferred: str) -> str:
        """Select a codec only after encoding and decoding a representative MP4."""
        if not isinstance(preferred, str) or len(preferred) != 4 or not preferred.isascii():
            raise ConfigurationError(
                f"fourcc must be a 4-character codec string, got {preferred!r}."
            )
        candidates = tuple(dict.fromkeys((preferred, "avc1", "H264", "mp4v")))
        for candidate in candidates:
            if candidate in self._verified_fourccs or self._probe_fourcc(candidate):
                self._verified_fourccs.add(candidate)
                return candidate
        raise MediaIOError(
            "No supported MP4 codec passed runtime encode/decode verification "
            f"(tried {', '.join(candidates)})."
        )

    def _probe_fourcc(self, fourcc: str) -> bool:
        """Encode and decode four frames to reject writers that only open nominally."""
        try:
            temp_handle = tempfile.NamedTemporaryFile(
                suffix=".mp4", dir=self._run_dir, delete=False
            )
        except OSError as exc:
            raise MediaIOError(
                f"Failed to create a codec verification file in {self._run_dir}."
            ) from exc
        probe_path = Path(temp_handle.name)
        try:
            temp_handle.close()
        except OSError as exc:
            try:
                probe_path.unlink()
            except FileNotFoundError:
                pass
            raise MediaIOError(
                f"Failed to close codec verification file {probe_path}."
            ) from exc
        writer: cv2.VideoWriter | None = None
        capture: cv2.VideoCapture | None = None
        try:
            writer = cv2.VideoWriter(
                str(probe_path),
                cv2.VideoWriter_fourcc(*fourcc),
                self._fps,
                self._frame_size,
            )
            if not writer.isOpened():
                return False
            width, height = self._frame_size
            for index in range(4):
                image = np.full(
                    (height, width, 3), 40 + index * 50, dtype=np.uint8
                )
                writer.write(image)
            writer.release()
            writer = None

            capture = cv2.VideoCapture(str(probe_path))
            if not capture.isOpened():
                return False
            reported_fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
            reported_tag = "".join(
                chr((reported_fourcc >> (8 * index)) & 0xFF) for index in range(4)
            ).lower()
            expected_tags = (
                ("avc1", "h264")
                if fourcc.lower() in ("avc1", "h264")
                else (fourcc.lower(), "fmp4")
            )
            if reported_tag not in expected_tags:
                return False
            actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not math.isclose(actual_fps, self._fps, rel_tol=0.0, abs_tol=0.1):
                return False
            decoded_frames = 0
            while True:
                ok, image = capture.read()
                if not ok or image is None:
                    break
                if (image.shape[1], image.shape[0]) != self._frame_size:
                    return False
                decoded_frames += 1
            return decoded_frames == 4
        except cv2.error:
            return False
        finally:
            if capture is not None:
                capture.release()
            if writer is not None:
                writer.release()
            try:
                probe_path.unlink()
            except FileNotFoundError:
                pass

    @staticmethod
    def _apply_faststart(path: Path) -> None:
        """Move MP4 metadata to the front when the system ffmpeg CLI is available."""
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            return
        faststart_path = path.with_name(f"{path.stem}.faststart{path.suffix}")
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(path),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(faststart_path),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            faststart_path.replace(path)
        except (OSError, subprocess.CalledProcessError) as exc:
            details = (
                exc.stderr
                if isinstance(exc, subprocess.CalledProcessError)
                and exc.stderr
                else str(exc)
            )
            raise MediaIOError(
                f"Failed to apply MP4 faststart to {path}: {details}"
            ) from exc
        finally:
            try:
                faststart_path.unlink()
            except FileNotFoundError:
                pass

    def _verify_video(self, path: Path) -> None:
        capture: cv2.VideoCapture | None = None
        try:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise MediaIOError(f"Failed to reopen recorded video {path}.")

            actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
            tolerance = max(0.1, self._fps * 1e-3)
            if not math.isfinite(actual_fps) or not math.isclose(
                actual_fps, self._fps, rel_tol=0.0, abs_tol=tolerance
            ):
                raise MediaIOError(
                    f"Recorded video {path} has FPS {actual_fps}, expected {self._fps}."
                )
            reported_fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
            reported_tag = "".join(
                chr((reported_fourcc >> (8 * index)) & 0xFF) for index in range(4)
            ).lower()
            expected_tags = (
                ("avc1", "h264")
                if self._fourcc.lower() in ("avc1", "h264")
                else (self._fourcc.lower(), "fmp4")
            )
            if reported_tag not in expected_tags:
                raise MediaIOError(
                    f"Recorded video {path} uses codec {reported_tag!r}; "
                    f"expected {self._fourcc!r}."
                )

            expected_w, expected_h = self._frame_size
            frame_count = 0
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if (frame.shape[1], frame.shape[0]) != (expected_w, expected_h):
                    raise MediaIOError(
                        f"Recorded video {path} has unexpected frame size "
                        f"{(frame.shape[1], frame.shape[0])}."
                    )
                frame_count += 1
            if frame_count != self._recorded_frames:
                raise MediaIOError(
                    f"Recorded video {path} contains {frame_count} frames; "
                    f"expected {self._recorded_frames}."
                )
        except cv2.error as exc:
            raise MediaIOError(f"Failed to verify recorded video {path}.") from exc
        finally:
            if capture is not None:
                try:
                    capture.release()
                except cv2.error as exc:
                    raise MediaIOError(
                        f"Failed to release verification handle for {path}."
                    ) from exc
