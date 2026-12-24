"""OpenCV video file, camera index, and stream source implementing ``FrameSource``."""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time

import cv2

from src.core.exceptions import ConfigurationError, InvalidFrameError, MediaIOError
from src.core.interfaces import FrameSource
from src.core.models import FramePacket

_LOW_LATENCY_FFMPEG_OPTIONS: str = (
    "fflags;nobuffer|flags;low_delay|probesize;32768|"
    "analyzeduration;0|max_delay;0|reorder_queue_size;0"
)


def _is_stream_url(source: str) -> bool:
    """Return True if ``source`` looks like a network video stream URL."""
    lower = source.lower()
    return lower.startswith(("rtsp://", "http://", "https://", "rtmp://", "udp://"))


class OpenCVVideoSource(FrameSource):
    """OpenCV ``FrameSource`` with sequential files and latest-frame live capture.

    Supports local video files (``.mp4``, ``.avi``, etc.), live USB/CSI camera
    indices (non-negative ``int``), and network stream URLs. Live capture runs
    in a background reader and only exposes the newest frame.
    """

    def __init__(
        self,
        source: str | Path | int,
        *,
        fallback_fps: float | None = None,
        source_id: str | None = None,
        buffer_size: int | None = None,
        max_frame_age_sec: float | None = 0.150,
    ) -> None:
        """Open ``source`` and read its native FPS and frame resolution.

        Args:
            source: File path, non-negative camera index, or stream URL.
            fallback_fps: Optional explicit FPS used only when the backend
                reports a non-positive or non-finite FPS.
            source_id: Optional identifier stamped onto emitted ``FramePacket``s.
            buffer_size: Optional ``CAP_PROP_BUFFERSIZE`` (e.g. ``1`` for low-latency RTSP).
            max_frame_age_sec: Maximum age of a live frame in seconds. ``None``
                disables age filtering; this setting does not affect files.

        Raises:
            ConfigurationError: If arguments are invalid.
            MediaIOError: If the source cannot be opened or reports invalid
                dimensions/FPS (without ``fallback_fps``).
        """
        if max_frame_age_sec is not None and (
            isinstance(max_frame_age_sec, bool)
            or not isinstance(max_frame_age_sec, (int, float))
            or not math.isfinite(float(max_frame_age_sec))
            or float(max_frame_age_sec) < 0.0
        ):
            raise ConfigurationError(
                "max_frame_age_sec must be finite and >= 0.0 or None, "
                f"got {max_frame_age_sec}."
            )
        if buffer_size is not None and (
            isinstance(buffer_size, bool)
            or not isinstance(buffer_size, int)
            or buffer_size <= 0
        ):
            raise ConfigurationError(
                f"buffer_size must be a positive integer or None, got {buffer_size}."
            )
        if fallback_fps is not None and (
            isinstance(fallback_fps, bool)
            or not isinstance(fallback_fps, (int, float))
            or not math.isfinite(float(fallback_fps))
            or float(fallback_fps) <= 0.0
        ):
            raise ConfigurationError(
                f"fallback_fps must be finite and > 0, got {fallback_fps}."
            )

        self._is_file: bool = False
        self._is_live: bool = False
        self._raw_source: str | int
        if isinstance(source, bool):
            raise ConfigurationError("source must be a path, stream URL, or int index.")
        if isinstance(source, int):
            if source < 0:
                raise ConfigurationError(f"Camera index must be >= 0, got {source}.")
            self._raw_source = source
            self._is_live = True
            default_id = f"camera:{source}"
        elif isinstance(source, (str, Path)):
            src_str = str(source).strip()
            if not src_str:
                raise ConfigurationError("source path or URL must not be empty.")
            if isinstance(source, str) and _is_stream_url(src_str):
                self._raw_source = src_str
                self._is_live = True
                default_id = src_str
            else:
                path = Path(src_str)
                if not path.exists():
                    raise MediaIOError(f"Video source file not found: {path}")
                self._raw_source = str(path)
                self._is_file = True
                default_id = path.name
        else:
            raise ConfigurationError(
                f"source must be str, Path, or int, got {type(source).__name__}."
            )

        self._source_id: str = (
            source_id.strip() if isinstance(source_id, str) and source_id.strip() else default_id
        )
        self._max_frame_age_sec: float | None = (
            float(max_frame_age_sec) if max_frame_age_sec is not None else None
        )
        self._latest_lock: threading.Lock = threading.Lock()
        self._latest_frame: FramePacket | None = None
        self._latest_received_monotonic: float | None = None
        self._last_frame_received_monotonic: float | None = None
        self._stream_finished: bool = not self._is_live
        self._stream_error: MediaIOError | InvalidFrameError | None = None
        self._reader_thread: threading.Thread | None = None
        if self._is_live and isinstance(self._raw_source, str) and _is_stream_url(self._raw_source):
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                _LOW_LATENCY_FFMPEG_OPTIONS,
            )
        try:
            self._cap: cv2.VideoCapture = cv2.VideoCapture(self._raw_source)
        except cv2.error as exc:
            raise MediaIOError(
                f"Failed to open video source: {self._raw_source}."
            ) from exc
        self._closed: bool = False

        try:
            if not self._cap.isOpened():
                raise MediaIOError(f"Failed to open video source: {self._raw_source}")

            effective_buffer_size = (
                buffer_size if buffer_size is not None else (1 if self._is_live else None)
            )
            if effective_buffer_size is not None:
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, effective_buffer_size)

            reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS))
            if math.isfinite(reported_fps) and reported_fps > 0.0:
                self._fps: float = reported_fps
            elif fallback_fps is not None:
                self._fps = float(fallback_fps)
            else:
                raise MediaIOError(
                    f"Video source reported invalid FPS ({reported_fps}) "
                    "and no fallback_fps was provided."
                )

            width = int(round(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(round(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if width <= 0 or height <= 0:
                raise MediaIOError(
                    f"Video source reported invalid frame dimensions: {(width, height)}."
                )

            self._frame_size: tuple[int, int] = (width, height)
            self._frame_index: int = 0
            if self._is_live:
                self._stream_finished = False
                self._reader_thread = threading.Thread(
                    target=self._capture_live_frames,
                    name="opencv-live-frame-reader",
                    daemon=True,
                )
                self._reader_thread.start()
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                exc.add_note(f"Video source cleanup also failed: {cleanup_error}")
            if isinstance(exc, MediaIOError):
                raise
            if isinstance(exc, Exception):
                raise MediaIOError(
                    f"Failed to inspect video source {self._raw_source}."
                ) from exc
            raise

    @property
    def fps(self) -> float:
        """Native (or configured fallback) frame rate in frames per second."""
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """Frame dimensions as ``(width, height)`` in pixels."""
        return self._frame_size

    @property
    def is_open(self) -> bool:
        """Return True while the underlying ``VideoCapture`` remains open."""
        return not self._closed and self._cap.isOpened()

    @property
    def is_live(self) -> bool:
        """Return True for camera indices and network stream sources."""
        return self._is_live

    @property
    def stream_finished(self) -> bool:
        """Return True when the background live capture has ended."""
        with self._latest_lock:
            return self._stream_finished

    @property
    def is_stale(self) -> bool:
        """Return True when no live frame has arrived within the configured age."""
        if not self._is_live or self._max_frame_age_sec is None:
            return False
        with self._latest_lock:
            last_received = self._last_frame_received_monotonic
        return last_received is not None and (
            time.monotonic() - last_received > self._max_frame_age_sec
        )

    @property
    def max_frame_age_sec(self) -> float | None:
        """Maximum configured live frame age, or ``None`` when filtering is disabled."""
        return self._max_frame_age_sec

    def read_frame(self) -> FramePacket | None:
        """Return a fresh latest live frame or the next file frame without blocking.

        For live inputs, no available frame and stale frames both return ``None``;
        capture continues in the background and overwrites older unconsumed frames.
        For files, reads remain sequential and are unaffected by age filtering.
        """
        if self._closed:
            return None
        if self._is_live:
            return self._read_latest_live_frame()
        try:
            ok, image = self._cap.read()
        except cv2.error as exc:
            raise MediaIOError(f"Failed to read video source {self._raw_source}.") from exc
        if not ok or image is None:
            return None

        idx = self._frame_index
        timestamp = float(idx) / self._fps
        self._frame_index += 1
        return FramePacket(
            image=image,
            frame_index=idx,
            timestamp_sec=timestamp,
            source_id=self._source_id,
        )

    def _read_latest_live_frame(self) -> FramePacket | None:
        with self._latest_lock:
            if self._stream_error is not None:
                raise self._stream_error
            packet = self._latest_frame
            received = self._latest_received_monotonic
            self._latest_frame = None
            self._latest_received_monotonic = None
        if packet is None or received is None:
            return None
        if (
            self._max_frame_age_sec is not None
            and time.monotonic() - received > self._max_frame_age_sec
        ):
            return None
        return packet

    def _capture_live_frames(self) -> None:
        use_grab = hasattr(self._cap, "grab") and hasattr(self._cap, "retrieve")
        try:
            while not self._closed:
                try:
                    if use_grab:
                        if not self._cap.grab():
                            break
                        ok, image = self._cap.retrieve()
                    else:
                        ok, image = self._cap.read()
                except cv2.error as exc:
                    with self._latest_lock:
                        self._stream_error = MediaIOError(
                            f"Failed to read video source {self._raw_source}."
                        )
                        self._stream_error.__cause__ = exc
                    break
                if not ok or image is None:
                    break

                frame_index = self._frame_index
                self._frame_index += 1
                try:
                    packet = FramePacket(
                        image=image,
                        frame_index=frame_index,
                        timestamp_sec=float(frame_index) / self._fps,
                        source_id=self._source_id,
                    )
                except InvalidFrameError as exc:
                    with self._latest_lock:
                        self._stream_error = exc
                    break
                with self._latest_lock:
                    self._latest_frame = packet
                    received = time.monotonic()
                    self._latest_received_monotonic = received
                    self._last_frame_received_monotonic = received
        finally:
            with self._latest_lock:
                self._stream_finished = True

    def reset(self) -> None:
        """Seek a video file source back to frame 0 and reset frame indexing."""
        if self._closed:
            raise MediaIOError("Cannot reset a closed OpenCVVideoSource.")
        if self._is_live:
            return
        try:
            if self._is_file and not self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                raise MediaIOError(
                    f"Failed to seek video source {self._raw_source} to frame 0."
                )
        except cv2.error as exc:
            raise MediaIOError(
                f"Failed to seek video source {self._raw_source} to frame 0."
            ) from exc
        self._frame_index = 0

    def release(self) -> None:
        """Release the underlying ``cv2.VideoCapture`` safely."""
        self.close()

    def close(self) -> None:
        """Release the underlying ``cv2.VideoCapture`` idempotently."""
        if not self._closed:
            self._closed = True
            try:
                self._cap.release()
            except cv2.error as exc:
                raise MediaIOError(f"Failed to release video source {self._raw_source}.") from exc
            if self._reader_thread is not None and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=0.25)
