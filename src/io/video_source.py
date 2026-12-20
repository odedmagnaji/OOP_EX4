"""OpenCV video file, camera index, and stream source implementing ``FrameSource``."""

from __future__ import annotations

import math
from pathlib import Path

import cv2

from src.core.exceptions import ConfigurationError, MediaIOError
from src.core.interfaces import FrameSource
from src.core.models import FramePacket


def _is_stream_url(source: str) -> bool:
    """Return True if ``source`` looks like a network video stream URL."""
    lower = source.lower()
    return lower.startswith(("rtsp://", "http://", "https://", "rtmp://", "udp://"))


class OpenCVVideoSource(FrameSource):
    """Sequential ``FrameSource`` backed by ``cv2.VideoCapture``.

    Supports local video files (``.mp4``, ``.avi``, etc.), live USB/CSI camera
    indices (non-negative ``int``), and network stream URLs.
    """

    def __init__(
        self,
        source: str | Path | int,
        *,
        fallback_fps: float | None = None,
        source_id: str | None = None,
        buffer_size: int | None = None,
    ) -> None:
        """Open ``source`` and read its native FPS and frame resolution.

        Args:
            source: File path, non-negative camera index, or stream URL.
            fallback_fps: Optional explicit FPS used only when the backend
                reports a non-positive or non-finite FPS.
            source_id: Optional identifier stamped onto emitted ``FramePacket``s.
            buffer_size: Optional ``CAP_PROP_BUFFERSIZE`` (e.g. ``1`` for low-latency RTSP).

        Raises:
            ConfigurationError: If arguments are invalid.
            MediaIOError: If the source cannot be opened or reports invalid
                dimensions/FPS (without ``fallback_fps``).
        """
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
        self._raw_source: str | int
        if isinstance(source, bool):
            raise ConfigurationError("source must be a path, stream URL, or int index.")
        if isinstance(source, int):
            if source < 0:
                raise ConfigurationError(f"Camera index must be >= 0, got {source}.")
            self._raw_source = source
            default_id = f"camera:{source}"
        elif isinstance(source, (str, Path)):
            src_str = str(source).strip()
            if not src_str:
                raise ConfigurationError("source path or URL must not be empty.")
            if isinstance(source, str) and _is_stream_url(src_str):
                self._raw_source = src_str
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

            if buffer_size is not None:
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)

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

    def read_frame(self) -> FramePacket | None:
        """Read and return the next ``FramePacket``, or ``None`` at end-of-stream."""
        if self._closed:
            return None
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

    def reset(self) -> None:
        """Seek a video file source back to frame 0 and reset frame indexing."""
        if self._closed:
            raise MediaIOError("Cannot reset a closed OpenCVVideoSource.")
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
