"""OpenCV video file, camera index, and stream source implementing ``FrameSource``."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError, InvalidFrameError, MediaIOError
from src.core.interfaces import FrameSource
from src.core.models import FramePacket

_LOGGER = logging.getLogger(__name__)

_LOW_LATENCY_FFMPEG_OPTIONS: str = (
    "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|probesize;32768|"
    "analyzeduration;0|max_delay;0|reorder_queue_size;0"
)


def _resolve_ffmpeg_executable() -> str | None:
    """Return path to ``ffmpeg`` binary from PATH or ``imageio-ffmpeg``, else None."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if isinstance(exe, str) and exe.strip():
            return exe
    except Exception:
        return None
    return None


def _validate_target_size(
    target_size: tuple[int, int] | None,
) -> tuple[int, int] | None:
    """Validate optional ``(width, height)`` resize dimensions."""
    if target_size is None:
        return None
    if (
        not isinstance(target_size, tuple)
        or len(target_size) != 2
        or isinstance(target_size[0], bool)
        or isinstance(target_size[1], bool)
        or not isinstance(target_size[0], int)
        or not isinstance(target_size[1], int)
        or target_size[0] <= 0
        or target_size[1] <= 0
    ):
        raise ConfigurationError(
            f"target_size must be a positive (width, height) tuple or None, got {target_size}."
        )
    return (target_size[0], target_size[1])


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
        target_size: tuple[int, int] | None = None,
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

        self._target_size: tuple[int, int] | None = _validate_target_size(target_size)
        self._source_id: str = (
            source_id.strip() if isinstance(source_id, str) and source_id.strip() else default_id
        )
        self._max_frame_age_sec: float | None = (
            float(max_frame_age_sec) if max_frame_age_sec is not None else None
        )
        self._latest_lock: threading.Lock = threading.Lock()
        self._frame_ready_event: threading.Event = threading.Event()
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
            if (
                self._is_live
                and isinstance(self._raw_source, str)
                and _is_stream_url(self._raw_source)
                and hasattr(cv2, "CAP_FFMPEG")
            ):
                try:
                    self._cap = cv2.VideoCapture(self._raw_source, cv2.CAP_FFMPEG)
                except TypeError:
                    self._cap = cv2.VideoCapture(self._raw_source)
            else:
                self._cap = cv2.VideoCapture(self._raw_source)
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

            self._frame_size: tuple[int, int] = (
                self._target_size if self._target_size is not None else (width, height)
            )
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
        if self._target_size is not None and (image.shape[1], image.shape[0]) != self._target_size:
            image = cv2.resize(image, self._target_size, interpolation=cv2.INTER_AREA)

        idx = self._frame_index
        timestamp = float(idx) / self._fps
        self._frame_index += 1
        return FramePacket(
            image=image,
            frame_index=idx,
            timestamp_sec=timestamp,
            source_id=self._source_id,
        )

    def wait_for_frame(self, timeout_sec: float = 0.05) -> bool:
        """Block until a fresh live frame arrives or ``timeout_sec`` elapses."""
        ev = getattr(self, "_frame_ready_event", None)
        if ev is None or not getattr(self, "_is_live", False) or getattr(self, "_closed", False):
            time.sleep(0.001)
            return False
        return bool(ev.wait(timeout=max(0.0, float(timeout_sec))))

    def _read_latest_live_frame(self) -> FramePacket | None:
        with self._latest_lock:
            if self._stream_error is not None:
                raise self._stream_error
            packet = self._latest_frame
            received = self._latest_received_monotonic
            self._latest_frame = None
            self._latest_received_monotonic = None
            self._frame_ready_event.clear()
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
                if (
                    self._target_size is not None
                    and (image.shape[1], image.shape[0]) != self._target_size
                ):
                    image = cv2.resize(
                        image, self._target_size, interpolation=cv2.INTER_AREA
                    )

                received = time.monotonic()
                frame_index = self._frame_index
                self._frame_index += 1
                try:
                    packet = FramePacket(
                        image=image,
                        frame_index=frame_index,
                        timestamp_sec=float(frame_index) / self._fps,
                        source_id=self._source_id,
                        capture_monotonic_sec=received,
                    )
                except InvalidFrameError as exc:
                    with self._latest_lock:
                        self._stream_error = exc
                    break
                with self._latest_lock:
                    self._latest_frame = packet
                    self._latest_received_monotonic = received
                    self._last_frame_received_monotonic = received
                    self._frame_ready_event.set()
        finally:
            with self._latest_lock:
                self._stream_finished = True
                self._frame_ready_event.set()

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
            self._frame_ready_event.set()
            try:
                self._cap.release()
            except cv2.error as exc:
                raise MediaIOError(f"Failed to release video source {self._raw_source}.") from exc
            if self._reader_thread is not None and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=0.25)


class FFmpegRTSPVideoSource(FrameSource):
    """Zero-queue latest-frame RTSP reader backed by an ``ffmpeg`` rawvideo pipe.

    Decodes directly to ``yuv420p`` at ``frame_size`` into a preallocated buffer
    using ``readinto`` with a minimal pipe receive buffer (512 B) and overwrites
    a single latest-frame slot without internal frame queuing.
    """

    def __init__(
        self,
        rtsp_url: str,
        *,
        frame_size: tuple[int, int] = (640, 360),
        fps: float = 25.0,
        source_id: str | None = None,
        max_frame_age_sec: float | None = 0.150,
        ffmpeg_exe: str | None = None,
        startup_timeout_sec: float = 2.5,
        rtsp_transport: str = "tcp",
    ) -> None:
        if not isinstance(rtsp_url, str) or not rtsp_url.strip():
            raise ConfigurationError("rtsp_url must be a non-empty string.")
        validated_size = _validate_target_size(frame_size)
        assert validated_size is not None
        if validated_size[0] % 2 != 0 or validated_size[1] % 2 != 0:
            raise ConfigurationError(
                f"frame_size dimensions must be even for yuv420p, got {validated_size}."
            )
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(float(fps))
            or float(fps) <= 0.0
        ):
            raise ConfigurationError(f"fps must be finite and > 0, got {fps}.")
        if max_frame_age_sec is not None and (
            isinstance(max_frame_age_sec, bool)
            or not isinstance(max_frame_age_sec, (int, float))
            or not math.isfinite(float(max_frame_age_sec))
            or float(max_frame_age_sec) < 0.0
        ):
            raise ConfigurationError(
                f"max_frame_age_sec must be finite and >= 0.0 or None, got {max_frame_age_sec}."
            )
        if rtsp_transport not in ("udp", "tcp"):
            raise ConfigurationError(
                f"rtsp_transport must be 'udp' or 'tcp', got {rtsp_transport!r}."
            )

        exe = ffmpeg_exe if ffmpeg_exe is not None else _resolve_ffmpeg_executable()
        if not exe:
            raise MediaIOError("No ffmpeg executable available for FFmpegRTSPVideoSource.")

        self._rtsp_url: str = rtsp_url.strip()
        self._frame_size: tuple[int, int] = validated_size
        self._fps: float = float(fps)
        self._source_id: str = (
            source_id.strip()
            if isinstance(source_id, str) and source_id.strip()
            else self._rtsp_url
        )
        self._max_frame_age_sec: float | None = (
            float(max_frame_age_sec) if max_frame_age_sec is not None else None
        )
        self._latest_lock: threading.Lock = threading.Lock()
        self._first_frame_event: threading.Event = threading.Event()
        self._frame_ready_event: threading.Event = threading.Event()
        self._latest_frame: FramePacket | None = None
        self._latest_received_monotonic: float | None = None
        self._last_frame_received_monotonic: float | None = None
        self._stream_finished: bool = False
        self._stream_error: MediaIOError | InvalidFrameError | None = None
        self._frame_index: int = 0
        self._closed: bool = False

        w, h = self._frame_size
        cmd = [
            exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "nobuffer+discardcorrupt",
            "-flags",
            "low_delay",
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
            "-rtsp_transport",
            rtsp_transport,
            "-i",
            self._rtsp_url,
            "-vf",
            f"scale={w}:{h}",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "-an",
            "-sn",
            "-dn",
            "pipe:1",
        ]
        try:
            self._proc: subprocess.Popen[bytes] = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as exc:
            raise MediaIOError(f"Failed to launch ffmpeg for {self._rtsp_url}: {exc}") from exc

        self._reader_thread: threading.Thread = threading.Thread(
            target=self._capture_pipe_frames,
            name="ffmpeg-rtsp-live-reader",
            daemon=True,
        )
        self._reader_thread.start()

        if startup_timeout_sec > 0.0 and not self._first_frame_event.wait(
            timeout=float(startup_timeout_sec)
        ):
            self.close()
            raise MediaIOError(
                f"FFmpeg RTSP pipe timed out waiting for first frame from {self._rtsp_url}."
            )
        with self._latest_lock:
            if self._latest_frame is None and self._stream_finished:
                self.close()
                raise MediaIOError(
                    f"FFmpeg RTSP pipe exited before producing a frame from {self._rtsp_url}."
                )

    @property
    def fps(self) -> float:
        """Configured stream frame rate in frames per second."""
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """Output frame dimensions ``(width, height)`` in pixels."""
        return self._frame_size

    @property
    def is_live(self) -> bool:
        """Return True (RTSP pipe is always a live stream)."""
        return True

    @property
    def stream_finished(self) -> bool:
        """Return True when the ffmpeg reader thread has exited."""
        with self._latest_lock:
            return self._stream_finished

    @property
    def is_stale(self) -> bool:
        """Return True when no frame has arrived within ``max_frame_age_sec``."""
        if self._max_frame_age_sec is None:
            return False
        with self._latest_lock:
            last_received = self._last_frame_received_monotonic
        return last_received is not None and (
            time.monotonic() - last_received > self._max_frame_age_sec
        )

    @property
    def max_frame_age_sec(self) -> float | None:
        """Maximum live frame age in seconds, or ``None`` if disabled."""
        return self._max_frame_age_sec

    def wait_for_frame(self, timeout_sec: float = 0.05) -> bool:
        """Block until the next RTSP frame is ready or ``timeout_sec`` elapses."""
        if self._closed:
            return False
        return self._frame_ready_event.wait(timeout=max(0.0, float(timeout_sec)))

    def read_frame(self) -> FramePacket | None:
        """Return the latest non-stale frame without blocking, or ``None``."""
        if self._closed:
            return None
        with self._latest_lock:
            if self._stream_error is not None:
                raise self._stream_error
            packet = self._latest_frame
            received = self._latest_received_monotonic
            self._latest_frame = None
            self._latest_received_monotonic = None
            self._frame_ready_event.clear()
        if packet is None or received is None:
            return None
        if (
            self._max_frame_age_sec is not None
            and time.monotonic() - received > self._max_frame_age_sec
        ):
            return None
        return packet

    def _capture_pipe_frames(self) -> None:
        w, h = self._frame_size
        frame_bytes = (w * h * 3) // 2
        raw_buf = bytearray(frame_bytes)
        mv = memoryview(raw_buf)
        yuv_view = np.frombuffer(raw_buf, dtype=np.uint8).reshape((h * 3 // 2, w))
        stdout = self._proc.stdout
        try:
            if stdout is None:
                return
            while not self._closed:
                offset = 0
                while offset < frame_bytes and not self._closed:
                    n = stdout.readinto(mv[offset:])
                    if not n:
                        return
                    offset += n
                if offset < frame_bytes or self._closed:
                    return
                bgr = cv2.cvtColor(yuv_view, cv2.COLOR_YUV2BGR_I420)
                received = time.monotonic()
                frame_index = self._frame_index
                self._frame_index += 1
                try:
                    packet = FramePacket(
                        image=bgr,
                        frame_index=frame_index,
                        timestamp_sec=float(frame_index) / self._fps,
                        source_id=self._source_id,
                        capture_monotonic_sec=received,
                    )
                except InvalidFrameError as exc:
                    with self._latest_lock:
                        self._stream_error = exc
                    return
                with self._latest_lock:
                    self._latest_frame = packet
                    self._latest_received_monotonic = received
                    self._last_frame_received_monotonic = received
                    self._frame_ready_event.set()
                self._first_frame_event.set()
        except Exception as exc:
            if not self._closed:
                with self._latest_lock:
                    self._stream_error = MediaIOError(
                        f"FFmpeg pipe read failed for {self._rtsp_url}: {exc}"
                    )
                    self._frame_ready_event.set()
        finally:
            with self._latest_lock:
                self._stream_finished = True
                self._frame_ready_event.set()
            self._first_frame_event.set()

    def reset(self) -> None:
        """No-op for live RTSP stream sources."""
        if self._closed:
            raise MediaIOError("Cannot reset a closed FFmpegRTSPVideoSource.")

    def close(self) -> None:
        """Terminate the ffmpeg subprocess and join the reader thread idempotently."""
        if not self._closed:
            self._closed = True
            self._frame_ready_event.set()
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=0.5)
            except OSError:
                pass
            if self._proc.stdout is not None:
                try:
                    self._proc.stdout.close()
                except OSError:
                    pass
            if self._reader_thread.is_alive():
                self._reader_thread.join(timeout=0.25)


def create_live_video_source(
    source: str,
    *,
    target_size: tuple[int, int] | None = (640, 360),
    fallback_fps: float = 25.0,
    max_frame_age_sec: float | None = 0.150,
    prefer_ffmpeg_pipe: bool = True,
) -> FrameSource:
    """Create a low-latency live ``FrameSource`` with FFmpeg pipe + OpenCV fallback."""
    if prefer_ffmpeg_pipe and source.strip().lower().startswith("rtsp://"):
        exe = _resolve_ffmpeg_executable()
        if exe is not None and target_size is not None:
            try:
                return FFmpegRTSPVideoSource(
                    source,
                    frame_size=target_size,
                    fps=fallback_fps,
                    max_frame_age_sec=max_frame_age_sec,
                    ffmpeg_exe=exe,
                )
            except MediaIOError as exc:
                _LOGGER.warning(
                    "FFmpeg RTSP pipe unavailable (%s); falling back to OpenCVVideoSource.",
                    exc,
                )
    return OpenCVVideoSource(
        source,
        fallback_fps=fallback_fps,
        buffer_size=1,
        max_frame_age_sec=max_frame_age_sec,
        target_size=target_size,
    )
