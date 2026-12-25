"""Hardware-agnostic autonomous Sense-Plan-Act race execution engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path
import time

from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
)
from src.core.interfaces import (
    DrivingController,
    FrameRenderer,
    FrameSource,
    LaneDetector,
    TelemetrySink,
    VehicleActuator,
)
from src.core.models import ControlCommand, FramePacket, RaceMetrics
from src.io.actuators import NullActuator
from src.io.recorder import RaceSessionRecorder
from src.io.video_source import OpenCVVideoSource


@dataclass(frozen=True, slots=True)
class RaceSessionResult:
    """Immutable summary returned by ``RaceEngine.run()``.

    Attributes:
        metrics: Aggregated ``RaceMetrics`` for the completed session.
        recorded_frames: Number of synchronized frames persisted by the recorder.
        source_fps: Nominal frame rate reported by the ``FrameSource``.
        original_video_path: Path to ``original.mp4`` when recorded, else ``None``.
        overlay_video_path: Path to ``overlay.mp4`` when recorded, else ``None``.
        telemetry_csv_path: Path to ``telemetry.csv`` when recorded, else ``None``.
        emergency_stop_called: True if ``actuator.emergency_stop()`` executed in cleanup.
    """

    metrics: RaceMetrics
    recorded_frames: int
    source_fps: float
    original_video_path: Path | None = None
    overlay_video_path: Path | None = None
    telemetry_csv_path: Path | None = None
    emergency_stop_called: bool = False


class RaceEngine:
    """Universal autonomous driving engine decoupling logic from hardware I/O.

    Executes the full Sense-Plan-Act loop::

        FrameSource -> LaneDetector -> DrivingController
            -> FrameRenderer -> VehicleActuator + TelemetrySink

    Guarantees via ``try ... finally`` that ``actuator.emergency_stop()``,
    recorder finalization, and resource cleanup always execute even if an
    exception occurs mid-run.
    """

    def __init__(
        self,
        *,
        source: FrameSource,
        detector: LaneDetector,
        controller: DrivingController,
        actuator: VehicleActuator,
        renderer: FrameRenderer | None = None,
        recorder: TelemetrySink | None = None,
        max_frames: int | None = None,
        max_duration_sec: float | None = None,
        live_frame_timeout_sec: float = 0.75,
        max_frame_age_ms: float | None = None,
        stop_condition: Callable[[], bool] | None = None,
        close_source: bool = True,
        close_actuator: bool = True,
    ) -> None:
        """Wire pipeline components for an autonomous run.

        Args:
            live_frame_timeout_sec: Wall-clock interval to tolerate an empty,
                still-live source before safely ending the run.

        Raises:
            ConfigurationError: If components or run limits violate the pipeline contract.
        """
        if not isinstance(source, FrameSource):
            raise ConfigurationError("source must be an instance of FrameSource.")
        if not isinstance(detector, LaneDetector):
            raise ConfigurationError("detector must be an instance of LaneDetector.")
        if not isinstance(controller, DrivingController):
            raise ConfigurationError(
                "controller must be an instance of DrivingController."
            )
        if not isinstance(actuator, VehicleActuator):
            raise ConfigurationError("actuator must be an instance of VehicleActuator.")
        if renderer is not None and not isinstance(renderer, FrameRenderer):
            raise ConfigurationError("renderer must be an instance of FrameRenderer.")
        if recorder is not None and not isinstance(recorder, TelemetrySink):
            raise ConfigurationError("recorder must be an instance of TelemetrySink.")
        if isinstance(recorder, RaceSessionRecorder):
            source_fps = source.fps
            if (
                isinstance(source_fps, bool)
                or not isinstance(source_fps, (int, float))
                or not math.isfinite(source_fps)
                or source_fps <= 0.0
            ):
                raise ConfigurationError(
                    f"FrameSource reported invalid FPS {source_fps}."
                )
            if not math.isclose(
                recorder.fps, source_fps, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ConfigurationError(
                    f"Recorder FPS {recorder.fps} does not match source FPS {source_fps}."
                )
            if recorder.frame_size != source.frame_size:
                raise ConfigurationError(
                    f"Recorder frame_size {recorder.frame_size} does not match "
                    f"source frame_size {source.frame_size}."
                )
        if max_frames is not None and (
            isinstance(max_frames, bool)
            or not isinstance(max_frames, int)
            or max_frames < 1
        ):
            raise ConfigurationError(
                f"max_frames must be a positive integer or None, got {max_frames}."
            )
        if max_duration_sec is not None and (
            isinstance(max_duration_sec, bool)
            or not isinstance(max_duration_sec, (int, float))
            or not math.isfinite(float(max_duration_sec))
            or float(max_duration_sec) <= 0.0
        ):
            raise ConfigurationError(
                f"max_duration_sec must be finite and > 0.0 or None, got {max_duration_sec}."
            )
        if (
            isinstance(live_frame_timeout_sec, bool)
            or not isinstance(live_frame_timeout_sec, (int, float))
            or not math.isfinite(float(live_frame_timeout_sec))
            or float(live_frame_timeout_sec) <= 0.0
        ):
            raise ConfigurationError(
                "live_frame_timeout_sec must be finite and > 0.0."
            )
        if max_frame_age_ms is not None and (
            isinstance(max_frame_age_ms, bool)
            or not isinstance(max_frame_age_ms, (int, float))
            or not math.isfinite(float(max_frame_age_ms))
            or float(max_frame_age_ms) <= 0.0
        ):
            raise ConfigurationError(
                f"max_frame_age_ms must be finite and > 0.0 or None, got {max_frame_age_ms}."
            )
        if not isinstance(close_source, bool) or not isinstance(close_actuator, bool):
            raise ConfigurationError("close_source and close_actuator must be bool values.")
        if stop_condition is not None and not callable(stop_condition):
            raise ConfigurationError("stop_condition must be callable or None.")

        self._source: FrameSource = source
        self._detector: LaneDetector = detector
        self._controller: DrivingController = controller
        self._actuator: VehicleActuator = actuator
        self._renderer: FrameRenderer | None = renderer
        self._recorder: TelemetrySink | None = recorder
        self._max_frames: int | None = max_frames
        self._max_duration_sec: float | None = (
            float(max_duration_sec) if max_duration_sec is not None else None
        )
        self._live_frame_timeout_sec: float = float(live_frame_timeout_sec)
        self._max_frame_age_ms: float | None = (
            float(max_frame_age_ms) if max_frame_age_ms is not None else None
        )
        self._stop_condition: Callable[[], bool] | None = stop_condition
        self._close_source: bool = close_source
        self._close_actuator: bool = close_actuator
        self._last_control_latency_ms: float = 0.0

    @property
    def last_control_latency_ms(self) -> float:
        """Software latency in ms from frame capture/read to actuator UDP send."""
        return self._last_control_latency_ms

    def run(self, *, reset_source: bool = True) -> RaceSessionResult:
        """Run the autonomous control loop to completion with safe cleanup."""
        total_frames = 0
        recorded_frames = 0
        abs_lat_sum = 0.0
        max_abs_lat = 0.0
        last_timestamp = 0.0
        source_fps: float = 0.0
        emergency_stop_called = False
        last_frame: FramePacket | None = None
        primary_error: BaseException | None = None
        live_empty_since: float | None = None

        wall_start = time.perf_counter()
        try:
            source_fps = self._source.fps
            if (
                isinstance(source_fps, bool)
                or not isinstance(source_fps, (int, float))
                or not math.isfinite(source_fps)
                or source_fps <= 0.0
            ):
                raise ConfigurationError(
                    f"FrameSource reported invalid FPS {source_fps}."
                )
            if reset_source:
                self._source.reset()
            self._controller.reset()

            while True:
                if self._max_frames is not None and total_frames >= self._max_frames:
                    break
                if (
                    self._max_duration_sec is not None
                    and (time.perf_counter() - wall_start) >= self._max_duration_sec
                ):
                    break
                if self._stop_condition is not None and self._stop_condition():
                    break

                original_frame = self._source.read_frame()
                if original_frame is None:
                    is_live_source = bool(getattr(self._source, "is_live", False))
                    stream_finished = bool(getattr(self._source, "stream_finished", True))
                    if is_live_source and not stream_finished:
                        now = time.monotonic()
                        if live_empty_since is None:
                            live_empty_since = now
                        else:
                            elapsed_empty = now - live_empty_since
                            if elapsed_empty >= self._live_frame_timeout_sec:
                                break
                        wait_fn = getattr(self._source, "wait_for_frame", None)
                        if callable(wait_fn):
                            remaining = max(
                                0.001,
                                min(0.05, self._live_frame_timeout_sec - (now - live_empty_since)),
                            )
                            wait_fn(remaining)
                        else:
                            time.sleep(0.001)
                        continue
                    break
                live_empty_since = None
                last_frame = original_frame
                t_frame_start = time.perf_counter()

                if (
                    self._max_frame_age_ms is not None
                    and original_frame.capture_monotonic_sec is not None
                ):
                    age_ms = (
                        time.monotonic() - original_frame.capture_monotonic_sec
                    ) * 1000.0
                    if age_ms > self._max_frame_age_ms:
                        stale_stop = ControlCommand.stop(
                            frame_index=original_frame.frame_index,
                            timestamp_sec=original_frame.timestamp_sec,
                        )
                        self._actuator.apply_command(stale_stop)
                        continue

                lane = self._detector.detect(original_frame)
                command = self._controller.compute_command(
                    lane,
                    original_frame.frame_index,
                    original_frame.timestamp_sec,
                )
                if (
                    command.frame_index != original_frame.frame_index
                    or not math.isclose(
                        command.timestamp_sec,
                        original_frame.timestamp_sec,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                ):
                    raise InvalidControlCommandError(
                        "Controller command metadata must match its source frame."
                    )
                self._actuator.apply_command(command)
                if original_frame.capture_monotonic_sec is not None:
                    self._last_control_latency_ms = max(
                        0.0,
                        (time.monotonic() - original_frame.capture_monotonic_sec) * 1000.0,
                    )
                else:
                    self._last_control_latency_ms = max(
                        0.0,
                        (time.perf_counter() - t_frame_start) * 1000.0,
                    )
                overlay_frame = (
                    self._renderer.render(original_frame, lane, command)
                    if self._renderer is not None
                    else original_frame.image.copy()
                )
                if self._recorder is not None:
                    self._recorder.record_frame(original_frame, overlay_frame, command)
                    recorded_frames += 1

                abs_lat = abs(lane.lateral_offset)
                abs_lat_sum += abs_lat
                if abs_lat > max_abs_lat:
                    max_abs_lat = abs_lat
                last_timestamp = original_frame.timestamp_sec
                total_frames += 1
        except BaseException as exc:
            primary_error = exc
        finally:
            emergency_stop_called, cleanup_errors = self._cleanup(last_frame)

        if primary_error is not None:
            for cleanup_error in cleanup_errors:
                primary_error.add_note(f"Cleanup also failed: {cleanup_error}")
            raise primary_error.with_traceback(primary_error.__traceback__)
        if cleanup_errors:
            raise BaseExceptionGroup("RaceEngine cleanup failed.", cleanup_errors)

        wall_elapsed = max(1e-9, time.perf_counter() - wall_start)
        mean_abs_lat = abs_lat_sum / total_frames if total_frames > 0 else 0.0
        if max_abs_lat < mean_abs_lat:
            max_abs_lat = mean_abs_lat
        mean_fps = total_frames / wall_elapsed

        orig_path: Path | None = None
        ovl_path: Path | None = None
        csv_path: Path | None = None
        if isinstance(self._recorder, RaceSessionRecorder):
            orig_path = self._recorder.original_video_path
            ovl_path = self._recorder.overlay_video_path
            csv_path = self._recorder.telemetry_csv_path

        metrics = RaceMetrics(
            total_frames=total_frames,
            elapsed_sec=last_timestamp,
            laps_completed=0,
            off_track_frames=0,
            mean_abs_lateral_offset=mean_abs_lat,
            max_abs_lateral_offset=max_abs_lat,
            mean_fps=mean_fps,
            lap_times_sec=(),
        )
        return RaceSessionResult(
            metrics=metrics,
            recorded_frames=recorded_frames,
            source_fps=source_fps,
            original_video_path=orig_path,
            overlay_video_path=ovl_path,
            telemetry_csv_path=csv_path,
            emergency_stop_called=emergency_stop_called,
        )

    def _cleanup(
        self, last_frame: FramePacket | None
    ) -> tuple[bool, list[BaseException]]:
        """Stop the actuator and independently attempt every owned resource cleanup."""
        errors: list[BaseException] = []
        emergency_stop_called = False
        stop_command = (
            ControlCommand.stop(
                frame_index=last_frame.frame_index,
                timestamp_sec=last_frame.timestamp_sec,
            )
            if last_frame is not None
            else ControlCommand.stop()
        )
        try:
            self._actuator.apply_command(stop_command)
        except BaseException as exc:
            errors.append(exc)
        try:
            self._actuator.emergency_stop()
            emergency_stop_called = True
        except BaseException as exc:
            errors.append(exc)
        if self._recorder is not None:
            try:
                self._recorder.finalize()
            except BaseException as exc:
                errors.append(exc)
        if self._close_actuator:
            try:
                self._actuator.close()
            except BaseException as exc:
                errors.append(exc)
        if self._close_source:
            try:
                self._source.close()
            except BaseException as exc:
                errors.append(exc)
        return (emergency_stop_called, errors)


def run_video_file(
    video_path: str | Path,
    *,
    detector: LaneDetector,
    controller: DrivingController,
    renderer: FrameRenderer | None = None,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    fallback_fps: float | None = None,
    max_frames: int | None = None,
) -> RaceSessionResult:
    """Convenience helper to run the autonomous pipeline on a recorded video file."""
    source = OpenCVVideoSource(video_path, fallback_fps=fallback_fps)
    try:
        recorder = RaceSessionRecorder(
            fps=source.fps,
            frame_size=source.frame_size,
            output_dir=output_dir,
            run_id=run_id,
        )
    except BaseException as exc:
        try:
            source.close()
        except BaseException as cleanup_error:
            exc.add_note(f"Source cleanup also failed: {cleanup_error}")
        raise

    actuator = NullActuator()
    engine = RaceEngine(
        source=source,
        detector=detector,
        controller=controller,
        actuator=actuator,
        renderer=renderer,
        recorder=recorder,
        max_frames=max_frames,
    )
    return engine.run()
