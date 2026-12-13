"""Hardware-agnostic autonomous Sense-Plan-Act race execution engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time

from src.core.exceptions import ConfigurationError
from src.core.interfaces import (
    DrivingController,
    FrameRenderer,
    FrameSource,
    LaneDetector,
    TelemetrySink,
    VehicleActuator,
)
from src.core.models import RaceMetrics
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
        stop_condition: Callable[[], bool] | None = None,
        close_source: bool = True,
        close_actuator: bool = True,
    ) -> None:
        """Wire pipeline components for an autonomous run."""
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
        if max_frames is not None and (
            isinstance(max_frames, bool)
            or not isinstance(max_frames, int)
            or max_frames < 1
        ):
            raise ConfigurationError(
                f"max_frames must be a positive integer or None, got {max_frames}."
            )

        self._source = source
        self._detector = detector
        self._controller = controller
        self._actuator = actuator
        self._renderer = renderer
        self._recorder = recorder
        self._max_frames = max_frames
        self._stop_condition = stop_condition
        self._close_source = close_source
        self._close_actuator = close_actuator

    def run(self, *, reset_source: bool = True) -> RaceSessionResult:
        """Run the autonomous control loop to completion with safe cleanup."""
        total_frames = 0
        recorded_frames = 0
        abs_lat_sum = 0.0
        max_abs_lat = 0.0
        last_timestamp = 0.0
        source_fps = self._source.fps
        emergency_stop_called = False

        wall_start = time.perf_counter()
        try:
            if reset_source:
                self._source.reset()
            self._controller.reset()

            while True:
                if self._max_frames is not None and total_frames >= self._max_frames:
                    break
                if self._stop_condition is not None and self._stop_condition():
                    break

                original_frame = self._source.read_frame()
                if original_frame is None:
                    break

                lane = self._detector.detect(original_frame)
                command = self._controller.compute_command(
                    lane,
                    original_frame.frame_index,
                    original_frame.timestamp_sec,
                )
                overlay_frame = (
                    self._renderer.render(original_frame, lane, command)
                    if self._renderer is not None
                    else original_frame.image.copy()
                )

                self._actuator.apply_command(command)
                if self._recorder is not None:
                    self._recorder.record_frame(original_frame, overlay_frame, command)
                    recorded_frames += 1

                abs_lat = abs(lane.lateral_offset)
                abs_lat_sum += abs_lat
                if abs_lat > max_abs_lat:
                    max_abs_lat = abs_lat
                last_timestamp = original_frame.timestamp_sec
                total_frames += 1
        finally:
            try:
                self._actuator.emergency_stop()
                emergency_stop_called = True
            except Exception:
                pass
            if self._recorder is not None:
                try:
                    self._recorder.finalize()
                except Exception:
                    pass
            if self._close_actuator:
                try:
                    self._actuator.close()
                except Exception:
                    pass
            if self._close_source:
                try:
                    self._source.close()
                except Exception:
                    pass

        wall_elapsed = max(1e-9, time.perf_counter() - wall_start)
        mean_abs_lat = abs_lat_sum / total_frames if total_frames > 0 else 0.0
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
    except Exception:
        source.close()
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
