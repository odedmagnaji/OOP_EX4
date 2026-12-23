"""Closed-loop FPV RC car simulator and autonomous race runner."""

from __future__ import annotations

import math
import time

import numpy as np

from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
    SimulationBoundsError,
)
from src.core.interfaces import (
    DrivingController,
    FrameRenderer,
    FrameSource,
    LaneDetector,
    VehicleActuator,
)
from src.core.models import ControlCommand, FramePacket, RaceMetrics, VehicleState
from src.geom.kinematics import BicycleKinematicsModel
from src.sim.fpv_camera import FPVCameraRenderer
from src.sim.track import RaceTrackMap


class FPVSimulator(FrameSource, VehicleActuator):
    """Closed-loop simulator implementing both ``FrameSource`` and ``VehicleActuator``.

    Maintains vehicle kinematic state over a ``RaceTrackMap``, renders FPV
    camera frames via ``FPVCameraRenderer``, advances ``BicycleKinematicsModel``,
    and tracks lap completions and off-track violations.
    """

    def __init__(
        self,
        track: RaceTrackMap | None = None,
        camera: FPVCameraRenderer | None = None,
        kinematics: BicycleKinematicsModel | None = None,
        *,
        fps: float = 30.0,
        max_sim_sec: float = 60.0,
    ) -> None:
        """Initialize simulator components and timing configuration."""
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(fps)
            or fps <= 0.0
        ):
            raise ConfigurationError(f"fps must be > 0, got {fps}.")
        if (
            isinstance(max_sim_sec, bool)
            or not isinstance(max_sim_sec, (int, float))
            or not math.isfinite(max_sim_sec)
            or max_sim_sec <= 0.0
        ):
            raise ConfigurationError(f"max_sim_sec must be > 0, got {max_sim_sec}.")

        self._track: RaceTrackMap = track if track is not None else RaceTrackMap()
        if not isinstance(self._track, RaceTrackMap):
            raise ConfigurationError("track must be an instance of RaceTrackMap.")

        self._camera: FPVCameraRenderer = (
            camera if camera is not None else FPVCameraRenderer(self._track)
        )
        if not isinstance(self._camera, FPVCameraRenderer):
            raise ConfigurationError("camera must be an instance of FPVCameraRenderer.")
        if self._camera.track is not self._track:
            raise ConfigurationError("camera and simulator must use the same track.")

        self._kinematics: BicycleKinematicsModel = (
            kinematics if kinematics is not None else BicycleKinematicsModel()
        )
        if not isinstance(self._kinematics, BicycleKinematicsModel):
            raise ConfigurationError(
                "kinematics must be an instance of BicycleKinematicsModel."
            )

        self._fps: float = float(fps)
        self._dt_sec: float = 1.0 / self._fps
        self._max_frames: int = max(1, int(round(max_sim_sec * self._fps)))
        self._closed: bool = False

        self._state: VehicleState = self._track.start_pose()
        self._frame_index: int = 0
        self._prev_progress: float = self._track.lap_progress(
            self._state.x, self._state.y
        )
        self._lap_progress: float = 0.0
        self._lap_start_sec: float = 0.0
        self._lap_times: list[float] = []

    @property
    def fps(self) -> float:
        """Nominal simulation frame rate in frames per second."""
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """FPV frame dimensions ``(width, height)``."""
        return self._camera.frame_size

    @property
    def state(self) -> VehicleState:
        """Current immutable ``VehicleState`` of the simulated car."""
        return self._state

    @property
    def track(self) -> RaceTrackMap:
        """Return the ``RaceTrackMap`` used by this simulator."""
        return self._track

    @property
    def lap_times_sec(self) -> tuple[float, ...]:
        """Durations of completed full laps in seconds."""
        return tuple(self._lap_times)

    def read_frame(self) -> FramePacket | None:
        """Render the current FPV camera view or return ``None`` at episode end."""
        if self._closed or self._frame_index >= self._max_frames:
            return None
        return self._camera.render_frame(
            self._state.x,
            self._state.y,
            self._state.heading_rad,
            frame_index=self._frame_index,
            timestamp_sec=self._state.timestamp_sec,
        )

    def apply_command(self, command: ControlCommand) -> None:
        """Advance vehicle kinematics by one simulation step under ``command``."""
        if self._closed:
            raise SimulationBoundsError("Cannot apply_command to a closed simulator.")
        if not isinstance(command, ControlCommand):
            raise InvalidControlCommandError(
                f"command must be a ControlCommand, got {type(command).__name__}."
            )
        if command.is_reverse:
            raise InvalidControlCommandError(
                "FPVSimulator models forward motion only; reverse commands are unsupported."
            )

        next_state = self._kinematics.step(self._state, command, self._dt_sec)
        on_track = self._track.is_on_track(next_state.x, next_state.y)
        off_track_frames = next_state.off_track_frames + (0 if on_track else 1)

        progress = self._track.lap_progress(next_state.x, next_state.y)
        laps_completed = next_state.laps_completed
        progress_delta = progress - self._prev_progress
        if progress_delta < -0.5:
            progress_delta += 1.0
        elif progress_delta > 0.5:
            progress_delta -= 1.0
        self._lap_progress += progress_delta

        if self._lap_progress >= 1.0:
            laps_completed += 1
            self._lap_times.append(next_state.timestamp_sec - self._lap_start_sec)
            self._lap_start_sec = next_state.timestamp_sec
            self._lap_progress -= 1.0
        self._prev_progress = progress

        self._state = VehicleState(
            x=next_state.x,
            y=next_state.y,
            heading_rad=next_state.heading_rad,
            velocity_mps=next_state.velocity_mps,
            steering_angle_rad=next_state.steering_angle_rad,
            timestamp_sec=next_state.timestamp_sec,
            laps_completed=laps_completed,
            off_track_frames=off_track_frames,
            is_on_track=on_track,
        )
        self._frame_index += 1

    def emergency_stop(self) -> None:
        """Immediately halt forward throttle and center steering."""
        self._state = VehicleState(
            x=self._state.x,
            y=self._state.y,
            heading_rad=self._state.heading_rad,
            velocity_mps=0.0,
            steering_angle_rad=0.0,
            timestamp_sec=self._state.timestamp_sec,
            laps_completed=self._state.laps_completed,
            off_track_frames=self._state.off_track_frames,
            is_on_track=self._state.is_on_track,
        )

    def reset(self) -> None:
        """Reset vehicle state to the track start pose and clear lap counters."""
        self._closed = False
        self._state = self._track.start_pose()
        self._frame_index = 0
        self._prev_progress = self._track.lap_progress(self._state.x, self._state.y)
        self._lap_progress = 0.0
        self._lap_start_sec = 0.0
        self._lap_times = []

    def close(self) -> None:
        """Mark the simulator closed."""
        self._closed = True


class AutonomousSimRunner:
    """Connects ``FPVSimulator``, ``LaneDetector``, ``DrivingController``, and ``FrameRenderer``."""

    def __init__(
        self,
        simulator: FPVSimulator,
        detector: LaneDetector,
        controller: DrivingController,
        renderer: FrameRenderer | None = None,
        *,
        target_laps: int = 1,
        max_sim_sec: float = 60.0,
    ) -> None:
        """Configure the closed-loop autonomous race runner."""
        if not isinstance(simulator, FPVSimulator):
            raise ConfigurationError("simulator must be an instance of FPVSimulator.")
        if not isinstance(detector, LaneDetector):
            raise ConfigurationError("detector must be an instance of LaneDetector.")
        if not isinstance(controller, DrivingController):
            raise ConfigurationError(
                "controller must be an instance of DrivingController."
            )
        if renderer is not None and not isinstance(renderer, FrameRenderer):
            raise ConfigurationError("renderer must be an instance of FrameRenderer.")
        if isinstance(target_laps, bool) or not isinstance(target_laps, int) or target_laps < 1:
            raise ConfigurationError(
                f"target_laps must be an integer >= 1, got {target_laps}."
            )
        if (
            isinstance(max_sim_sec, bool)
            or not isinstance(max_sim_sec, (int, float))
            or not math.isfinite(max_sim_sec)
            or max_sim_sec <= 0.0
        ):
            raise ConfigurationError(f"max_sim_sec must be > 0, got {max_sim_sec}.")

        self._simulator: FPVSimulator = simulator
        self._detector: LaneDetector = detector
        self._controller: DrivingController = controller
        self._renderer: FrameRenderer | None = renderer
        self._target_laps: int = target_laps
        self._max_sim_sec: float = float(max_sim_sec)

    def run(self, *, preview_frame_index: int = 60) -> tuple[RaceMetrics, np.ndarray | None]:
        """Run the closed-loop autonomous simulation and return ``(RaceMetrics, preview)``."""
        self._simulator.reset()
        self._controller.reset()

        total_frames = 0
        abs_lat_sum = 0.0
        max_abs_lat = 0.0
        preview_overlay: np.ndarray | None = None

        wall_start = time.perf_counter()
        while self._simulator.state.timestamp_sec < self._max_sim_sec:
            frame = self._simulator.read_frame()
            if frame is None:
                break

            lane = self._detector.detect(frame)
            cmd = self._controller.compute_command(
                lane, frame.frame_index, frame.timestamp_sec
            )

            if self._renderer is not None and (
                frame.frame_index == preview_frame_index
                or (preview_overlay is None and lane.confidence > 0.5)
            ):
                preview_overlay = self._renderer.render(frame, lane, cmd)

            self._simulator.apply_command(cmd)

            abs_lat = abs(lane.lateral_offset)
            abs_lat_sum += abs_lat
            if abs_lat > max_abs_lat:
                max_abs_lat = abs_lat
            total_frames += 1

            if self._simulator.state.laps_completed >= self._target_laps:
                break

        wall_elapsed = max(1e-9, time.perf_counter() - wall_start)
        final_state = self._simulator.state
        mean_abs_lat = abs_lat_sum / total_frames if total_frames > 0 else 0.0
        mean_fps = total_frames / wall_elapsed

        metrics = RaceMetrics(
            total_frames=total_frames,
            elapsed_sec=final_state.timestamp_sec,
            laps_completed=final_state.laps_completed,
            off_track_frames=final_state.off_track_frames,
            mean_abs_lateral_offset=mean_abs_lat,
            max_abs_lateral_offset=max_abs_lat,
            mean_fps=mean_fps,
            lap_times_sec=self._simulator.lap_times_sec,
        )
        return (metrics, preview_overlay)
