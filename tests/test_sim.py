"""Unit and closed-loop autonomous lap integration tests for src/sim."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from src.control import PIDLaneController
from src.core import (
    ConfigurationError,
    ControlCommand,
    FrameSource,
    SimulationBoundsError,
    VehicleActuator,
)
from src.geom import BicycleKinematicsModel, LaneMath, PerspectiveTransformer
from src.sim import (
    AutonomousSimRunner,
    FPVCameraRenderer,
    FPVSimulator,
    RaceTrackMap,
)
from src.vision import (
    ClassicalLaneDetector,
    FPVOverlayRenderer,
    LaneImagePreprocessor,
)


class TestRaceTrackMap:
    def test_start_pose_is_on_track_with_zero_offset(self) -> None:
        track = RaceTrackMap()
        start = track.start_pose()
        assert track.is_on_track(start.x, start.y) is True
        assert abs(track.signed_lateral_offset(start.x, start.y)) < 1e-6
        assert track.lap_progress(start.x, start.y) == pytest.approx(0.0, abs=1e-6)
        assert track.total_length_m > 8.0

    def test_off_track_and_invalid_queries(self) -> None:
        track = RaceTrackMap(track_half_width_m=0.30)
        assert track.is_on_track(-10.0, -10.0) is False
        with pytest.raises(SimulationBoundsError):
            track.signed_lateral_offset(float("nan"), 0.0)
        with pytest.raises(ConfigurationError):
            RaceTrackMap(track_half_width_m=0.01)


class TestFPVCameraRenderer:
    def test_renders_valid_frame_above_30_fps(self) -> None:
        track = RaceTrackMap()
        camera = FPVCameraRenderer(track, frame_size=(320, 240))
        start = track.start_pose()

        # Warm-up
        pkt = camera.render_frame(start.x, start.y, start.heading_rad)
        assert pkt.shape == (240, 320, 3)
        assert pkt.image.dtype == np.uint8

        t0 = time.perf_counter()
        for idx in range(30):
            camera.render_frame(start.x, start.y, start.heading_rad, frame_index=idx)
        elapsed = time.perf_counter() - t0
        assert (30 / max(elapsed, 1e-9)) >= 30.0


class TestFPVSimulatorAndAutonomousLap:
    def test_simulator_interfaces_and_reset(self) -> None:
        sim = FPVSimulator(fps=30.0, max_sim_sec=10.0)
        assert isinstance(sim, FrameSource)
        assert isinstance(sim, VehicleActuator)

        frame0 = sim.read_frame()
        assert frame0 is not None and frame0.frame_index == 0
        sim.apply_command(ControlCommand(wheel=50.0, speed=60.0))
        assert sim.state.timestamp_sec == pytest.approx(1.0 / 30.0)

        sim.reset()
        assert sim.state.timestamp_sec == pytest.approx(0.0)
        assert sim.state.laps_completed == 0

    def test_autonomous_full_lap_under_60s_with_zero_off_track(self) -> None:
        track = RaceTrackMap(track_half_width_m=0.32, pixels_per_meter=200)
        camera = FPVCameraRenderer(
            track,
            frame_size=(320, 240),
            near_dist_m=0.16,
            far_dist_m=1.25,
            half_fov_width_m=0.55,
        )
        kinematics = BicycleKinematicsModel(
            wheelbase_m=0.12,
            max_steering_rad=0.52,
            max_speed_mps=1.8,
            steering_tau_sec=0.03,
            speed_tau_sec=0.06,
        )
        sim = FPVSimulator(
            track=track,
            camera=camera,
            kinematics=kinematics,
            fps=30.0,
            max_sim_sec=60.0,
        )

        transformer = PerspectiveTransformer.from_normalized(
            frame_width=320,
            frame_height=240,
            dst_margin_ratio=0.20,
            bev_size=(240, 240),
        )
        preprocessor = LaneImagePreprocessor(transformer)
        detector = ClassicalLaneDetector(
            preprocessor,
            LaneMath(degree=2, lookahead_ratio=0.65, half_lane_width_px=40.0),
            lane_width_px=77.0,
        )
        controller = PIDLaneController(
            kp=32.0,
            ki=0.4,
            kd=4.0,
            min_speed=40.0,
            max_speed=80.0,
            error_speed_gain=0.45,
            curvature_speed_gain=15.0,
        )
        renderer = FPVOverlayRenderer(transformer)

        runner = AutonomousSimRunner(
            simulator=sim,
            detector=detector,
            controller=controller,
            renderer=renderer,
            target_laps=1,
            max_sim_sec=60.0,
        )
        metrics, preview = runner.run(preview_frame_index=90)

        assert metrics.laps_completed >= 1
        assert metrics.elapsed_sec < 60.0
        assert metrics.off_track_frames == 0
        assert metrics.passed_min_criteria is True
        assert metrics.mean_fps >= 30.0

        assert preview is not None
        out_path = Path("outputs/stage4_sim_preview.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(out_path), preview) is True
        assert out_path.exists() and out_path.stat().st_size > 0
