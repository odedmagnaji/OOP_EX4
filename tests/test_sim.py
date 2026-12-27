"""Unit and closed-loop autonomous lap integration tests for src/sim."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from src.control import PIDLaneController, PurePursuitController
from src.core import (
    ConfigurationError,
    ControlCommand,
    DrivingController,
    FrameSource,
    SimulationBoundsError,
    VehicleActuator,
    VehicleState,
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
        with pytest.raises(SimulationBoundsError):
            track.world_to_texture(np.array([1.0, 2.0]))
        with pytest.raises(SimulationBoundsError):
            track.world_to_texture(np.array([[float("inf"), 0.0]]))
        with pytest.raises(ConfigurationError):
            RaceTrackMap(track_half_width_m=0.01)
        with pytest.raises(ConfigurationError):
            RaceTrackMap(track_half_width_m=0.36)

    def test_track_boundary_is_inclusive_and_texture_is_read_only(self) -> None:
        track = RaceTrackMap(track_half_width_m=0.30)
        start = track.start_pose()

        def point_at_offset(offset_m: float) -> tuple[float, float]:
            return (
                start.x + offset_m * np.sin(start.heading_rad),
                start.y - offset_m * np.cos(start.heading_rad),
            )

        assert track.is_on_track(*point_at_offset(0.30)) is True
        assert track.is_on_track(*point_at_offset(0.300001)) is False
        with pytest.raises(ValueError):
            track.texture[0, 0] = (0, 0, 0)
        with pytest.raises(ValueError):
            track.texture.flags.writeable = True

    def test_hairpin_curvature_radius_exceeds_drivable_half_width(self) -> None:
        track = RaceTrackMap()
        segments = np.roll(track._centerline, -1, axis=0) - track._centerline
        lengths = np.hypot(segments[:, 0], segments[:, 1])
        next_segments = np.roll(segments, -1, axis=0)
        cross = (
            segments[:, 0] * next_segments[:, 1]
            - segments[:, 1] * next_segments[:, 0]
        )
        dot = np.einsum("ij,ij->i", segments, next_segments)
        curvature = np.abs(np.arctan2(cross, dot)) / lengths

        minimum_radius = 1.0 / float(np.max(curvature))
        assert minimum_radius > track.track_half_width_m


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

    def test_simulator_rejects_camera_rendering_a_different_track(self) -> None:
        simulator_track = RaceTrackMap()
        camera_track = RaceTrackMap()
        camera = FPVCameraRenderer(camera_track)

        with pytest.raises(ConfigurationError):
            FPVSimulator(track=simulator_track, camera=camera)


class TestFPVSimulatorAndAutonomousLap:
    def test_simulator_interfaces_and_reset(self) -> None:
        sim = FPVSimulator(fps=30.0, max_sim_sec=10.0)
        assert FPVSimulator.__bases__ == (FrameSource, VehicleActuator)
        assert isinstance(sim, FrameSource)
        assert isinstance(sim, VehicleActuator)

        frame0 = sim.read_frame()
        assert frame0 is not None and frame0.frame_index == 0
        sim.apply_command(ControlCommand(wheel=50.0, speed=60.0))
        assert sim.state.timestamp_sec == pytest.approx(1.0 / 30.0)

        sim.reset()
        assert sim.state.timestamp_sec == pytest.approx(0.0)
        assert sim.state.laps_completed == 0
        frame_after_reset = sim.read_frame()
        assert frame_after_reset is not None
        assert frame_after_reset.frame_index == 0

    def test_false_lap_wrap_does_not_count_as_completed_lap(self) -> None:
        track = RaceTrackMap()
        sim = FPVSimulator(track=track)
        progress = track._cum_arc_m / track.total_length_m

        for requested_progress in (0.90, 0.10):
            point_index = int(np.argmin(np.abs(progress - requested_progress)))
            x, y = track._centerline[point_index]
            sim._state = VehicleState(
                x=float(x),
                y=float(y),
                heading_rad=0.0,
                velocity_mps=0.0,
                timestamp_sec=sim.state.timestamp_sec,
                laps_completed=sim.state.laps_completed,
                off_track_frames=sim.state.off_track_frames,
                is_on_track=True,
            )
            sim.apply_command(ControlCommand.stop())

        assert sim.state.laps_completed == 0

    def test_off_track_state_is_counted_when_forced_outside_lane(self) -> None:
        sim = FPVSimulator()
        start = sim.track.start_pose()
        offset_m = sim.track.track_half_width_m + 0.05
        sim._state = VehicleState(
            x=start.x + offset_m * np.sin(start.heading_rad),
            y=start.y - offset_m * np.cos(start.heading_rad),
            heading_rad=start.heading_rad,
            velocity_mps=0.0,
            timestamp_sec=0.0,
            is_on_track=True,
        )

        sim.apply_command(ControlCommand.stop())

        assert sim.state.is_on_track is False
        assert sim.state.off_track_frames == 1

    def test_emergency_stop_halts_and_close_reset_restarts_source(self) -> None:
        sim = FPVSimulator()
        sim.apply_command(ControlCommand(wheel=70.0, speed=100.0))
        assert sim.state.velocity_mps > 0.0
        assert sim.state.steering_angle_rad != 0.0

        sim.emergency_stop()
        assert sim.state.velocity_mps == pytest.approx(0.0)
        assert sim.state.steering_angle_rad == pytest.approx(0.0)
        sim.close()
        assert sim.read_frame() is None
        with pytest.raises(SimulationBoundsError):
            sim.apply_command(ControlCommand.stop())

        sim.reset()
        frame = sim.read_frame()
        assert frame is not None
        assert frame.frame_index == 0

    @pytest.mark.parametrize("fps", [0.0, -30.0, float("nan")])
    def test_invalid_fps_is_rejected(self, fps: float) -> None:
        with pytest.raises(ConfigurationError):
            FPVSimulator(fps=fps)

    @pytest.mark.parametrize(
        "controller",
        [
            PIDLaneController(
                kp=32.0,
                ki=0.4,
                kd=4.0,
                min_speed=40.0,
                max_speed=80.0,
                error_speed_gain=0.45,
                curvature_speed_gain=15.0,
            ),
            PurePursuitController(
                image_width=240.0,
                image_height=240.0,
                min_speed=40.0,
                max_speed=80.0,
            ),
        ],
        ids=("pid", "pure-pursuit"),
    )
    def test_autonomous_full_lap_under_60s_with_zero_off_track(
        self, controller: DrivingController
    ) -> None:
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
        green_hud = (
            (preview[:, :, 1] > 180)
            & (preview[:, :, 0] < 80)
            & (preview[:, :, 2] < 80)
        )
        yellow_centerline = (
            (preview[:, :, 0] < 80)
            & (preview[:, :, 1] > 180)
            & (preview[:, :, 2] > 180)
        )
        assert np.count_nonzero(green_hud) > 0
        assert np.count_nonzero(yellow_centerline) > 0
        out_path = Path("outputs/stage4_sim_preview.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(out_path), preview) is True
        assert out_path.exists() and out_path.stat().st_size > 0

    @pytest.mark.parametrize(
        ("preset", "max_off_track"),
        [
            ("lab_white_1", 0),
            ("lab_white_2", 0),
            ("lab_pink", 2),
        ],
    )
    def test_web_sim_profile_clears_all_three_lab_tracks_cleanly(
        self, preset: str, max_off_track: int
    ) -> None:
        """Web UI simulator profile completes full laps through all curves on every lab preset."""
        from src.sim.presets import (
            LabControlProfile,
            TechFPVSimProfile,
            create_lab_pipeline,
        )

        profile = LabControlProfile.for_web_sim()
        track = RaceTrackMap(track_preset=preset, distractors=True)
        camera = FPVCameraRenderer.from_tech_fpv(
            track,
            profile=TechFPVSimProfile(),
            frame_size=(320, 240),
        )
        _, detector, pid_ctrl, renderer, kinematics = create_lab_pipeline(
            frame_size=(320, 240),
            profile=profile,
        )
        sim = FPVSimulator(
            track=track,
            camera=camera,
            kinematics=kinematics,
            fps=TechFPVSimProfile().fps,
            max_sim_sec=60.0,
        )
        runner = AutonomousSimRunner(
            simulator=sim,
            detector=detector,
            controller=pid_ctrl,
            renderer=renderer,
            target_laps=1,
            max_sim_sec=60.0,
        )
        metrics, _ = runner.run()
        assert metrics.laps_completed >= 1
        assert metrics.elapsed_sec < 40.0
        assert metrics.off_track_frames <= max_off_track
