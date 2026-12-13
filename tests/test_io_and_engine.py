"""Unit, synchronization, error-safety, and end-to-end tests for src/io and src/engine."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.control import PIDLaneController
from src.core import (
    ControlCommand,
    FramePacket,
    LaneDetector,
    LaneGeometry,
    MediaIOError,
)
from src.engine import RaceEngine, run_video_file
from src.geom import BicycleKinematicsModel, LaneMath, PerspectiveTransformer
from src.io import NullActuator, OpenCVVideoSource, RaceSessionRecorder
from src.sim import FPVCameraRenderer, FPVSimulator, RaceTrackMap
from src.vision import (
    ClassicalLaneDetector,
    FPVOverlayRenderer,
    LaneImagePreprocessor,
)


def _build_vision_and_control() -> tuple[
    ClassicalLaneDetector, PIDLaneController, FPVOverlayRenderer
]:
    transformer = PerspectiveTransformer.from_normalized(
        frame_width=320,
        frame_height=240,
        dst_margin_ratio=0.20,
        bev_size=(240, 240),
    )
    detector = ClassicalLaneDetector(
        LaneImagePreprocessor(transformer),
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
    return (detector, controller, renderer)


def _count_video_frames_and_fps(path: Path) -> tuple[int, float, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Failed to open recorded video: {path}"
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = 0
    first_frame: np.ndarray | None = None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if first_frame is None:
            first_frame = frame
        count += 1
    cap.release()
    assert first_frame is not None
    return (count, fps, first_frame)


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        rows = list(reader)
        return (list(reader.fieldnames), rows)


class TestVideoSourceAndNullActuator:
    def test_missing_video_source_raises_media_io_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.mp4"
        with pytest.raises(MediaIOError):
            OpenCVVideoSource(missing)

    def test_null_actuator_tracks_commands_and_emergency_stop(self) -> None:
        act = NullActuator()
        cmd = ControlCommand(wheel=62.5, speed=70.0, frame_index=3, timestamp_sec=0.1)
        act.apply_command(cmd)
        assert act.last_command == cmd
        assert act.commands_applied == 1

        act.emergency_stop()
        assert act.emergency_stop_count == 1
        assert act.last_command is not None
        assert act.last_command.wheel == pytest.approx(50.0)
        assert act.last_command.speed == pytest.approx(0.0)
        act.close()
        assert act.is_closed is True


class TestRaceEngineEndToEnd:
    def test_simulator_run_saves_sample_run_and_replays_from_video(
        self, tmp_path: Path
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
        detector, controller, renderer = _build_vision_and_control()

        sample_dir = Path("outputs/stage5_sample_run")
        recorder = RaceSessionRecorder(
            fps=sim.fps,
            frame_size=sim.frame_size,
            output_dir=sample_dir,
        )

        engine = RaceEngine(
            source=sim,
            detector=detector,
            controller=controller,
            actuator=sim,
            renderer=renderer,
            recorder=recorder,
            stop_condition=lambda: sim.state.laps_completed >= 1,
        )
        result = engine.run()

        assert result.emergency_stop_called is True
        assert result.recorded_frames == result.metrics.total_frames
        assert result.recorded_frames > 0
        assert sim.state.laps_completed >= 1
        assert sim.state.off_track_frames == 0

        assert result.original_video_path is not None
        assert result.overlay_video_path is not None
        assert result.telemetry_csv_path is not None

        orig_n, orig_fps, orig_first = _count_video_frames_and_fps(
            result.original_video_path
        )
        ovl_n, ovl_fps, ovl_first = _count_video_frames_and_fps(
            result.overlay_video_path
        )
        fieldnames, rows = _read_csv_rows(result.telemetry_csv_path)

        assert fieldnames == ["time", "frame", "wheel", "speed"]
        assert orig_n == ovl_n == len(rows) == result.recorded_frames
        assert orig_fps == pytest.approx(30.0, abs=0.1)
        assert ovl_fps == pytest.approx(30.0, abs=0.1)
        assert not np.array_equal(orig_first, ovl_first)

        for row in rows:
            wheel = float(row["wheel"])
            speed = float(row["speed"])
            assert 0.0 <= wheel <= 100.0
            assert 0.0 <= speed <= 100.0

        # Replay recorded original.mp4 via OpenCVVideoSource + NullActuator
        replay_dir = tmp_path / "replay_run"
        det2, ctrl2, ren2 = _build_vision_and_control()
        replay_result = run_video_file(
            result.original_video_path,
            detector=det2,
            controller=ctrl2,
            renderer=ren2,
            output_dir=replay_dir,
            max_frames=30,
        )
        assert replay_result.recorded_frames == 30
        assert replay_result.metrics.total_frames == 30
        assert replay_result.emergency_stop_called is True
        assert replay_result.original_video_path is not None
        assert replay_result.overlay_video_path is not None
        assert replay_result.telemetry_csv_path is not None

        r_orig_n, _, _ = _count_video_frames_and_fps(replay_result.original_video_path)
        r_ovl_n, _, _ = _count_video_frames_and_fps(replay_result.overlay_video_path)
        r_fields, r_rows = _read_csv_rows(replay_result.telemetry_csv_path)
        assert r_fields == ["time", "frame", "wheel", "speed"]
        assert r_orig_n == r_ovl_n == len(r_rows) == 30

    def test_mid_run_exception_triggers_emergency_stop_and_finalizes_recorder(
        self, tmp_path: Path
    ) -> None:
        class FailingDetector(LaneDetector):
            def __init__(self) -> None:
                self.calls = 0

            def detect(self, frame: FramePacket) -> LaneGeometry:
                self.calls += 1
                if self.calls >= 3:
                    raise RuntimeError("simulated detector failure")
                return LaneGeometry(
                    centerline_points=np.array([[120.0, 200.0], [120.0, 100.0]]),
                    poly_coeffs=np.array([0.0, 0.0, 120.0]),
                    lateral_offset=0.0,
                    heading_error_rad=0.0,
                    confidence=1.0,
                )

        sim = FPVSimulator(fps=30.0, max_sim_sec=5.0)
        actuator = NullActuator()
        recorder = RaceSessionRecorder(
            fps=sim.fps,
            frame_size=sim.frame_size,
            output_dir=tmp_path / "fail_run",
        )
        engine = RaceEngine(
            source=sim,
            detector=FailingDetector(),
            controller=PIDLaneController(),
            actuator=actuator,
            recorder=recorder,
        )

        with pytest.raises(RuntimeError, match="simulated detector failure"):
            engine.run()

        assert actuator.emergency_stop_count == 1
        assert actuator.is_closed is True
        assert recorder.recorded_frames == 2

        orig_n, _, _ = _count_video_frames_and_fps(recorder.original_video_path)
        ovl_n, _, _ = _count_video_frames_and_fps(recorder.overlay_video_path)
        _, rows = _read_csv_rows(recorder.telemetry_csv_path)
        assert orig_n == ovl_n == len(rows) == 2

    def test_renderer_does_not_mutate_original_frame_in_place(self, tmp_path: Path) -> None:
        sim = FPVSimulator(fps=30.0, max_sim_sec=2.0)
        detector, controller, renderer = _build_vision_and_control()
        frame = sim.read_frame()
        assert frame is not None
        snapshot = frame.image.copy()

        lane = detector.detect(frame)
        cmd = controller.compute_command(lane, frame.frame_index, frame.timestamp_sec)
        overlay = renderer.render(frame, lane, cmd)
        assert np.array_equal(frame.image, snapshot)
        assert not np.array_equal(overlay, snapshot)

        # Also verify recorder rejects mismatched overlay dimensions
        rec = RaceSessionRecorder(
            fps=30.0, frame_size=sim.frame_size, output_dir=tmp_path / "mismatch"
        )
        try:
            with pytest.raises(Exception):
                rec.record_frame(frame, np.zeros((10, 10, 3), dtype=np.uint8), cmd)
        finally:
            rec.finalize()
