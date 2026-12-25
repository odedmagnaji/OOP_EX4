"""Unit, synchronization, error-safety, and end-to-end tests for src/io and src/engine."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.control import PIDLaneController
from src.core import (
    ActuatorConnectionError,
    ConfigurationError,
    ControlCommand,
    FramePacket,
    FrameSource,
    InvalidControlCommandError,
    InvalidFrameError,
    LaneDetector,
    LaneGeometry,
    MediaIOError,
    TelemetrySink,
    VehicleActuator,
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


def _count_different_video_pairs(original_path: Path, overlay_path: Path) -> int:
    original = cv2.VideoCapture(str(original_path))
    overlay = cv2.VideoCapture(str(overlay_path))
    assert original.isOpened()
    assert overlay.isOpened()
    different_pairs = 0
    try:
        while True:
            original_ok, original_frame = original.read()
            overlay_ok, overlay_frame = overlay.read()
            assert original_ok == overlay_ok
            if not original_ok:
                break
            assert original_frame is not None
            assert overlay_frame is not None
            if not np.array_equal(original_frame, overlay_frame):
                different_pairs += 1
    finally:
        original.release()
        overlay.release()
    return different_pairs


class _FakeVideoCapture:
    def __init__(self, fps: float, frames: list[np.ndarray] | None = None) -> None:
        self._fps: float = fps
        self._frames: list[np.ndarray] = (
            frames if frames is not None else []
        )
        self._frame_index: int = 0
        self._release_calls: int = 0

    @property
    def release_calls(self) -> int:
        return self._release_calls

    def isOpened(self) -> bool:
        return self._release_calls == 0

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FPS:
            return self._fps
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return 8.0
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return 6.0
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._frame_index >= len(self._frames):
            return (False, None)
        frame = self._frames[self._frame_index]
        self._frame_index += 1
        return (True, frame.copy())

    def set(self, property_id: int, value: float) -> bool:
        if property_id == cv2.CAP_PROP_POS_FRAMES:
            self._frame_index = int(value)
            return True
        return False

    def release(self) -> None:
        self._release_calls += 1


class _SyntheticFrameSource(FrameSource):
    def __init__(self, frame_count: int) -> None:
        self._frame_count: int = frame_count
        self._frame_index: int = 0
        self._closed: bool = False

    @property
    def fps(self) -> float:
        return 30.0

    @property
    def frame_size(self) -> tuple[int, int]:
        return (320, 240)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def read_frame(self) -> FramePacket | None:
        if self._closed or self._frame_index >= self._frame_count:
            return None
        index = self._frame_index
        self._frame_index += 1
        return FramePacket(
            image=np.zeros((240, 320, 3), dtype=np.uint8),
            frame_index=index,
            timestamp_sec=index / self.fps,
            source_id="synthetic",
        )

    def reset(self) -> None:
        if self._closed:
            raise MediaIOError("Cannot reset a closed synthetic source.")
        self._frame_index = 0

    def close(self) -> None:
        self._closed = True


class TestVideoSourceAndNullActuator:
    def test_missing_video_source_raises_media_io_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.mp4"
        with pytest.raises(MediaIOError):
            OpenCVVideoSource(missing)

    @pytest.mark.parametrize("reported_fps", [0.0, float("nan"), float("inf")])
    def test_invalid_video_fps_requires_fallback(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reported_fps: float,
    ) -> None:
        source_path = tmp_path / "fake.mp4"
        source_path.touch()
        capture = _FakeVideoCapture(reported_fps)
        def capture_for_path(source: str | int) -> _FakeVideoCapture:
            assert str(source) == str(source_path)
            return capture

        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", capture_for_path)

        with pytest.raises(MediaIOError, match="invalid FPS"):
            OpenCVVideoSource(source_path)
        assert capture.release_calls == 1

    @pytest.mark.parametrize("reported_fps", [0.0, float("nan"), float("inf")])
    def test_invalid_video_fps_uses_valid_fallback_and_stops_at_eof(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reported_fps: float,
    ) -> None:
        source_path = tmp_path / "fake.mp4"
        source_path.touch()
        capture = _FakeVideoCapture(reported_fps)
        def capture_for_path(source: str | int) -> _FakeVideoCapture:
            assert str(source) == str(source_path)
            return capture

        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", capture_for_path)

        source = OpenCVVideoSource(source_path, fallback_fps=24.0)
        assert source.fps == pytest.approx(24.0)
        assert source.read_frame() is None
        assert source.read_frame() is None
        source.close()
        source.close()
        assert source.is_open is False
        assert capture.release_calls == 1

    @pytest.mark.parametrize("fallback_fps", [0.0, float("nan"), float("inf")])
    def test_invalid_fallback_fps_is_rejected(
        self, tmp_path: Path, fallback_fps: float
    ) -> None:
        source_path = tmp_path / "fake.mp4"
        source_path.touch()
        with pytest.raises(ConfigurationError):
            OpenCVVideoSource(source_path, fallback_fps=fallback_fps)

    def test_io_classes_inherit_contracts_and_context_managers_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert OpenCVVideoSource.__bases__ == (FrameSource,)
        assert RaceSessionRecorder.__bases__ == (TelemetrySink,)
        assert NullActuator.__bases__ == (VehicleActuator,)
        source_path = tmp_path / "fake.mp4"
        source_path.touch()
        capture = _FakeVideoCapture(
            30.0, [np.zeros((6, 8, 3), dtype=np.uint8)]
        )

        def capture_for_path(source: str | int) -> _FakeVideoCapture:
            assert str(source) == str(source_path)
            return capture

        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", capture_for_path)
        video_source = OpenCVVideoSource(source_path)
        with video_source:
            assert video_source.read_frame() is not None
        assert video_source.is_open is False
        assert capture.release_calls == 1

        monkeypatch.undo()
        recorder = RaceSessionRecorder(
            fps=30.0, frame_size=(320, 240), output_dir=tmp_path / "context"
        )
        with recorder:
            assert recorder.is_finalized is False
        assert recorder.is_finalized is True

        actuator = NullActuator()
        with actuator:
            assert actuator.is_closed is False
        assert actuator.is_closed is True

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


class TestRaceSessionRecorder:
    @pytest.mark.parametrize("fps", [0.0, -30.0, float("nan"), float("inf")])
    def test_invalid_fps_is_rejected(self, tmp_path: Path, fps: float) -> None:
        with pytest.raises(ConfigurationError):
            RaceSessionRecorder(
                fps=fps, frame_size=(320, 240), output_dir=tmp_path / "invalid_fps"
            )

    def test_frame_metadata_must_match_and_be_monotonic(self, tmp_path: Path) -> None:
        recorder = RaceSessionRecorder(
            fps=30.0, frame_size=(320, 240), output_dir=tmp_path / "metadata"
        )
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        frame0 = FramePacket(image=image, frame_index=0, timestamp_sec=1.0)
        command0 = ControlCommand(
            wheel=50.0, speed=40.0, frame_index=0, timestamp_sec=1.0
        )

        with pytest.raises(InvalidControlCommandError):
            recorder.record_frame(
                frame0,
                image,
                ControlCommand(
                    wheel=50.0, speed=40.0, frame_index=1, timestamp_sec=1.0
                ),
            )
        with pytest.raises(InvalidControlCommandError):
            recorder.record_frame(
                frame0,
                image,
                ControlCommand(
                    wheel=50.0, speed=40.0, frame_index=0, timestamp_sec=0.5
                ),
            )

        snapshot = frame0.image.copy()
        recorder.record_frame(frame0, image.copy(), command0)
        with pytest.raises(InvalidFrameError, match="strictly increasing"):
            recorder.record_frame(frame0, image, command0)
        frame1 = FramePacket(image=image, frame_index=1, timestamp_sec=0.5)
        with pytest.raises(InvalidFrameError, match="non-decreasing"):
            recorder.record_frame(
                frame1,
                image,
                ControlCommand(
                    wheel=50.0, speed=40.0, frame_index=1, timestamp_sec=0.5
                ),
            )
        assert np.array_equal(frame0.image, snapshot)
        assert recorder.recorded_frames == 1

        recorder.finalize()
        recorder.finalize()
        fields, rows = _read_csv_rows(recorder.telemetry_csv_path)
        assert recorder.is_finalized is True
        assert fields == ["time", "frame", "wheel", "speed"]
        assert rows == [{"time": "1.0", "frame": "0", "wheel": "50.0", "speed": "40.0"}]

    def test_context_manager_finalizes_and_decodes_after_exception(
        self, tmp_path: Path
    ) -> None:
        recorder = RaceSessionRecorder(
            fps=20.0, frame_size=(64, 48), output_dir=tmp_path / "interrupted"
        )
        image = np.full((48, 64, 3), 90, dtype=np.uint8)
        frame = FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        command = ControlCommand(
            wheel=50.0, speed=40.0, frame_index=0, timestamp_sec=0.0
        )

        with pytest.raises(RuntimeError, match="interrupted recording"):
            with recorder:
                recorder.record_frame(frame, image.copy(), command)
                raise RuntimeError("interrupted recording")

        assert recorder.is_finalized is True
        assert recorder.recorded_frames == 1
        for path in (recorder.original_video_path, recorder.overlay_video_path):
            frame_count, fps, decoded = _count_video_frames_and_fps(path)
            assert frame_count == 1
            assert fps == pytest.approx(20.0, abs=0.1)
            assert decoded.shape == (48, 64, 3)

    @pytest.mark.parametrize(
        ("recorder_fps", "recorder_size"),
        [(25.0, (320, 240)), (30.0, (640, 480))],
    )
    def test_engine_rejects_recorder_not_aligned_with_source(
        self,
        tmp_path: Path,
        recorder_fps: float,
        recorder_size: tuple[int, int],
    ) -> None:
        source = _SyntheticFrameSource(frame_count=1)
        recorder = RaceSessionRecorder(
            fps=recorder_fps,
            frame_size=recorder_size,
            output_dir=tmp_path / "misaligned",
        )
        detector, _, _ = _build_vision_and_control()
        try:
            with pytest.raises(ConfigurationError, match="does not match"):
                RaceEngine(
                    source=source,
                    detector=detector,
                    controller=PIDLaneController(),
                    actuator=NullActuator(),
                    recorder=recorder,
                )
        finally:
            recorder.finalize()


class TestRaceEngineEndToEnd:
    def test_dropped_live_frame_indices_are_recorded_in_order(self, tmp_path: Path) -> None:
        class JumpingFrameSource(FrameSource):
            def __init__(self) -> None:
                self._indices: tuple[int, ...] = (0, 33, 34, 40)
                self._position: int = 0
                self._closed: bool = False

            @property
            def fps(self) -> float:
                return 30.0

            @property
            def frame_size(self) -> tuple[int, int]:
                return (320, 240)

            def read_frame(self) -> FramePacket | None:
                if self._closed or self._position >= len(self._indices):
                    return None
                frame_index = self._indices[self._position]
                self._position += 1
                image = np.zeros((240, 320, 3), dtype=np.uint8)
                return FramePacket(
                    image=image,
                    frame_index=frame_index,
                    timestamp_sec=frame_index / self.fps,
                    source_id="jumping-live",
                )

            def reset(self) -> None:
                self._position = 0

            def close(self) -> None:
                self._closed = True

        class StraightLaneDetector(LaneDetector):
            def detect(self, frame: FramePacket) -> LaneGeometry:
                center_x = float(frame.width) / 2.0
                return LaneGeometry(
                    centerline_points=np.array([[center_x, 200.0], [center_x, 100.0]]),
                    poly_coeffs=np.array([0.0, 0.0, center_x]),
                    lateral_offset=0.0,
                    heading_error_rad=0.0,
                    confidence=1.0,
                )

        source = JumpingFrameSource()
        recorder = RaceSessionRecorder(
            fps=source.fps,
            frame_size=source.frame_size,
            output_dir=tmp_path / "dropped_frames",
        )
        engine = RaceEngine(
            source=source,
            detector=StraightLaneDetector(),
            controller=PIDLaneController(),
            actuator=NullActuator(),
            recorder=recorder,
        )

        result = engine.run()

        assert result.recorded_frames == 4
        _, rows = _read_csv_rows(recorder.telemetry_csv_path)
        assert [row["frame"] for row in rows] == ["0", "33", "34", "40"]

    def test_live_stale_frame_is_skipped_when_stream_recovers(self) -> None:
        class IntermittentLiveSource(OpenCVVideoSource):
            def __init__(self) -> None:
                self._frames: list[FramePacket | None] = [
                    None,
                    FramePacket(
                        image=np.zeros((240, 320, 3), dtype=np.uint8),
                        frame_index=0,
                        timestamp_sec=0.0,
                        source_id="live-test",
                    ),
                    None,
                ]
                self._frame_index = 0
                self._finished = False

            @property
            def fps(self) -> float:
                return 20.0

            @property
            def frame_size(self) -> tuple[int, int]:
                return (320, 240)

            @property
            def is_live(self) -> bool:
                return True

            @property
            def stream_finished(self) -> bool:
                return self._finished

            @property
            def is_stale(self) -> bool:
                return True

            def read_frame(self) -> FramePacket | None:
                if self._frame_index >= len(self._frames):
                    self._finished = True
                    return None
                frame = self._frames[self._frame_index]
                self._frame_index += 1
                if self._frame_index == len(self._frames):
                    self._finished = True
                return frame

            def reset(self) -> None:
                self._frame_index = 0
                self._finished = False

            def close(self) -> None:
                self._finished = True

        source = IntermittentLiveSource()
        detector, _, _ = _build_vision_and_control()
        result = RaceEngine(
            source=source,
            detector=detector,
            controller=PIDLaneController(),
            actuator=NullActuator(),
            live_frame_timeout_sec=0.05,
        ).run()

        assert result.metrics.total_frames == 1
        assert result.emergency_stop_called is True

    def test_persistent_live_emptiness_stops_after_configured_timeout(self) -> None:
        class EmptyLiveSource(OpenCVVideoSource):
            def __init__(self) -> None:
                self._finished = False

            @property
            def fps(self) -> float:
                return 20.0

            @property
            def frame_size(self) -> tuple[int, int]:
                return (320, 240)

            @property
            def is_live(self) -> bool:
                return True

            @property
            def stream_finished(self) -> bool:
                return self._finished

            @property
            def is_stale(self) -> bool:
                return True

            def read_frame(self) -> FramePacket | None:
                return None

            def reset(self) -> None:
                self._finished = False

            def close(self) -> None:
                self._finished = True

        source = EmptyLiveSource()
        actuator = NullActuator()
        detector, _, _ = _build_vision_and_control()
        result = RaceEngine(
            source=source,
            detector=detector,
            controller=PIDLaneController(),
            actuator=actuator,
            live_frame_timeout_sec=0.01,
        ).run()

        assert result.metrics.total_frames == 0
        assert result.emergency_stop_called is True
        assert actuator.last_command == ControlCommand.stop()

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
        assert orig_first.shape == ovl_first.shape == (240, 320, 3)
        assert not np.array_equal(orig_first, ovl_first)
        assert _count_different_video_pairs(
            result.original_video_path, result.overlay_video_path
        ) > 0

        raw_csv = result.telemetry_csv_path.read_bytes()
        assert b"\r\n\r\n" not in raw_csv
        timestamps: list[float] = []
        assert [row["frame"] for row in rows] == [
            str(index) for index in range(result.recorded_frames)
        ]
        for row in rows:
            timestamps.append(float(row["time"]))
            wheel = float(row["wheel"])
            speed = float(row["speed"])
            assert np.isfinite((timestamps[-1], wheel, speed)).all()
            assert timestamps[-1] >= 0.0
            assert 0.0 <= wheel <= 100.0
            assert 0.0 <= speed <= 100.0
        assert timestamps == sorted(timestamps)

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
            def detect(self, frame: FramePacket) -> LaneGeometry:
                if frame.frame_index >= 2:
                    raise RuntimeError("simulated detector failure")
                return LaneGeometry(
                    centerline_points=np.array([[120.0, 200.0], [120.0, 100.0]]),
                    poly_coeffs=np.array([0.0, 0.0, 120.0]),
                    lateral_offset=0.0,
                    heading_error_rad=0.0,
                    confidence=1.0,
                )

        source = _SyntheticFrameSource(frame_count=5)
        actuator = NullActuator()
        recorder = RaceSessionRecorder(
            fps=source.fps,
            frame_size=source.frame_size,
            output_dir=tmp_path / "fail_run",
        )
        engine = RaceEngine(
            source=source,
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
        assert actuator.last_command is not None
        assert actuator.last_command.wheel == pytest.approx(50.0)
        assert actuator.last_command.speed == pytest.approx(0.0)
        assert source.is_closed is True

        orig_n, _, _ = _count_video_frames_and_fps(recorder.original_video_path)
        ovl_n, _, _ = _count_video_frames_and_fps(recorder.overlay_video_path)
        _, rows = _read_csv_rows(recorder.telemetry_csv_path)
        assert orig_n == ovl_n == len(rows) == 2

    def test_actuator_failure_still_dispatches_stop_and_closes_resources(
        self, tmp_path: Path
    ) -> None:
        class StraightLaneDetector(LaneDetector):
            def detect(self, frame: FramePacket) -> LaneGeometry:
                center_x = float(frame.width) / 2.0
                return LaneGeometry(
                    centerline_points=np.array(
                        [[center_x, 200.0], [center_x, 100.0]]
                    ),
                    poly_coeffs=np.array([0.0, 0.0, center_x]),
                    lateral_offset=0.0,
                    heading_error_rad=0.0,
                    confidence=1.0,
                )

        class FailingActuator(NullActuator):
            def apply_command(self, command: ControlCommand) -> None:
                if command.speed > 0.0:
                    raise ActuatorConnectionError("simulated actuator failure")
                super().apply_command(command)

        source = _SyntheticFrameSource(frame_count=2)
        actuator = FailingActuator()
        recorder = RaceSessionRecorder(
            fps=source.fps,
            frame_size=source.frame_size,
            output_dir=tmp_path / "actuator_failure",
        )
        engine = RaceEngine(
            source=source,
            detector=StraightLaneDetector(),
            controller=PIDLaneController(),
            actuator=actuator,
            recorder=recorder,
        )

        with pytest.raises(ActuatorConnectionError, match="simulated actuator failure"):
            engine.run()

        assert actuator.last_command == ControlCommand.stop()
        assert actuator.emergency_stop_count == 1
        assert actuator.is_closed is True
        assert source.is_closed is True
        assert recorder.is_finalized is True
        _, rows = _read_csv_rows(recorder.telemetry_csv_path)
        assert rows == []

    def test_recorder_failure_preserves_prior_complete_samples(
        self, tmp_path: Path
    ) -> None:
        class StraightLaneDetector(LaneDetector):
            def detect(self, frame: FramePacket) -> LaneGeometry:
                center_x = float(frame.width) / 2.0
                return LaneGeometry(
                    centerline_points=np.array(
                        [[center_x, 200.0], [center_x, 100.0]]
                    ),
                    poly_coeffs=np.array([0.0, 0.0, center_x]),
                    lateral_offset=0.0,
                    heading_error_rad=0.0,
                    confidence=1.0,
                )

        class FailingRecorder(RaceSessionRecorder):
            def record_frame(
                self,
                original_frame: FramePacket,
                overlay_frame: np.ndarray,
                command: ControlCommand,
            ) -> None:
                if self.recorded_frames == 1:
                    raise MediaIOError("simulated recorder failure")
                super().record_frame(original_frame, overlay_frame, command)

        source = _SyntheticFrameSource(frame_count=3)
        actuator = NullActuator()
        recorder = FailingRecorder(
            fps=source.fps,
            frame_size=source.frame_size,
            output_dir=tmp_path / "recorder_failure",
        )
        engine = RaceEngine(
            source=source,
            detector=StraightLaneDetector(),
            controller=PIDLaneController(),
            actuator=actuator,
            recorder=recorder,
        )

        with pytest.raises(MediaIOError, match="simulated recorder failure"):
            engine.run()

        assert actuator.last_command is not None
        assert actuator.last_command.speed == pytest.approx(0.0)
        assert actuator.emergency_stop_count == 1
        assert recorder.recorded_frames == 1
        assert recorder.is_finalized is True
        orig_n, _, _ = _count_video_frames_and_fps(recorder.original_video_path)
        ovl_n, _, _ = _count_video_frames_and_fps(recorder.overlay_video_path)
        _, rows = _read_csv_rows(recorder.telemetry_csv_path)
        assert orig_n == ovl_n == len(rows) == 1

    def test_cleanup_errors_do_not_mask_run_error_or_skip_other_cleanup(
        self, tmp_path: Path
    ) -> None:
        class FailingDetector(LaneDetector):
            def detect(self, frame: FramePacket) -> LaneGeometry:
                raise RuntimeError(f"primary detector error at frame {frame.frame_index}")

        class FailingCloseSource(_SyntheticFrameSource):
            def close(self) -> None:
                super().close()
                raise RuntimeError("source close error")

        class FailingCleanupActuator(NullActuator):
            def emergency_stop(self) -> None:
                super().emergency_stop()
                raise RuntimeError("emergency stop error")

            def close(self) -> None:
                super().close()
                raise RuntimeError("actuator close error")

        class FailingFinalizeRecorder(RaceSessionRecorder):
            def __init__(
                self,
                *,
                fps: float,
                frame_size: tuple[int, int],
                output_dir: Path,
            ) -> None:
                self.finalize_calls: int = 0
                super().__init__(
                    fps=fps, frame_size=frame_size, output_dir=output_dir
                )

            def finalize(self) -> None:
                self.finalize_calls += 1
                super().finalize()
                raise RuntimeError("recorder finalize error")

        source = FailingCloseSource(frame_count=2)
        actuator = FailingCleanupActuator()
        recorder = FailingFinalizeRecorder(
            fps=source.fps,
            frame_size=source.frame_size,
            output_dir=tmp_path / "cleanup_errors",
        )
        engine = RaceEngine(
            source=source,
            detector=FailingDetector(),
            controller=PIDLaneController(),
            actuator=actuator,
            recorder=recorder,
        )

        with pytest.raises(RuntimeError, match="primary detector error") as error:
            engine.run()

        notes = "\n".join(error.value.__notes__)
        assert "emergency stop error" in notes
        assert "recorder finalize error" in notes
        assert "actuator close error" in notes
        assert "source close error" in notes
        assert actuator.last_command == ControlCommand.stop()
        assert actuator.is_closed is True
        assert source.is_closed is True
        assert recorder.finalize_calls == 1
        assert recorder.is_finalized is True

    def test_empty_session_stops_and_writes_header_only(self, tmp_path: Path) -> None:
        source = _SyntheticFrameSource(frame_count=0)
        actuator = NullActuator()
        recorder = RaceSessionRecorder(
            fps=source.fps,
            frame_size=source.frame_size,
            output_dir=tmp_path / "empty_run",
        )
        engine = RaceEngine(
            source=source,
            detector=ClassicalLaneDetector(
                LaneImagePreprocessor(
                    PerspectiveTransformer.from_normalized(320, 240)
                )
            ),
            controller=PIDLaneController(),
            actuator=actuator,
            recorder=recorder,
        )

        result = engine.run()

        fields, rows = _read_csv_rows(recorder.telemetry_csv_path)
        assert result.metrics.total_frames == 0
        assert result.recorded_frames == 0
        assert result.emergency_stop_called is True
        assert fields == ["time", "frame", "wheel", "speed"]
        assert rows == []
        assert recorder.is_finalized is True
        assert actuator.last_command is not None
        assert actuator.last_command.speed == pytest.approx(0.0)
        assert source.is_closed is True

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

        # Also verify recorder rejects mismatched frame dimensions.
        rec = RaceSessionRecorder(
            fps=30.0, frame_size=sim.frame_size, output_dir=tmp_path / "mismatch"
        )
        try:
            with pytest.raises(InvalidFrameError):
                rec.record_frame(frame, np.zeros((10, 10, 3), dtype=np.uint8), cmd)
            wrong_size = FramePacket(
                image=np.zeros((10, 10, 3), dtype=np.uint8),
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
            )
            with pytest.raises(InvalidFrameError):
                rec.record_frame(wrong_size, snapshot, cmd)
        finally:
            rec.finalize()
            rec.finalize()
        assert rec.is_finalized

    def test_async_recorder_writes_in_background_and_drops_when_full(
        self, tmp_path: Path
    ) -> None:
        import time as _time

        with pytest.raises(ConfigurationError):
            RaceSessionRecorder(
                fps=30.0,
                frame_size=(64, 48),
                output_dir=tmp_path / "bad_q",
                async_write=True,
                max_queue_size=0,
            )

        rec = RaceSessionRecorder(
            fps=30.0,
            frame_size=(64, 48),
            output_dir=tmp_path / "async_run",
            async_write=True,
            max_queue_size=2,
        )
        assert rec.async_write is True
        img = np.full((48, 64, 3), 120, dtype=np.uint8)
        try:
            for idx in range(6):
                pkt = FramePacket(
                    image=img,
                    frame_index=idx,
                    timestamp_sec=idx / 30.0,
                    source_id="async_test",
                )
                cmd = ControlCommand(
                    wheel=50.0,
                    speed=25.0,
                    frame_index=idx,
                    timestamp_sec=idx / 30.0,
                )
                rec.record_frame(pkt, img.copy(), cmd)
            # Allow background thread to drain
            _time.sleep(0.05)
        finally:
            rec.finalize()

        assert rec.is_finalized is True
        assert rec.recorded_frames + rec.dropped_frames == 6
        assert rec.recorded_frames >= 1
        fields, rows = _read_csv_rows(rec.telemetry_csv_path)
        assert fields == ["time", "frame", "wheel", "speed"]
        assert len(rows) == rec.recorded_frames

    def test_live_stream_source_uses_grab_retrieve_and_sets_low_latency_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os as _os
        import time as _time

        class _GrabCapture(_FakeVideoCapture):
            def __init__(self, fps: float, frames: list[np.ndarray]) -> None:
                super().__init__(fps, frames)
                self.grab_calls: int = 0
                self.retrieve_calls: int = 0
                self.set_calls: list[tuple[int, float]] = []
                self._current: np.ndarray | None = None

            def grab(self) -> bool:
                self.grab_calls += 1
                if self._frame_index >= len(self._frames):
                    return False
                self._current = self._frames[self._frame_index]
                self._frame_index += 1
                return True

            def retrieve(self) -> tuple[bool, np.ndarray | None]:
                self.retrieve_calls += 1
                if self._current is None:
                    return (False, None)
                return (True, self._current.copy())

            def set(self, property_id: int, value: float) -> bool:
                self.set_calls.append((property_id, value))
                return super().set(property_id, value)

        frames = [np.full((6, 8, 3), i * 30, dtype=np.uint8) for i in range(5)]
        cap = _GrabCapture(25.0, frames)
        monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", lambda _src: cap)

        src = OpenCVVideoSource("rtsp://127.0.0.1/live/ch00_1", fallback_fps=25.0)
        try:
            deadline = _time.monotonic() + 1.0
            while not src.stream_finished and _time.monotonic() < deadline:
                _time.sleep(0.005)
            latest = src.read_frame()
            assert latest is not None
            # Background grabber drained all 5 frames; consumer receives only newest (index 4).
            assert latest.frame_index == 4
            assert cap.grab_calls >= 5
            assert cap.retrieve_calls == 5
            assert (cv2.CAP_PROP_BUFFERSIZE, 1) in cap.set_calls
            opts = _os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
            assert "nobuffer" in opts and "low_delay" in opts
            assert "rtsp_transport;udp" in opts
        finally:
            src.close()

    def test_race_engine_stale_frame_guard_sends_stop_and_skips_control(self) -> None:
        """Stale live frames older than max_frame_age_ms must trigger safe stop."""
        import time as _time
        from src.core.interfaces import DrivingController

        stale_ts = max(0.0, _time.monotonic() - 0.300)
        fresh_ts = _time.monotonic()

        class _StampedSource(FrameSource):
            def __init__(self) -> None:
                img = np.full((16, 16, 3), 120, dtype=np.uint8)
                self._frames = [
                    FramePacket(
                        image=img,
                        frame_index=0,
                        timestamp_sec=0.0,
                        source_id="live",
                        capture_monotonic_sec=stale_ts,
                    ),
                    FramePacket(
                        image=img,
                        frame_index=1,
                        timestamp_sec=0.04,
                        source_id="live",
                        capture_monotonic_sec=fresh_ts,
                    ),
                ]
                self._idx = 0

            @property
            def fps(self) -> float:
                return 25.0

            @property
            def frame_size(self) -> tuple[int, int]:
                return (16, 16)

            def read_frame(self) -> FramePacket | None:
                if self._idx >= len(self._frames):
                    return None
                pkt = self._frames[self._idx]
                self._idx += 1
                return pkt

            def reset(self) -> None:
                self._idx = 0

            def close(self) -> None:
                pass

        class _StubDetector(LaneDetector):
            def detect(self, frame: FramePacket) -> LaneGeometry:
                return LaneGeometry(
                    centerline_points=np.array([[10.0, 15.0], [10.0, 5.0]], dtype=np.float64),
                    poly_coeffs=np.array([0.0, 0.0, 10.0], dtype=np.float64),
                    lateral_offset=0.2,
                    heading_error_rad=0.0,
                    confidence=0.9,
                )

        class _StubController(DrivingController):
            def compute_command(
                self, lane: LaneGeometry, frame_index: int, timestamp_sec: float
            ) -> ControlCommand:
                return ControlCommand.clamped(
                    wheel=75.0,
                    speed=40.0,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                )

            def reset(self) -> None:
                pass

        class _StubActuator(VehicleActuator):
            def __init__(self) -> None:
                self.commands: list[ControlCommand] = []

            def apply_command(self, command: ControlCommand) -> None:
                self.commands.append(command)

            def emergency_stop(self) -> None:
                pass

            def close(self) -> None:
                pass

        actuator = _StubActuator()
        engine = RaceEngine(
            source=_StampedSource(),
            detector=_StubDetector(),
            controller=_StubController(),
            actuator=actuator,
            max_frame_age_ms=150.0,
        )
        result = engine.run(reset_source=False)
        # Frame 0 was stale -> safe stop applied and detector/controller skipped; frame 1 processed.
        assert result.metrics.total_frames == 1
        assert actuator.commands[0].speed == pytest.approx(0.0)
        assert actuator.commands[0].wheel == pytest.approx(50.0)
        assert actuator.commands[1].speed == pytest.approx(40.0)
        assert actuator.commands[1].wheel == pytest.approx(75.0)

    def test_create_live_video_source_falls_back_to_opencv_when_ffmpeg_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """create_live_video_source must cleanly fall back to OpenCV with 640x360 resize."""
        from src.io.video_source import create_live_video_source

        frames = [np.full((720, 1280, 3), 180, dtype=np.uint8)]
        cap = _FakeVideoCapture(25.0, frames)
        monkeypatch.setattr("src.io.video_source._resolve_ffmpeg_executable", lambda: None)
        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", lambda _src: cap)

        src = create_live_video_source(
            "rtsp://127.0.0.1/live/ch00_1",
            target_size=(640, 360),
            fallback_fps=25.0,
            max_frame_age_sec=0.150,
            prefer_ffmpeg_pipe=True,
        )
        try:
            assert isinstance(src, OpenCVVideoSource)
            assert src.frame_size == (640, 360)
        finally:
            src.close()

    def test_ffmpeg_rtsp_source_disables_cfr_frame_duplication(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FFmpegRTSPVideoSource must pass -fps_mode passthrough to prevent frozen-frame floods."""
        import io as _io
        from src.io.video_source import FFmpegRTSPVideoSource

        captured_cmd: list[str] = []
        w, h = 16, 16
        one_yuv = bytes([128] * (w * h * 3 // 2))

        class _FakeProc:
            def __init__(self) -> None:
                self.stdout = _io.BytesIO(one_yuv)

            def poll(self) -> int:
                return 0

            def terminate(self) -> None:
                pass

            def wait(self, timeout: float | None = None) -> int:
                return 0

        def _fake_popen(cmd: list[str], **_kwargs: object) -> _FakeProc:
            captured_cmd.extend(cmd)
            return _FakeProc()

        monkeypatch.setattr("src.io.video_source.subprocess.Popen", _fake_popen)
        src = FFmpegRTSPVideoSource(
            "rtsp://127.0.0.1/live/ch00_1",
            frame_size=(w, h),
            fps=25.0,
            ffmpeg_exe="ffmpeg",
            startup_timeout_sec=1.0,
        )
        try:
            assert "-fps_mode" in captured_cmd
            idx = captured_cmd.index("-fps_mode")
            assert captured_cmd[idx + 1] == "passthrough"
            pkt = src.read_frame()
            assert pkt is not None
            assert pkt.image.shape == (h, w, 3)
        finally:
            src.close()

    def test_async_recorder_init_is_non_blocking_off_control_thread(
        self, tmp_path: Path
    ) -> None:
        """async_write=True must defer codec probe & VideoWriter opening off __init__."""
        import time as _time

        t0 = _time.perf_counter()
        rec = RaceSessionRecorder(
            fps=25.0,
            frame_size=(64, 48),
            output_dir=tmp_path / "nonblocking_run",
            async_write=True,
        )
        init_ms = (_time.perf_counter() - t0) * 1000.0
        try:
            assert init_ms < 100.0
            img = np.full((48, 64, 3), 120, dtype=np.uint8)
            pkt = FramePacket(image=img, frame_index=0, timestamp_sec=0.0, source_id="t")
            cmd = ControlCommand.clamped(wheel=50.0, speed=20.0, frame_index=0, timestamp_sec=0.0)
            rec.record_frame(pkt, img.copy(), cmd)
        finally:
            rec.finalize()
        assert rec.recorded_frames == 1
        assert rec.original_video_path.is_file()
        assert rec.telemetry_csv_path.is_file()

    def test_race_engine_uses_event_driven_wait_for_frame_and_records_control_latency(
        self,
    ) -> None:
        """RaceEngine must wake via source.wait_for_frame() and record UDP control latency before render."""
        import threading as _threading
        import time as _time
        from src.core.interfaces import FrameRenderer
        from src.core.models import LaneGeometry

        class _EventLiveSrc(FrameSource):
            def __init__(self) -> None:
                self._lock = _threading.Lock()
                self._ev = _threading.Event()
                self._latest: FramePacket | None = None
                self._done = False
                self.wait_calls = 0
                self._img = np.full((48, 64, 3), 200, dtype=np.uint8)
                self._t = _threading.Thread(target=self._produce, daemon=True)
                self._t.start()

            @property
            def fps(self) -> float:
                return 25.0

            @property
            def frame_size(self) -> tuple[int, int]:
                return (64, 48)

            @property
            def is_live(self) -> bool:
                return True

            @property
            def stream_finished(self) -> bool:
                return self._done

            def _produce(self) -> None:
                for i in range(4):
                    _time.sleep(0.02)
                    pkt = FramePacket(
                        image=self._img,
                        frame_index=i,
                        timestamp_sec=i / 25.0,
                        capture_monotonic_sec=_time.monotonic(),
                    )
                    with self._lock:
                        self._latest = pkt
                        self._ev.set()
                self._done = True
                self._ev.set()

            def wait_for_frame(self, timeout_sec: float = 0.05) -> bool:
                self.wait_calls += 1
                return self._ev.wait(timeout=timeout_sec)

            def read_frame(self) -> FramePacket | None:
                with self._lock:
                    pkt = self._latest
                    self._latest = None
                    self._ev.clear()
                    return pkt

            def reset(self) -> None:
                pass

            def close(self) -> None:
                self._done = True
                self._ev.set()

        class _SlowRender(FrameRenderer):
            def render(
                self,
                frame: FramePacket,
                lane: LaneGeometry | None,
                command: ControlCommand,
            ) -> np.ndarray:
                _time.sleep(0.015)  # Slow render must NOT inflate control latency!
                return frame.image.copy()

        class _FastDetector(LaneDetector):
            def detect(self, frame: FramePacket) -> LaneGeometry:
                return LaneGeometry(
                    centerline_points=np.array([[32.0, 47.0], [32.0, 20.0]], dtype=np.float64),
                    poly_coeffs=np.array([0.0, 0.0, 32.0], dtype=np.float64),
                    lateral_offset=0.0,
                    heading_error_rad=0.0,
                    confidence=0.9,
                )

        src = _EventLiveSrc()
        act = NullActuator()
        eng = RaceEngine(
            source=src,
            detector=_FastDetector(),
            controller=PIDLaneController(),
            actuator=act,
            renderer=_SlowRender(),
        )
        res = eng.run(reset_source=False)
        assert res.metrics.total_frames == 4
        assert src.wait_calls >= 1
        # Control latency is measured right at apply_command() BEFORE the 15ms render!
        assert 0.0 <= eng.last_control_latency_ms < 12.0

