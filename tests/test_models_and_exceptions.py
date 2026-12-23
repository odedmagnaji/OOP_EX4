"""Unit tests for src/core exceptions, validated models, and ABC interfaces."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math

import numpy as np
import pytest

from src.core import (
    ActuatorConnectionError,
    ConfigurationError,
    ControlCommand,
    DrivingController,
    FramePacket,
    FrameRenderer,
    FrameSource,
    InvalidControlCommandError,
    InvalidFrameError,
    LaneDetectionError,
    LaneDetector,
    LaneGeometry,
    MediaIOError,
    RaceMetrics,
    RCControlError,
    SimulationBoundsError,
    TelemetrySink,
    VehicleActuator,
    VehicleState,
)


class TestExceptionHierarchy:
    @pytest.mark.parametrize(
        "exc_cls",
        [
            ConfigurationError,
            InvalidFrameError,
            InvalidControlCommandError,
            MediaIOError,
            LaneDetectionError,
            SimulationBoundsError,
            ActuatorConnectionError,
        ],
    )
    def test_all_custom_exceptions_inherit_from_rc_control_error(
        self, exc_cls: type[RCControlError]
    ) -> None:
        assert issubclass(exc_cls, RCControlError)
        assert issubclass(exc_cls, Exception)
        with pytest.raises(RCControlError, match="boom"):
            raise exc_cls("boom")


class TestFramePacket:
    def test_valid_frame_packet_and_properties(self) -> None:
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        pkt = FramePacket(image=img, frame_index=5, timestamp_sec=0.125, source_id="sim")
        assert pkt.height == 240
        assert pkt.width == 320
        assert pkt.shape == (240, 320, 3)
        assert pkt.frame_index == 5
        assert pkt.timestamp_sec == pytest.approx(0.125)
        assert pkt.source_id == "sim"

    def test_frame_packet_is_frozen(self) -> None:
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        pkt = FramePacket(image=img, frame_index=0, timestamp_sec=0.0)
        with pytest.raises(FrozenInstanceError):
            pkt.frame_index = 1  # type: ignore[misc]

    @pytest.mark.parametrize(
        "bad_image",
        [
            "not_an_array",
            np.zeros((100, 100), dtype=np.uint8),
            np.zeros((100, 100, 4), dtype=np.uint8),
            np.zeros((0, 100, 3), dtype=np.uint8),
            np.zeros((100, 0, 3), dtype=np.uint8),
            np.zeros((100, 100, 3), dtype=np.float32),
        ],
    )
    def test_invalid_image_raises_invalid_frame_error(self, bad_image: object) -> None:
        with pytest.raises(InvalidFrameError):
            FramePacket(image=bad_image, frame_index=0, timestamp_sec=0.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "frame_index,timestamp_sec,source_id",
        [
            (-1, 0.0, "cam"),
            (True, 0.0, "cam"),
            (0, -0.01, "cam"),
            (0, float("nan"), "cam"),
            (0, float("inf"), "cam"),
            (0, 0.0, "   "),
        ],
    )
    def test_invalid_metadata_raises_invalid_frame_error(
        self, frame_index: int, timestamp_sec: float, source_id: str
    ) -> None:
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        with pytest.raises(InvalidFrameError):
            FramePacket(
                image=img,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                source_id=source_id,
            )


class TestLaneGeometry:
    def test_valid_lane_geometry(self) -> None:
        pts = np.array([[160.0, 200.0], [160.0, 150.0], [160.0, 100.0]])
        coeffs = np.array([0.0, 0.0, 160.0])
        left = np.array([[100.0, 200.0], [100.0, 100.0]])
        right = np.array([[220.0, 200.0], [220.0, 100.0]])
        lane = LaneGeometry(
            centerline_points=pts,
            poly_coeffs=coeffs,
            lateral_offset=0.25,
            heading_error_rad=-0.1,
            confidence=0.95,
            left_points=left,
            right_points=right,
            curvature_rad_inv=0.002,
            is_extrapolated=False,
        )
        assert lane.centerline_points.dtype == np.float64
        assert lane.lateral_offset == pytest.approx(0.25)
        assert lane.confidence == pytest.approx(0.95)
        assert lane.left_points is not None and lane.left_points.shape == (2, 2)

    def test_empty_centerline_allowed_on_low_confidence(self) -> None:
        lane = LaneGeometry(
            centerline_points=np.empty((0, 2), dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 160.0]),
            lateral_offset=0.0,
            heading_error_rad=0.0,
            confidence=0.0,
        )
        assert lane.centerline_points.shape == (0, 2)

    def test_empty_and_invalid_optional_boundary_points(self) -> None:
        empty_pts = np.empty((0, 2), dtype=np.float64)
        lane = LaneGeometry(
            centerline_points=empty_pts,
            poly_coeffs=np.array([0.0, 160.0]),
            lateral_offset=0.0,
            heading_error_rad=0.0,
            confidence=0.5,
            left_points=empty_pts,
            right_points=empty_pts,
        )
        assert lane.left_points is not None and lane.left_points.shape == (0, 2)
        assert lane.right_points is not None and lane.right_points.shape == (0, 2)

        with pytest.raises(LaneDetectionError):
            LaneGeometry(
                centerline_points=empty_pts,
                poly_coeffs=np.array([0.0, 160.0]),
                lateral_offset=0.0,
                heading_error_rad=0.0,
                confidence=0.5,
                left_points=np.zeros((2, 3), dtype=np.float64),
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lateral_offset": -1.01},
            {"lateral_offset": 1.01},
            {"lateral_offset": float("nan")},
            {"confidence": -0.1},
            {"confidence": 1.1},
            {"heading_error_rad": float("inf")},
            {"curvature_rad_inv": float("nan")},
            {"poly_coeffs": np.array([1.0])},
            {"poly_coeffs": np.array([0.0, float("nan"), 1.0])},
            {"centerline_points": np.array([1.0, 2.0, 3.0])},
            {"centerline_points": np.array([[1.0, float("nan")]])},
        ],
    )
    def test_invalid_lane_geometry_raises_lane_detection_error(
        self, kwargs: dict[str, object]
    ) -> None:
        defaults: dict[str, object] = {
            "centerline_points": np.array([[100.0, 200.0], [100.0, 100.0]]),
            "poly_coeffs": np.array([0.0, 0.0, 100.0]),
            "lateral_offset": 0.0,
            "heading_error_rad": 0.0,
            "confidence": 1.0,
        }
        defaults.update(kwargs)
        with pytest.raises(LaneDetectionError):
            LaneGeometry(**defaults)  # type: ignore[arg-type]


class TestControlCommand:
    def test_valid_bounds_and_normalized_properties(self) -> None:
        straight = ControlCommand(wheel=50.0, speed=60.0, frame_index=3, timestamp_sec=0.1)
        assert straight.normalized_steering == pytest.approx(0.0)
        assert straight.normalized_throttle == pytest.approx(0.6)

        left = ControlCommand(wheel=0.0, speed=100.0)
        assert left.normalized_steering == pytest.approx(-1.0)
        assert left.normalized_throttle == pytest.approx(1.0)

        right = ControlCommand(wheel=100.0, speed=0.0)
        assert right.normalized_steering == pytest.approx(1.0)
        assert right.normalized_throttle == pytest.approx(0.0)

    def test_clamped_and_stop_factories(self) -> None:
        clamped = ControlCommand.clamped(wheel=135.0, speed=-12.0, frame_index=7, timestamp_sec=0.25)
        assert clamped.wheel == 100.0
        assert clamped.speed == 0.0
        assert clamped.frame_index == 7

        stopped = ControlCommand.stop(frame_index=9, timestamp_sec=0.3)
        assert stopped.wheel == 50.0
        assert stopped.speed == 0.0
        assert stopped.frame_index == 9
        assert stopped.is_reverse is False

    def test_explicit_reverse_command_and_validation(self) -> None:
        rev = ControlCommand.reverse(wheel=0.0, speed=55.0, frame_index=4, timestamp_sec=0.2)
        assert rev.wheel == 0.0
        assert rev.speed == -55.0
        assert rev.allow_reverse is True
        assert rev.is_reverse is True
        assert rev.normalized_throttle == pytest.approx(-0.55)

        signed = ControlCommand(wheel=50.0, speed=-25.0, allow_reverse=True)
        assert signed.is_reverse is True
        assert signed.normalized_throttle == pytest.approx(-0.25)

        with pytest.raises(InvalidControlCommandError):
            ControlCommand.reverse(wheel=50.0, speed=0.0)
        with pytest.raises(InvalidControlCommandError):
            ControlCommand.reverse(wheel=50.0, speed=-10.0)
        with pytest.raises(InvalidControlCommandError):
            ControlCommand.reverse(wheel=50.0, speed=101.0)
        with pytest.raises(InvalidControlCommandError):
            ControlCommand(wheel=50.0, speed=-101.0, allow_reverse=True)
        with pytest.raises(InvalidControlCommandError):
            ControlCommand(wheel=50.0, speed=10.0, allow_reverse="yes")  # type: ignore[arg-type]

    def test_control_command_rejects_booleans_and_non_finite_clamped(self) -> None:
        with pytest.raises(InvalidControlCommandError):
            ControlCommand(wheel=True, speed=50.0)  # type: ignore[arg-type]
        with pytest.raises(InvalidControlCommandError):
            ControlCommand(wheel=50.0, speed=False)  # type: ignore[arg-type]
        with pytest.raises(InvalidControlCommandError):
            ControlCommand(wheel=50.0, speed=50.0, frame_index=True)  # type: ignore[arg-type]
        with pytest.raises(InvalidControlCommandError):
            ControlCommand.clamped(wheel=float("nan"), speed=50.0)
        with pytest.raises(InvalidControlCommandError):
            ControlCommand.clamped(wheel=50.0, speed=float("inf"))

    @pytest.mark.parametrize(
        "wheel,speed,frame_index,timestamp_sec",
        [
            (-0.1, 50.0, 0, 0.0),
            (100.1, 50.0, 0, 0.0),
            (50.0, -1.0, 0, 0.0),
            (50.0, 101.0, 0, 0.0),
            (float("nan"), 50.0, 0, 0.0),
            (50.0, float("inf"), 0, 0.0),
            (50.0, 50.0, -1, 0.0),
            (50.0, 50.0, 0, -0.5),
        ],
    )
    def test_invalid_command_raises_error(
        self, wheel: float, speed: float, frame_index: int, timestamp_sec: float
    ) -> None:
        with pytest.raises(InvalidControlCommandError):
            ControlCommand(
                wheel=wheel,
                speed=speed,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
            )


class TestVehicleStateAndRaceMetrics:
    def test_valid_vehicle_state(self) -> None:
        state = VehicleState(x=1.5, y=-0.4, heading_rad=math.pi / 4, velocity_mps=1.2)
        assert state.is_on_track is True
        assert state.laps_completed == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"x": float("nan")},
            {"velocity_mps": -0.1},
            {"timestamp_sec": -1.0},
            {"laps_completed": -1},
            {"off_track_frames": -1},
        ],
    )
    def test_invalid_vehicle_state_raises_simulation_bounds_error(
        self, kwargs: dict[str, object]
    ) -> None:
        defaults: dict[str, object] = {
            "x": 0.0,
            "y": 0.0,
            "heading_rad": 0.0,
            "velocity_mps": 0.0,
        }
        defaults.update(kwargs)
        with pytest.raises(SimulationBoundsError):
            VehicleState(**defaults)  # type: ignore[arg-type]

    def test_race_metrics_pass_criteria(self) -> None:
        passed = RaceMetrics(
            total_frames=1200,
            elapsed_sec=40.0,
            laps_completed=2,
            off_track_frames=0,
            mean_abs_lateral_offset=0.1,
            max_abs_lateral_offset=0.3,
            mean_fps=30.0,
            lap_times_sec=(19.5, 20.5),
        )
        assert passed.passed_min_criteria is True

        too_slow = RaceMetrics(elapsed_sec=61.0, laps_completed=1, off_track_frames=0)
        assert too_slow.passed_min_criteria is False

        off_track = RaceMetrics(elapsed_sec=35.0, laps_completed=1, off_track_frames=1)
        assert off_track.passed_min_criteria is False

        no_laps = RaceMetrics(elapsed_sec=30.0, laps_completed=0, off_track_frames=0)
        assert no_laps.passed_min_criteria is False

    def test_invalid_race_metrics_raises_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError):
            RaceMetrics(mean_abs_lateral_offset=0.5, max_abs_lateral_offset=0.2)
        with pytest.raises(ConfigurationError):
            RaceMetrics(lap_times_sec=(-1.0,))

    def test_race_metrics_exact_boundary_criteria(self) -> None:
        at_limit = RaceMetrics(
            elapsed_sec=60.0,
            laps_completed=1,
            off_track_frames=0,
            mean_abs_lateral_offset=0.25,
            max_abs_lateral_offset=0.25,
        )
        assert at_limit.passed_min_criteria is True
        assert RaceMetrics().passed_min_criteria is False


class TestAbstractInterfaces:
    @pytest.mark.parametrize(
        "abstract_cls",
        [
            FrameSource,
            LaneDetector,
            DrivingController,
            VehicleActuator,
            FrameRenderer,
            TelemetrySink,
        ],
    )
    def test_interfaces_cannot_be_instantiated_directly(
        self, abstract_cls: type[object]
    ) -> None:
        with pytest.raises(TypeError):
            abstract_cls()  # type: ignore[call-arg]

    def test_context_managers_call_cleanup_methods(self) -> None:
        events: list[str] = []

        class DummySource(FrameSource):
            @property
            def fps(self) -> float:
                return 30.0

            @property
            def frame_size(self) -> tuple[int, int]:
                return (320, 240)

            def read_frame(self) -> FramePacket | None:
                return None

            def reset(self) -> None:
                events.append("source_reset")

            def close(self) -> None:
                events.append("source_closed")

        class DummyActuator(VehicleActuator):
            def apply_command(self, command: ControlCommand) -> None:
                pass

            def emergency_stop(self) -> None:
                pass

            def close(self) -> None:
                events.append("actuator_closed")

        class DummySink(TelemetrySink):
            def record_frame(
                self,
                original_frame: FramePacket,
                overlay_frame: np.ndarray,
                command: ControlCommand,
            ) -> None:
                pass

            def finalize(self) -> None:
                events.append("sink_finalized")

        with DummySource() as src:
            assert src.fps == 30.0
        with DummyActuator():
            pass
        with DummySink():
            pass

        assert events == ["source_closed", "actuator_closed", "sink_finalized"]
