"""Unit tests for the reverse-recovery (3-point turn) controller decorator."""

from __future__ import annotations

import numpy as np
import pytest

from src.control import (
    RecoveryState,
    ReverseRecoveryConfig,
    ReverseRecoveryController,
)
from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
    LaneDetectionError,
)
from src.core.interfaces import DrivingController
from src.core.models import ControlCommand, LaneGeometry


class _StubController(DrivingController):
    """Deterministic forward controller that records calls and resets."""

    def __init__(self, wheel: float = 50.0, speed: float = 40.0) -> None:
        self.wheel: float = wheel
        self.speed: float = speed
        self.reset_count: int = 0
        self.call_count: int = 0

    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        self.call_count += 1
        if lane.confidence <= 0.0 or lane.centerline_points.shape[0] == 0:
            return ControlCommand.stop(frame_index=frame_index, timestamp_sec=timestamp_sec)
        return ControlCommand(
            wheel=self.wheel,
            speed=self.speed,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )

    def reset(self) -> None:
        self.reset_count += 1


def _valid_lane(confidence: float = 0.8, lateral_offset: float = 0.0) -> LaneGeometry:
    pts = np.array([[120.0, 220.0], [120.0, 180.0]], dtype=np.float64)
    return LaneGeometry(
        centerline_points=pts,
        poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
        lateral_offset=lateral_offset,
        heading_error_rad=0.0,
        confidence=confidence,
    )


def _lost_lane() -> LaneGeometry:
    return LaneGeometry(
        centerline_points=np.empty((0, 2), dtype=np.float64),
        poly_coeffs=np.zeros(3, dtype=np.float64),
        lateral_offset=0.0,
        heading_error_rad=0.0,
        confidence=0.0,
    )


class TestReverseRecoveryConfig:
    def test_defaults_are_valid(self) -> None:
        cfg = ReverseRecoveryConfig()
        assert cfg.lost_confidence == 0.0
        assert cfg.reacquire_confidence == 0.25
        assert cfg.lost_debounce_frames == 2
        assert cfg.pulse_duration_sec == pytest.approx(0.70)
        assert cfg.min_pulse_duration_sec == pytest.approx(0.25)
        assert cfg.pulse_exit_confidence == pytest.approx(0.40)
        assert cfg.pulse_exit_max_offset == pytest.approx(0.85)
        assert cfg.reacquire_confirm_frames == 2
        assert cfg.straight_wheel_band == pytest.approx(6.0)
        assert cfg.direction_window_frames == 12
        assert cfg.direction_min_confidence == pytest.approx(0.45)
        assert cfg.max_consecutive_pulses == 4

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lost_confidence": -0.1},
            {"lost_confidence": 0.5, "reacquire_confidence": 0.5},
            {"lost_debounce_frames": 0},
            {"pulse_duration_sec": 0.0},
            {"pulse_duration_sec": 5.0},
            {"min_pulse_duration_sec": -0.1},
            {"pulse_duration_sec": 0.5, "min_pulse_duration_sec": 0.6},
            {"pulse_exit_confidence": 0.0},
            {"pulse_exit_max_offset": 0.0},
            {"pulse_exit_max_offset": 1.2},
            {"reacquire_confirm_frames": 0},
            {"reverse_speed": 0.0},
            {"reverse_speed": 101.0},
            {"centered_reverse_speed": -5.0},
            {"reverse_steering_offset": 55.0},
            {"straight_wheel_band": 0.0},
            {"direction_window_frames": 0},
            {"direction_min_confidence": 0.0},
            {"max_consecutive_pulses": 0},
            {"stable_frames_to_reset": 0},
            {"lost_debounce_frames": True},
        ],
    )
    def test_invalid_config_raises(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ConfigurationError):
            ReverseRecoveryConfig(**kwargs)  # type: ignore[arg-type]


class TestReverseRecoveryController:
    def test_cold_start_off_track_never_reverses(self) -> None:
        inner = _StubController(wheel=80.0, speed=40.0)
        ctrl = ReverseRecoveryController(inner)

        for idx in range(20):
            cmd = ctrl.compute_command(_lost_lane(), idx, idx * 0.05)
            assert not cmd.is_reverse
            assert cmd.speed == 0.0
            assert ctrl.state is RecoveryState.TRACKING
            assert ctrl.pulses_used == 0

    def test_right_turn_loss_triggers_left_steer_reverse_and_exits_on_reacquire(self) -> None:
        inner = _StubController(wheel=85.0, speed=40.0)
        cfg = ReverseRecoveryConfig(
            lost_debounce_frames=2,
            pulse_duration_sec=0.55,
            reverse_speed=55.0,
            reverse_steering_offset=50.0,
        )
        ctrl = ReverseRecoveryController(inner, cfg)

        # Track a right turn
        for idx in range(5):
            cmd = ctrl.compute_command(_valid_lane(0.7), idx, idx * 0.05)
            assert cmd.wheel == 85.0
            assert cmd.speed == 40.0
            assert ctrl.state is RecoveryState.TRACKING

        # Frame 5: first lost frame (debounce) -> no reverse yet
        cmd5 = ctrl.compute_command(_lost_lane(), 5, 0.25)
        assert not cmd5.is_reverse
        assert ctrl.state is RecoveryState.LOST

        # Frame 6: second lost frame -> reverse pulse with opposite (left) steering
        cmd6 = ctrl.compute_command(_lost_lane(), 6, 0.30)
        assert cmd6.is_reverse
        assert cmd6.speed == pytest.approx(-55.0)
        assert cmd6.wheel == pytest.approx(0.0)
        assert ctrl.state is RecoveryState.RECOVERING
        assert ctrl.pulses_used == 1

        # Low-confidence / pre-min-duration blip must NOT abort the pulse
        cmd7 = ctrl.compute_command(_valid_lane(0.30), 7, 0.35)
        assert cmd7.is_reverse
        assert ctrl.state is RecoveryState.RECOVERING

        # After min_pulse_duration_sec, 2 consecutive clean frames exit and reset inner
        resets_before = inner.reset_count
        cmd8 = ctrl.compute_command(_valid_lane(0.55, lateral_offset=0.1), 8, 0.56)
        assert cmd8.is_reverse
        assert ctrl.state is RecoveryState.RECOVERING
        cmd9 = ctrl.compute_command(_valid_lane(0.55, lateral_offset=0.1), 9, 0.60)
        assert not cmd9.is_reverse
        assert cmd9.speed == 40.0
        assert ctrl.state is RecoveryState.TRACKING
        assert inner.reset_count == resets_before + 1

    def test_poison_exit_frames_do_not_ruin_turn_direction_memory(self) -> None:
        inner = _StubController(wheel=20.0, speed=40.0)
        ctrl = ReverseRecoveryController(inner)

        # Confident left turn for 8 frames
        for idx in range(8):
            ctrl.compute_command(_valid_lane(0.65), idx, idx * 0.05)

        # Two noisy hard-right exit blips (one low-conf, one moderate-conf)
        inner.wheel = 82.0
        ctrl.compute_command(_valid_lane(0.37), 8, 0.40)
        ctrl.compute_command(_valid_lane(0.51), 9, 0.45)

        # Lane lost -> must still reverse with right steering (wheel=100, speed=-55)
        ctrl.compute_command(_lost_lane(), 10, 0.50)
        cmd = ctrl.compute_command(_lost_lane(), 11, 0.55)
        assert cmd.is_reverse
        assert cmd.wheel == pytest.approx(100.0)
        assert cmd.speed == pytest.approx(-55.0)

    def test_premature_pulse_abort_blocked_by_min_duration_quality_and_confirm(self) -> None:
        inner = _StubController(wheel=15.0, speed=40.0)
        cfg = ReverseRecoveryConfig(
            lost_debounce_frames=1,
            pulse_duration_sec=0.70,
            min_pulse_duration_sec=0.25,
            pulse_exit_confidence=0.40,
            pulse_exit_max_offset=0.85,
            reacquire_confirm_frames=2,
        )
        ctrl = ReverseRecoveryController(inner, cfg)

        ctrl.compute_command(_valid_lane(0.8), 0, 0.0)
        # Start pulse at t=0.05
        cmd1 = ctrl.compute_command(_lost_lane(), 1, 0.05)
        assert cmd1.is_reverse
        assert ctrl.state is RecoveryState.RECOVERING

        # Even high-confidence clean frames before min_pulse_duration_sec cannot abort
        for idx, t in ((2, 0.10), (3, 0.20)):
            cmd = ctrl.compute_command(_valid_lane(0.8, lateral_offset=0.0), idx, t)
            assert cmd.is_reverse
            assert ctrl.state is RecoveryState.RECOVERING

        # After min_pulse_duration_sec, low confidence or huge offset cannot abort
        cmd4 = ctrl.compute_command(_valid_lane(0.35, lateral_offset=-0.5), 4, 0.32)
        cmd5 = ctrl.compute_command(_valid_lane(0.60, lateral_offset=0.95), 5, 0.36)
        assert cmd4.is_reverse and cmd5.is_reverse

        # A single clean frame followed by a lost frame resets confirmation
        cmd6 = ctrl.compute_command(_valid_lane(0.60, lateral_offset=0.2), 6, 0.40)
        cmd7 = ctrl.compute_command(_lost_lane(), 7, 0.45)
        assert cmd6.is_reverse and cmd7.is_reverse

        # Two consecutive clean frames exit the pulse
        cmd8 = ctrl.compute_command(_valid_lane(0.55, lateral_offset=0.2), 8, 0.50)
        assert cmd8.is_reverse
        cmd9 = ctrl.compute_command(_valid_lane(0.55, lateral_offset=0.2), 9, 0.55)
        assert not cmd9.is_reverse
        assert ctrl.state is RecoveryState.TRACKING

    def test_left_turn_loss_triggers_right_steer_reverse(self) -> None:
        inner = _StubController(wheel=15.0, speed=40.0)
        ctrl = ReverseRecoveryController(inner)

        for idx in range(3):
            ctrl.compute_command(_valid_lane(0.8), idx, idx * 0.05)
        ctrl.compute_command(_lost_lane(), 3, 0.15)
        cmd = ctrl.compute_command(_lost_lane(), 4, 0.20)
        assert cmd.is_reverse
        assert cmd.wheel == pytest.approx(100.0)
        assert cmd.speed == pytest.approx(-55.0)

    def test_straight_lane_loss_reverses_centered_gently(self) -> None:
        inner = _StubController(wheel=52.0, speed=40.0)
        ctrl = ReverseRecoveryController(inner)

        for idx in range(3):
            ctrl.compute_command(_valid_lane(0.8), idx, idx * 0.05)
        ctrl.compute_command(_lost_lane(), 3, 0.15)
        cmd = ctrl.compute_command(_lost_lane(), 4, 0.20)
        assert cmd.is_reverse
        assert cmd.wheel == pytest.approx(50.0)
        assert cmd.speed == pytest.approx(-35.0)

    def test_safety_cap_halts_after_max_pulses_and_rearms_after_stable_tracking(self) -> None:
        inner = _StubController(wheel=85.0, speed=40.0)
        cfg = ReverseRecoveryConfig(
            lost_debounce_frames=1,
            pulse_duration_sec=0.50,
            max_consecutive_pulses=3,
            stable_frames_to_reset=4,
        )
        ctrl = ReverseRecoveryController(inner, cfg)

        # Arm recovery
        ctrl.compute_command(_valid_lane(0.8), 0, 0.0)

        t = 0.05
        idx = 1
        # Exhaust 3 pulses by staying lost
        while ctrl.state is not RecoveryState.HALTED and idx < 100:
            ctrl.compute_command(_lost_lane(), idx, t)
            idx += 1
            t += 0.20

        assert ctrl.state is RecoveryState.HALTED
        assert ctrl.pulses_used == 3

        # While halted and still lost, must hold full stop
        for _ in range(5):
            cmd = ctrl.compute_command(_lost_lane(), idx, t)
            assert cmd.speed == 0.0
            assert not cmd.is_reverse
            assert ctrl.state is RecoveryState.HALTED
            idx += 1
            t += 0.05

        # Stable tracking re-arms pulse budget
        for _ in range(cfg.stable_frames_to_reset):
            cmd = ctrl.compute_command(_valid_lane(0.8), idx, t)
            assert not cmd.is_reverse
            assert ctrl.state is RecoveryState.TRACKING
            idx += 1
            t += 0.05
        assert ctrl.pulses_used == 0

    def test_set_enabled_false_aborts_pulse_and_passes_through(self) -> None:
        inner = _StubController(wheel=85.0, speed=40.0)
        cfg = ReverseRecoveryConfig(lost_debounce_frames=1)
        ctrl = ReverseRecoveryController(inner, cfg)

        ctrl.compute_command(_valid_lane(0.8), 0, 0.0)
        cmd1 = ctrl.compute_command(_lost_lane(), 1, 0.05)
        assert cmd1.is_reverse
        assert ctrl.state is RecoveryState.RECOVERING

        resets_before = inner.reset_count
        ctrl.set_enabled(False)
        assert not ctrl.enabled
        assert ctrl.state is RecoveryState.TRACKING
        assert inner.reset_count == resets_before + 1

        cmd2 = ctrl.compute_command(_lost_lane(), 2, 0.10)
        assert not cmd2.is_reverse
        assert cmd2.speed == 0.0

    def test_validation_errors(self) -> None:
        with pytest.raises(ConfigurationError):
            ReverseRecoveryController("not_a_controller")  # type: ignore[arg-type]
        ctrl = ReverseRecoveryController(_StubController())
        with pytest.raises(LaneDetectionError):
            ctrl.compute_command("not_a_lane", 0, 0.0)  # type: ignore[arg-type]
        with pytest.raises(InvalidControlCommandError):
            ctrl.compute_command(_lost_lane(), -1, 0.0)
        with pytest.raises(InvalidControlCommandError):
            ctrl.compute_command(_lost_lane(), 0, float("nan"))
        with pytest.raises(ConfigurationError):
            ctrl.set_enabled("yes")  # type: ignore[arg-type]


def test_simulator_rejects_reverse_command() -> None:
    """FPVSimulator remains forward-only and rejects explicit reverse commands."""
    from src.sim.fpv_camera import FPVCameraRenderer
    from src.sim.presets import TechFPVSimProfile
    from src.sim.simulator import FPVSimulator
    from src.sim.track import RaceTrackMap
    from src.geom.kinematics import BicycleKinematicsModel

    track = RaceTrackMap(track_preset="lab_pink")
    cam = FPVCameraRenderer.from_tech_fpv(track, profile=TechFPVSimProfile(), frame_size=(160, 120))
    sim = FPVSimulator(
        track=track,
        camera=cam,
        kinematics=BicycleKinematicsModel(),
        fps=20.0,
    )
    with pytest.raises(InvalidControlCommandError):
        sim.apply_command(ControlCommand.reverse(wheel=0.0, speed=40.0))


def test_overlay_renderer_renders_reverse_hud_without_mutating_input() -> None:
    """FPVOverlayRenderer renders reverse speed HUD safely without mutating frame."""
    from src.core.models import FramePacket
    from src.geom.perspective import PerspectiveTransformer
    from src.vision.overlay_renderer import FPVOverlayRenderer

    transformer = PerspectiveTransformer.from_normalized(frame_width=320, frame_height=240)
    renderer = FPVOverlayRenderer(transformer)
    raw = np.full((240, 320, 3), 200, dtype=np.uint8)
    raw_copy = raw.copy()
    frame = FramePacket(image=raw, frame_index=0, timestamp_sec=0.0)
    rev_cmd = ControlCommand.reverse(wheel=0.0, speed=55.0, frame_index=0, timestamp_sec=0.0)

    out = renderer.render(frame, None, rev_cmd)
    assert out.shape == raw.shape
    assert np.array_equal(raw, raw_copy)
    assert not np.array_equal(out, raw_copy)


def test_live_gentle_recovery_ignores_brief_dropouts_and_issues_slow_short_pulse() -> None:
    """live_gentle profile ignores 1 lost frame, uses 20-frame memory, and issues a snappy 0.32s reverse."""
    cfg = ReverseRecoveryConfig.live_gentle()
    assert cfg.lost_debounce_frames == 2
    assert cfg.reverse_speed == 32.0
    assert cfg.pulse_duration_sec == 0.32
    assert cfg.min_pulse_duration_sec == 0.16
    assert cfg.direction_window_frames == 20

    inner = _StubController(wheel=90.0, speed=15.0)
    ctrl = ReverseRecoveryController(inner, config=cfg, enabled=True)

    # Track a right turn first so direction memory remembers RIGHT (wheel=90).
    for i in range(4):
        cmd = ctrl.compute_command(_valid_lane(), frame_index=i, timestamp_sec=i * 0.04)
        assert not cmd.is_reverse

    # 1st lost frame must NOT trigger reverse recovery (ignores single-frame dropouts).
    cmd1 = ctrl.compute_command(_lost_lane(), frame_index=4, timestamp_sec=4 * 0.04)
    assert not cmd1.is_reverse
    assert ctrl.state is RecoveryState.LOST

    # 2nd consecutive lost frame triggers slow (32%) opposite-steered (left, wheel=0) reverse pulse.
    rev = ctrl.compute_command(_lost_lane(), frame_index=5, timestamp_sec=5 * 0.04)
    assert rev.is_reverse
    assert rev.wheel == 0.0
    assert rev.speed == -32.0
    assert ctrl.state is RecoveryState.RECOVERING

    # Still reversing at 0.24s (pulse_duration_sec=0.32s), then ends cleanly at 0.34s.
    mid_cmd = ctrl.compute_command(_lost_lane(), frame_index=12, timestamp_sec=5 * 0.04 + 0.24)
    assert mid_cmd.is_reverse
    end_cmd = ctrl.compute_command(_lost_lane(), frame_index=15, timestamp_sec=5 * 0.04 + 0.34)
    assert not end_cmd.is_reverse
    assert end_cmd.speed == 0.0


