"""Unit and edge-case tests for src/control (PIDLaneController, PurePursuitController)."""

from __future__ import annotations

import numpy as np
import pytest

from src.control import PIDLaneController, PurePursuitController
from src.core import (
    ConfigurationError,
    DrivingController,
    InvalidControlCommandError,
    LaneDetectionError,
    LaneGeometry,
)


def _make_lane(
    *,
    lateral_offset: float = 0.0,
    heading_error_rad: float = 0.0,
    curvature_rad_inv: float = 0.0,
    confidence: float = 1.0,
    center_x_shift_px: float = 0.0,
    image_width: float = 240.0,
    image_height: float = 240.0,
    empty_points: bool = False,
) -> LaneGeometry:
    if empty_points:
        pts = np.empty((0, 2), dtype=np.float64)
    else:
        ys = np.linspace(image_height - 1.0, 20.0, 25, dtype=np.float64)
        xs = np.full_like(ys, image_width / 2.0 + center_x_shift_px)
        pts = np.column_stack((xs, ys))
    return LaneGeometry(
        centerline_points=pts,
        poly_coeffs=np.array([0.0, 0.0, image_width / 2.0 + center_x_shift_px]),
        lateral_offset=lateral_offset,
        heading_error_rad=heading_error_rad,
        confidence=confidence,
        curvature_rad_inv=curvature_rad_inv,
    )


class TestPIDLaneController:
    def test_is_driving_controller_and_straight_driving(self) -> None:
        ctrl = PIDLaneController(max_speed=80.0, min_speed=20.0)
        assert isinstance(ctrl, DrivingController)

        cmd = ctrl.compute_command(_make_lane(), frame_index=0, timestamp_sec=0.0)
        assert cmd.wheel == pytest.approx(50.0)
        assert cmd.speed == pytest.approx(80.0)

    def test_right_and_left_turn_symmetry(self) -> None:
        ctrl_right = PIDLaneController(kp=30.0, ki=2.0, kd=5.0)
        ctrl_left = PIDLaneController(kp=30.0, ki=2.0, kd=5.0)

        cmd_r = ctrl_right.compute_command(
            _make_lane(lateral_offset=0.25, heading_error_rad=0.15),
            frame_index=1,
            timestamp_sec=0.033,
        )
        cmd_l = ctrl_left.compute_command(
            _make_lane(lateral_offset=-0.25, heading_error_rad=-0.15),
            frame_index=1,
            timestamp_sec=0.033,
        )

        assert cmd_r.wheel > 50.0
        assert cmd_l.wheel < 50.0
        assert (cmd_r.wheel - 50.0) == pytest.approx(50.0 - cmd_l.wheel)
        assert cmd_r.speed == pytest.approx(cmd_l.speed)

    def test_adaptive_speed_slows_in_sharp_curve_without_reverse(self) -> None:
        ctrl = PIDLaneController(min_speed=25.0, max_speed=90.0)
        straight = ctrl.compute_command(_make_lane(), frame_index=0, timestamp_sec=0.0)
        ctrl.reset()
        sharp_curve = ctrl.compute_command(
            _make_lane(lateral_offset=0.6, heading_error_rad=0.4, curvature_rad_inv=0.02),
            frame_index=0,
            timestamp_sec=0.0,
        )
        assert 25.0 <= sharp_curve.speed < straight.speed <= 90.0

    def test_reset_clears_integral_and_derivative_memory(self) -> None:
        ctrl = PIDLaneController(kp=20.0, ki=10.0, kd=5.0)
        lane = _make_lane(lateral_offset=0.3, heading_error_rad=0.1)

        first = ctrl.compute_command(lane, frame_index=0, timestamp_sec=0.0)
        for idx in range(1, 10):
            ctrl.compute_command(lane, frame_index=idx, timestamp_sec=idx * 0.05)

        ctrl.reset()
        after_reset = ctrl.compute_command(lane, frame_index=0, timestamp_sec=0.0)
        assert after_reset.wheel == pytest.approx(first.wheel)
        assert after_reset.speed == pytest.approx(first.speed)

    def test_lost_lane_and_low_confidence_safety(self) -> None:
        ctrl = PIDLaneController(min_confidence=0.3, low_confidence_speed=12.0, min_speed=20.0)
        lost = ctrl.compute_command(
            _make_lane(confidence=0.0, lateral_offset=0.8),
            frame_index=2,
            timestamp_sec=0.1,
        )
        assert lost.wheel == pytest.approx(50.0)
        assert lost.speed == pytest.approx(0.0)

        low_conf = ctrl.compute_command(
            _make_lane(confidence=0.15, lateral_offset=0.5),
            frame_index=3,
            timestamp_sec=0.15,
        )
        assert low_conf.wheel == pytest.approx(50.0)
        assert low_conf.speed == pytest.approx(12.0)

    def test_extreme_errors_and_tiny_dt_stay_within_bounds(self) -> None:
        ctrl = PIDLaneController(kp=200.0, ki=50.0, kd=100.0, integral_limit=5.0)
        cmd1 = ctrl.compute_command(
            _make_lane(lateral_offset=1.0, heading_error_rad=1.5),
            frame_index=0,
            timestamp_sec=1.0,
        )
        # Duplicate / tiny dt timestamp must not divide by zero or exceed [0, 100]
        cmd2 = ctrl.compute_command(
            _make_lane(lateral_offset=-1.0, heading_error_rad=-1.5),
            frame_index=1,
            timestamp_sec=1.0 + 1e-9,
        )
        for cmd in (cmd1, cmd2):
            assert 0.0 <= cmd.wheel <= 100.0
            assert 0.0 <= cmd.speed <= 100.0

    def test_non_increasing_timestamps_do_not_move_time_reference_backwards(self) -> None:
        ctrl = PIDLaneController(
            kp=0.0,
            ki=0.0,
            kd=1e-5,
            derivative_alpha=1.0,
            min_dt_sec=0.01,
            default_dt_sec=0.01,
        )
        ctrl.compute_command(_make_lane(), frame_index=0, timestamp_sec=1.0)
        ctrl.compute_command(
            _make_lane(lateral_offset=0.1), frame_index=1, timestamp_sec=1.0
        )
        ctrl.compute_command(
            _make_lane(lateral_offset=0.1), frame_index=2, timestamp_sec=0.5
        )

        after_time_recovers = ctrl.compute_command(
            _make_lane(lateral_offset=0.2), frame_index=3, timestamp_sec=1.1
        )
        assert after_time_recovers.wheel == pytest.approx(50.00001, abs=1e-9)

    def test_integral_windup_is_clamped_and_can_unwind(self) -> None:
        ctrl = PIDLaneController(
            kp=0.0,
            ki=10.0,
            kd=0.0,
            heading_weight=0.0,
            integral_limit=0.2,
            default_dt_sec=0.1,
            min_dt_sec=0.1,
        )
        for frame_index in range(10):
            command = ctrl.compute_command(
                _make_lane(lateral_offset=1.0),
                frame_index=frame_index,
                timestamp_sec=frame_index * 0.1,
            )

        assert command.wheel == pytest.approx(52.0)
        unwound = ctrl.compute_command(
            _make_lane(lateral_offset=-1.0), frame_index=10, timestamp_sec=1.0
        )
        assert unwound.wheel == pytest.approx(51.0)

    def test_low_confidence_recovery_resets_derivative_without_losing_integral(self) -> None:
        ctrl = PIDLaneController(
            kp=1.0,
            ki=1.0,
            kd=1.0,
            derivative_alpha=1.0,
            default_dt_sec=0.1,
            min_dt_sec=0.1,
            min_confidence=0.3,
        )
        ctrl.compute_command(
            _make_lane(lateral_offset=0.0), frame_index=0, timestamp_sec=0.0
        )
        ctrl.compute_command(
            _make_lane(lateral_offset=0.2), frame_index=1, timestamp_sec=0.1
        )
        low_confidence = ctrl.compute_command(
            _make_lane(lateral_offset=0.3, confidence=0.1),
            frame_index=2,
            timestamp_sec=0.2,
        )
        recovered = ctrl.compute_command(
            _make_lane(lateral_offset=0.4), frame_index=3, timestamp_sec=0.3
        )

        assert low_confidence.wheel == pytest.approx(50.0)
        assert recovered.wheel == pytest.approx(50.46)

    def test_low_confidence_conflicting_heading_does_not_kick_wrong_way(self) -> None:
        ctrl = PIDLaneController(
            kp=50.0,
            ki=0.15,
            kd=2.0,
            heading_weight=1.6,
            min_speed=15.0,
            max_speed=55.0,
            heading_full_confidence=0.65,
            conflict_heading_scale=0.35,
        )
        # Edge blip: negative lateral offset with huge conflicting positive heading
        blip = ctrl.compute_command(
            _make_lane(lateral_offset=-0.31, heading_error_rad=0.47, confidence=0.37),
            frame_index=0,
            timestamp_sec=0.0,
        )
        assert blip.wheel < 50.0

        # After reset, low-confidence opposing heading must not cancel large offset
        ctrl.reset()
        post_reset = ctrl.compute_command(
            _make_lane(lateral_offset=-0.51, heading_error_rad=0.30, confidence=0.27),
            frame_index=1,
            timestamp_sec=0.05,
        )
        assert post_reset.wheel < 35.0

    def test_high_confidence_conflicting_heading_steers_into_sharp_turn(self) -> None:
        """High-confidence sharp curve heading must not be crushed by opposite offset."""
        ctrl = PIDLaneController(
            kp=50.0,
            ki=0.15,
            kd=2.0,
            heading_weight=2.2,
            min_speed=15.0,
            max_speed=55.0,
            heading_full_confidence=0.50,
            conflict_heading_scale=0.35,
        )
        turn_in = ctrl.compute_command(
            _make_lane(lateral_offset=0.25, heading_error_rad=-0.35, confidence=0.62),
            frame_index=0,
            timestamp_sec=0.0,
        )
        assert turn_in.wheel < 35.0

    def test_steering_speed_gain_slows_sharp_turns_without_affecting_straight(self) -> None:
        base = PIDLaneController(
            kp=50.0,
            min_speed=15.0,
            max_speed=55.0,
            error_speed_gain=0.55,
            steering_speed_gain=0.0,
        )
        corner_slow = PIDLaneController(
            kp=50.0,
            min_speed=15.0,
            max_speed=55.0,
            error_speed_gain=0.85,
            steering_speed_gain=0.55,
        )
        assert corner_slow.compute_command(_make_lane(), 0, 0.0).speed == pytest.approx(
            base.compute_command(_make_lane(), 0, 0.0).speed
        )
        turn = _make_lane(lateral_offset=-0.45, heading_error_rad=-0.10, confidence=0.8)
        assert corner_slow.compute_command(turn, 1, 0.05).speed < base.compute_command(
            turn, 1, 0.05
        ).speed

    def test_curvature_feedforward_and_deadband_steer_and_slow_into_turns(self) -> None:
        base = PIDLaneController(
            kp=50.0,
            ki=0.15,
            kd=2.0,
            min_speed=15.0,
            max_speed=55.0,
            curvature_speed_gain=12.0,
        )
        tuned = PIDLaneController(
            kp=50.0,
            ki=0.15,
            kd=2.0,
            min_speed=15.0,
            max_speed=55.0,
            curvature_speed_gain=340.0,
            k_curvature=7000.0,
            curvature_deadband=0.0014,
            heading_full_confidence=0.50,
        )

        # Small straight-line curvature noise inside deadband leaves steering/speed neutral
        straight_noise = _make_lane(curvature_rad_inv=0.0010, confidence=0.75)
        cmd_straight = tuned.compute_command(straight_noise, 0, 0.0)
        assert cmd_straight.wheel == pytest.approx(50.0)
        assert cmd_straight.speed == pytest.approx(55.0)

        # Positive curvature_rad_inv (left bend in LaneMath convention) steers left and slows
        tuned.reset()
        left_bend = _make_lane(curvature_rad_inv=0.0040, confidence=0.75)
        cmd_left = tuned.compute_command(left_bend, 1, 0.05)
        cmd_base = base.compute_command(left_bend, 1, 0.05)
        assert cmd_left.wheel < 35.0
        assert cmd_left.speed < 25.0
        assert cmd_base.wheel == pytest.approx(50.0)
        assert cmd_left.speed < cmd_base.speed

        # Negative curvature_rad_inv (right bend) steers symmetrically right
        tuned.reset()
        right_bend = _make_lane(curvature_rad_inv=-0.0040, confidence=0.75)
        cmd_right = tuned.compute_command(right_bend, 2, 0.10)
        assert (cmd_right.wheel - 50.0) == pytest.approx(50.0 - cmd_left.wheel)
        assert cmd_right.speed == pytest.approx(cmd_left.speed)

    def test_default_pid_curvature_feedforward_is_disabled_for_sim(self) -> None:
        ctrl = PIDLaneController()
        cmd = ctrl.compute_command(
            _make_lane(curvature_rad_inv=0.005, confidence=1.0),
            frame_index=0,
            timestamp_sec=0.0,
        )
        assert cmd.wheel == pytest.approx(50.0)


class TestPurePursuitController:
    def test_is_driving_controller_and_straight_driving(self) -> None:
        ctrl = PurePursuitController(
            image_width=240.0, image_height=240.0, max_speed=85.0, min_speed=20.0
        )
        assert isinstance(ctrl, DrivingController)

        cmd = ctrl.compute_command(_make_lane(), frame_index=0, timestamp_sec=0.0)
        assert cmd.wheel == pytest.approx(50.0)
        assert cmd.speed == pytest.approx(85.0)

    def test_right_and_left_turn_symmetry(self) -> None:
        ctrl = PurePursuitController(image_width=240.0, image_height=240.0)
        cmd_r = ctrl.compute_command(
            _make_lane(center_x_shift_px=35.0), frame_index=1, timestamp_sec=0.03
        )
        cmd_l = ctrl.compute_command(
            _make_lane(center_x_shift_px=-35.0), frame_index=2, timestamp_sec=0.06
        )

        assert cmd_r.wheel > 50.0
        assert cmd_l.wheel < 50.0
        assert (cmd_r.wheel - 50.0) == pytest.approx(50.0 - cmd_l.wheel)
        assert cmd_r.speed == pytest.approx(cmd_l.speed)

    def test_adaptive_speed_slows_on_large_lateral_target_and_clamps(self) -> None:
        ctrl = PurePursuitController(
            image_width=240.0,
            image_height=240.0,
            wheelbase_m=0.044,
            max_steering_rad=0.1,
            min_speed=20.0,
            max_speed=90.0,
            curvature_speed_gain=0.1,
        )
        straight = ctrl.compute_command(_make_lane(), frame_index=0, timestamp_sec=0.0)
        sharp = ctrl.compute_command(
            _make_lane(center_x_shift_px=200.0), frame_index=1, timestamp_sec=0.03
        )
        reference = PurePursuitController(
            image_width=240.0,
            image_height=240.0,
            wheelbase_m=0.044,
            max_steering_rad=0.1,
            min_speed=20.0,
            max_speed=90.0,
            curvature_speed_gain=0.35,
        ).compute_command(
            _make_lane(center_x_shift_px=200.0),
            frame_index=1,
            timestamp_sec=0.03,
        )
        assert 20.0 <= sharp.speed < straight.speed <= 90.0
        assert sharp.speed > reference.speed
        assert sharp.wheel == pytest.approx(100.0)

    def test_low_confidence_reduces_speed_and_centers_steering(self) -> None:
        ctrl = PurePursuitController(
            min_speed=20.0,
            max_speed=85.0,
            min_confidence=0.3,
            low_confidence_speed=12.0,
        )
        command = ctrl.compute_command(
            _make_lane(confidence=0.1, center_x_shift_px=30.0),
            frame_index=0,
            timestamp_sec=0.0,
        )

        assert command.wheel == pytest.approx(50.0)
        assert command.speed == pytest.approx(12.0)

    def test_lost_lane_empty_centerline_and_reset(self) -> None:
        ctrl = PurePursuitController()
        lost = ctrl.compute_command(
            _make_lane(confidence=0.0, empty_points=True),
            frame_index=0,
            timestamp_sec=0.0,
        )
        assert lost.wheel == pytest.approx(50.0)
        assert lost.speed == pytest.approx(0.0)

        ctrl.reset()
        after_reset = ctrl.compute_command(_make_lane(), frame_index=1, timestamp_sec=0.03)
        assert after_reset.wheel == pytest.approx(50.0)

    def test_empty_centerline_stops_and_one_point_centerline_is_supported(self) -> None:
        ctrl = PurePursuitController()
        missing_path = ctrl.compute_command(
            _make_lane(empty_points=True, confidence=1.0),
            frame_index=0,
            timestamp_sec=0.0,
        )
        single_point = LaneGeometry(
            centerline_points=np.array([[160.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 120.0], dtype=np.float64),
            lateral_offset=0.0,
            heading_error_rad=0.0,
            confidence=1.0,
        )
        single_point_command = ctrl.compute_command(
            single_point, frame_index=1, timestamp_sec=0.03
        )

        assert missing_path.wheel == pytest.approx(50.0)
        assert missing_path.speed == pytest.approx(0.0)
        assert 0.0 <= single_point_command.wheel <= 100.0
        assert 0.0 <= single_point_command.speed <= 100.0

    def test_invalid_configs_and_inputs_raise(self) -> None:
        with pytest.raises(ConfigurationError):
            PIDLaneController(min_speed=80.0, max_speed=40.0)
        with pytest.raises(ConfigurationError):
            PIDLaneController(steering_speed_gain=-0.1)
        with pytest.raises(ConfigurationError):
            PIDLaneController(k_curvature=-10.0)
        with pytest.raises(ConfigurationError):
            PIDLaneController(curvature_deadband=-0.001)
        with pytest.raises(ConfigurationError):
            PIDLaneController(heading_full_confidence=1.2)
        with pytest.raises(ConfigurationError):
            PIDLaneController(conflict_heading_scale=1.5)
        with pytest.raises(ConfigurationError):
            PIDLaneController(conflict_offset_threshold=1.5)
        with pytest.raises(ConfigurationError):
            PIDLaneController(steering_smoothing_alpha=0.0)
        with pytest.raises(ConfigurationError):
            PIDLaneController(steering_smoothing_alpha=1.5)
        with pytest.raises(ConfigurationError):
            PIDLaneController(max_wheel_delta_per_frame=0.0)
        with pytest.raises(ConfigurationError):
            PIDLaneController(max_wheel_delta_per_frame=-5.0)
        with pytest.raises(ConfigurationError):
            PurePursuitController(lookahead_ratio=1.5)

        pid = PIDLaneController()
        with pytest.raises(LaneDetectionError):
            pid.compute_command("not_a_lane", 0, 0.0)  # type: ignore[arg-type]
        with pytest.raises(InvalidControlCommandError):
            pid.compute_command(_make_lane(), -1, 0.0)

    def test_steering_smoothing_and_slew_rate_limiter_damp_oscillation(self) -> None:
        raw_ctrl = PIDLaneController(kp=45.0, ki=0.0, kd=0.0)
        smooth_ctrl = PIDLaneController(
            kp=45.0,
            ki=0.0,
            kd=0.0,
            steering_smoothing_alpha=0.40,
            max_wheel_delta_per_frame=8.0,
        )
        raw_wheels: list[float] = []
        smooth_wheels: list[float] = []
        for idx in range(12):
            offset = 0.6 if idx % 2 == 0 else -0.6
            lane = _make_lane(lateral_offset=offset, confidence=0.9)
            raw_wheels.append(
                raw_ctrl.compute_command(lane, frame_index=idx, timestamp_sec=idx * 0.033).wheel
            )
            smooth_wheels.append(
                smooth_ctrl.compute_command(lane, frame_index=idx, timestamp_sec=idx * 0.033).wheel
            )

        assert float(np.std(smooth_wheels)) < float(np.std(raw_wheels)) * 0.5
        assert np.all(np.abs(np.diff(smooth_wheels)) <= 8.0 + 1e-6)

        # Lost lane clears smoother so recovery starts cleanly without lag.
        lost = smooth_ctrl.compute_command(
            _make_lane(confidence=0.0), frame_index=12, timestamp_sec=12 * 0.033
        )
        assert lost.wheel == pytest.approx(50.0)
        assert lost.speed == pytest.approx(0.0)

    def test_fast_attack_bypasses_smoothing_and_prevents_corner_self_cancellation(
        self,
    ) -> None:
        """Sharp turn / turn-ahead cue must snap immediately to full lock & low speed."""
        import math as _math
        from src.sim.presets import LabControlProfile, TechFPVSimProfile, create_lab_pipeline

        _, _, live_pid, _, kinematics = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        # Verify real-car physical steering angle is calibrated to 19.0 degrees.
        assert _math.degrees(kinematics.max_steering_rad) == pytest.approx(19.0)
        assert TechFPVSimProfile().max_steering_deg == pytest.approx(19.0)
        assert _math.degrees(LabControlProfile().max_steering_rad) == pytest.approx(19.0)

        # Warm up on calm straight so _prev_wheel is ~50.0.
        for idx in range(3):
            straight = _make_lane(lateral_offset=0.0, heading_error_rad=0.0, confidence=0.8)
            cmd = live_pid.compute_command(straight, frame_index=idx, timestamp_sec=idx * 0.04)
            assert abs(cmd.wheel - 50.0) < 2.0

        # Sudden 90-deg left curve with transient low confidence (0.29) and opposing
        # positive bottom lateral_offset (+0.07) + active turn-ahead cue.
        sharp_left = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [110.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=0.07,
            heading_error_rad=-0.31,
            confidence=0.29,
            curvature_rad_inv=0.0045,
            turn_ahead_direction=-0.85,
            turn_ahead_strength=0.90,
        )
        turn_cmd = live_pid.compute_command(sharp_left, frame_index=3, timestamp_sec=0.12)
        # Must bypass EMA/slew-rate and NOT self-cancel: snap immediately to <= 10% & <= 20%.
        assert turn_cmd.wheel <= 10.0
        assert turn_cmd.speed <= 20.0

    def test_turn_coast_holds_sharp_turn_briefly_then_stops_on_sustained_loss(
        self,
    ) -> None:
        """Live Turn Coast holds last sharp turn at low speed for N frames then stops."""
        ctrl = PIDLaneController(
            kp=26.0,
            ki=0.0,
            kd=0.0,
            min_speed=15.0,
            max_speed=55.0,
            turn_ahead_gain=65.0,
            turn_ahead_speed_gain=1.35,
            fast_attack_turn_threshold=0.35,
            turn_coast_max_frames=3,
            turn_coast_speed=15.0,
        )
        sharp_left = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [110.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=-0.2,
            heading_error_rad=-0.4,
            confidence=0.7,
            turn_ahead_direction=-0.9,
            turn_ahead_strength=0.9,
        )
        cmd0 = ctrl.compute_command(sharp_left, frame_index=0, timestamp_sec=0.0)
        assert cmd0.wheel <= 10.0

        lost = _make_lane(confidence=0.0)
        # Next 3 frames coast at last sharp-turn wheel and 15% speed.
        for idx in range(1, 4):
            c = ctrl.compute_command(lost, frame_index=idx, timestamp_sec=idx * 0.04)
            assert c.wheel == pytest.approx(cmd0.wheel)
            assert c.speed == pytest.approx(15.0)

        # Frame 4 exceeds coast window -> immediate full stop.
        stopped = ctrl.compute_command(lost, frame_index=4, timestamp_sec=4 * 0.04)
        assert stopped.wheel == pytest.approx(50.0)
        assert stopped.speed == pytest.approx(0.0)

    def test_conflicting_turn_ahead_is_suppressed_and_corner_heading_boost_locks_curve(
        self,
    ) -> None:
        """Opposing Turn-Ahead on turn exit must never kick wrong way; boost holds curves."""
        from src.sim.presets import create_lab_pipeline

        _, _, live_pid, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        # 1. Turn-exit frame: strong left curve (-0.58 rad) with opposing RIGHT turn-ahead (+0.34).
        exit_left = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [90.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=-0.29,
            heading_error_rad=-0.58,
            confidence=0.95,
            curvature_rad_inv=0.0018,
            turn_ahead_direction=0.34,
            turn_ahead_strength=1.0,
        )
        cmd_exit = live_pid.compute_command(exit_left, frame_index=0, timestamp_sec=0.0)
        assert cmd_exit.wheel <= 25.0
        assert cmd_exit.speed <= 20.0

        # 2. Continuous sharp curve with NO turn-ahead (e.g. second curve): boost snaps to <= 10%.
        cont_curve = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [70.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=-0.08,
            heading_error_rad=-0.93,
            confidence=0.83,
            curvature_rad_inv=0.0028,
            turn_ahead_direction=0.0,
            turn_ahead_strength=0.0,
        )
        cmd_curve = live_pid.compute_command(cont_curve, frame_index=1, timestamp_sec=0.04)
        assert cmd_curve.wheel <= 20.0
        assert cmd_curve.speed <= 20.0

        # 3. Strong left lateral_offset (-0.56) with opposing RIGHT turn-ahead (+1.0)
        # (e.g. dark couch in top-left background): Turn-Ahead must be suppressed -> steer LEFT.
        live_pid.reset()
        offset_conflict = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [115.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=-0.56,
            heading_error_rad=-0.16,
            confidence=0.74,
            curvature_rad_inv=0.0,
            turn_ahead_direction=1.0,
            turn_ahead_strength=0.97,
        )
        cmd_conflict = live_pid.compute_command(offset_conflict, frame_index=2, timestamp_sec=0.08)
        assert cmd_conflict.wheel < 45.0

        # 4. Hairpin entry: negative offset (-0.53) while BOTH heading (+0.26) and
        # Turn-Ahead (+1.0, 0.8) agree RIGHT -> Turn-Ahead must NOT be suppressed -> snap RIGHT.
        live_pid.reset()
        hairpin_right = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [140.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=-0.53,
            heading_error_rad=0.26,
            confidence=0.61,
            curvature_rad_inv=-0.001,
            turn_ahead_direction=1.0,
            turn_ahead_strength=0.80,
        )
        cmd_hairpin = live_pid.compute_command(hairpin_right, frame_index=3, timestamp_sec=0.12)
        assert cmd_hairpin.wheel >= 70.0
        assert cmd_hairpin.speed <= 20.0

    def test_turn_coast_stops_immediately_when_off_mat_and_preserves_inner_boundary_offset(
        self,
    ) -> None:
        """Extended turn_coast must halt immediately if surface_on_mat=False; corner keeps boundary offset."""
        from src.sim.presets import create_lab_pipeline

        _, _, live_pid, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        # 1. Inner-boundary preservation: during a left curve without turn-ahead,
        # a large opposing lateral_offset (+0.50 = close to inner left border) must
        # back off steering more than when centered (0.0).
        centered_turn = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [95.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=0.0,
            heading_error_rad=-0.45,
            confidence=0.80,
        )
        inner_edge_turn = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [95.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=0.50,
            heading_error_rad=-0.45,
            confidence=0.80,
        )
        live_pid.reset()
        cmd_center = live_pid.compute_command(centered_turn, frame_index=0, timestamp_sec=0.0)
        live_pid.reset()
        cmd_inner = live_pid.compute_command(inner_edge_turn, frame_index=0, timestamp_sec=0.0)
        assert cmd_inner.wheel > cmd_center.wheel + 8.0

        # 2. Mat-gated extended turn_coast: coast holds on-mat for 13 frames,
        # but stops immediately on the very first off-mat lost frame.
        live_pid.reset()
        sharp_right = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [160.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=0.2,
            heading_error_rad=0.6,
            confidence=0.75,
            turn_ahead_direction=1.0,
            turn_ahead_strength=0.9,
            surface_on_mat=True,
        )
        cmd_turn = live_pid.compute_command(sharp_right, frame_index=0, timestamp_sec=0.0)
        assert cmd_turn.wheel >= 90.0

        lost_on_mat = LaneGeometry(
            centerline_points=np.empty((0, 2), dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=0.0,
            heading_error_rad=0.0,
            confidence=0.0,
            surface_on_mat=True,
        )
        # Live pipeline disables blind forward turn_coast (turn_coast_max_frames=0)
        # so lost frames halt immediately before crossing the outer hairpin border.
        stopped_live = live_pid.compute_command(
            lost_on_mat, frame_index=1, timestamp_sec=0.04
        )
        assert stopped_live.wheel == pytest.approx(50.0)
        assert stopped_live.speed == pytest.approx(0.0)

        # Explicitly enabled turn_coast still respects the surface_on_mat gate.
        coasting_pid = PIDLaneController(
            kp=26.0,
            heading_weight=0.9,
            min_speed=15.0,
            max_speed=38.0,
            turn_ahead_gain=30.0,
            turn_coast_max_frames=3,
            turn_coast_speed=15.0,
        )
        cmd_c = coasting_pid.compute_command(sharp_right, frame_index=0, timestamp_sec=0.0)
        for idx in range(1, 4):
            c = coasting_pid.compute_command(
                lost_on_mat, frame_index=idx, timestamp_sec=idx * 0.04
            )
            assert c.wheel == pytest.approx(cmd_c.wheel)
            assert c.speed == pytest.approx(15.0)
        stopped_after_budget = coasting_pid.compute_command(
            lost_on_mat, frame_index=4, timestamp_sec=4 * 0.04
        )
        assert stopped_after_budget.speed == pytest.approx(0.0)

        # Off-mat lost frame stops immediately even when turn_coast is enabled.
        coasting_pid.reset()
        coasting_pid.compute_command(sharp_right, frame_index=0, timestamp_sec=0.0)
        lost_off_mat = LaneGeometry(
            centerline_points=np.empty((0, 2), dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=0.0,
            heading_error_rad=0.0,
            confidence=0.0,
            surface_on_mat=False,
        )
        stopped_off_mat = coasting_pid.compute_command(
            lost_off_mat, frame_index=1, timestamp_sec=0.04
        )
        assert stopped_off_mat.wheel == pytest.approx(50.0)
        assert stopped_off_mat.speed == pytest.approx(0.0)

    def test_speed_profile_off_by_default_has_zero_behavior_change(self) -> None:
        """With speed_profile_enabled=False (default), corridor d_forward/bend_strength do not alter commands."""
        from src.sim.presets import create_lab_pipeline

        _, _, pid_a, _, _ = create_lab_pipeline((640, 360), use_blackhat_dark_filter=True)
        _, _, pid_b, _, _ = create_lab_pipeline((640, 360), use_blackhat_dark_filter=True)
        lane_plain = _make_lane(lateral_offset=0.08, heading_error_rad=0.05, confidence=0.95)
        lane_with_corridor = LaneGeometry(
            centerline_points=lane_plain.centerline_points,
            poly_coeffs=lane_plain.poly_coeffs,
            lateral_offset=lane_plain.lateral_offset,
            heading_error_rad=lane_plain.heading_error_rad,
            confidence=lane_plain.confidence,
            d_forward=0.85,
            bend_strength=0.10,
        )
        for i in range(5):
            ca = pid_a.compute_command(lane_plain, frame_index=i, timestamp_sec=i * 0.04)
            cb = pid_b.compute_command(
                lane_with_corridor, frame_index=i, timestamp_sec=i * 0.04
            )
            assert cb.wheel == pytest.approx(ca.wheel)
            assert cb.speed == pytest.approx(ca.speed)
            assert pid_b.last_speed_zone == "off"

    def test_speed_profile_3_zones_confirm_open_curve_medium_and_zero_frame_brake(
        self,
    ) -> None:
        """Verify Boost after 3 straight frames (above max_speed=38), Medium on open curve, and 0-frame Base exit."""
        from src.sim.presets import create_lab_pipeline

        _, _, pid, _, _ = create_lab_pipeline((640, 360), use_blackhat_dark_filter=True)
        pid.configure_speed_profile(
            enabled=True,
            straight_boost_speed=45.0,
            medium_cruise_speed=26.0,
            pre_corner_brake_frames=0,
        )

        def _geom(
            *,
            offset: float = 0.0,
            heading: float = 0.0,
            d_fwd: float = 0.80,
            bend: float = 0.0,
        ) -> LaneGeometry:
            return LaneGeometry(
                centerline_points=np.array([[120.0, 239.0], [120.0, 120.0]], dtype=np.float64),
                poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
                lateral_offset=offset,
                heading_error_rad=heading,
                confidence=0.95,
                d_forward=d_fwd,
                bend_strength=bend,
            )

        # Frames 0 & 1: straight, not yet 3 consecutive -> Medium Cruise (26%).
        c0 = pid.compute_command(_geom(), frame_index=0, timestamp_sec=0.00)
        c1 = pid.compute_command(_geom(), frame_index=1, timestamp_sec=0.04)
        assert c0.speed == pytest.approx(26.0)
        assert c1.speed == pytest.approx(26.0)
        assert pid.last_speed_zone == "medium"

        # Frame 2 (3rd consecutive straight frame): Straight Boost (45% > max_speed=38%!).
        c2 = pid.compute_command(_geom(), frame_index=2, timestamp_sec=0.08)
        assert c2.speed == pytest.approx(45.0)
        assert pid.last_speed_zone == "boost"

        # Open wide curve: d_forward >= 0.65 and bend < 0.65 with moderate steering
        # (ramp 3 frames past max_wheel_delta=8.5 so |wheel - 50| reaches ~17..24, < 35)
        # stays in Medium Cruise (26%) instead of dropping to 15%.
        c_open = c2
        for k in range(3):
            c_open = pid.compute_command(
                _geom(offset=0.55, heading=0.18, d_fwd=0.72, bend=0.20),
                frame_index=3 + k,
                timestamp_sec=(3 + k) * 0.04,
            )
            assert c_open.speed == pytest.approx(26.0)
            assert pid.last_speed_zone == "medium"
        assert 14.0 <= abs(c_open.wheel - 50.0) < 35.0

        # Re-enter Boost (3 straight frames after wheel settles back near 50), then hit
        # a sudden wall (d_forward < 0.50): must drop to Base 15% in 0 frames!
        t_idx = 6
        c_b = c_open
        for _ in range(8):
            c_b = pid.compute_command(
                _geom(), frame_index=t_idx, timestamp_sec=t_idx * 0.04
            )
            t_idx += 1
        assert c_b.speed == pytest.approx(45.0)
        c_wall = pid.compute_command(
            _geom(d_fwd=0.45, bend=0.10), frame_index=t_idx, timestamp_sec=t_idx * 0.04
        )
        t_idx += 1
        assert c_wall.speed == pytest.approx(15.0)
        assert pid.last_speed_zone == "base"

        # Also check 0-frame exit on bend_strength >= 0.65.
        for _ in range(3):
            pid.compute_command(_geom(), frame_index=t_idx, timestamp_sec=t_idx * 0.04)
            t_idx += 1
        c_bend = pid.compute_command(
            _geom(d_fwd=0.75, bend=0.70), frame_index=t_idx, timestamp_sec=t_idx * 0.04
        )
        t_idx += 1
        assert c_bend.speed == pytest.approx(15.0)
        assert pid.last_speed_zone == "base"

        # Optional pre_corner_brake_frames=2 emits 0% for 2 frames on sharp drop from >35%.
        pid.configure_speed_profile(pre_corner_brake_frames=2)
        c_fast = c_bend
        for _ in range(3):
            c_fast = pid.compute_command(
                _geom(), frame_index=t_idx, timestamp_sec=t_idx * 0.04
            )
            t_idx += 1
        assert c_fast.speed == pytest.approx(45.0)
        c_brk1 = pid.compute_command(
            _geom(d_fwd=0.40), frame_index=t_idx, timestamp_sec=t_idx * 0.04
        )
        t_idx += 1
        c_brk2 = pid.compute_command(
            _geom(d_fwd=0.40), frame_index=t_idx, timestamp_sec=t_idx * 0.04
        )
        t_idx += 1
        c_after = pid.compute_command(
            _geom(d_fwd=0.40), frame_index=t_idx, timestamp_sec=t_idx * 0.04
        )
        assert c_brk1.speed == pytest.approx(0.0)
        assert c_brk2.speed == pytest.approx(0.0)
        assert c_after.speed == pytest.approx(15.0)
