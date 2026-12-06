"""Unit tests for src/geom (PerspectiveTransformer, LaneMath, BicycleKinematicsModel)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.core import (
    ConfigurationError,
    ControlCommand,
    InvalidFrameError,
    LaneDetectionError,
    SimulationBoundsError,
    VehicleState,
)
from src.geom import BicycleKinematicsModel, LaneMath, PerspectiveTransformer


class TestPerspectiveTransformer:
    def test_points_round_trip_fpv_bev_fpv(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(
            frame_width=640, frame_height=480, bev_size=(320, 480)
        )
        fpv_pts = np.array(
            [
                [160.0, 400.0],
                [320.0, 350.0],
                [480.0, 400.0],
                [260.0, 280.0],
            ],
            dtype=np.float64,
        )
        bev_pts = transformer.points_to_bev(fpv_pts)
        recovered = transformer.points_to_fpv(bev_pts)
        assert bev_pts.shape == (4, 2)
        assert np.allclose(recovered, fpv_pts, atol=1e-3)

    def test_empty_points_returns_empty_array(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        empty = np.empty((0, 2), dtype=np.float64)
        out_bev = transformer.points_to_bev(empty)
        out_fpv = transformer.points_to_fpv(empty)
        assert out_bev.shape == (0, 2)
        assert out_fpv.shape == (0, 2)

    def test_warp_image_to_bev_and_back(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(
            frame_width=320, frame_height=240, bev_size=(200, 240)
        )
        fpv_img = np.zeros((240, 320, 3), dtype=np.uint8)
        fpv_img[160:220, 120:200] = (0, 255, 255)

        bev_img = transformer.warp_to_bev(fpv_img)
        assert bev_img.shape == (240, 200, 3)
        assert np.any(bev_img > 0)

        reprojected = transformer.warp_to_fpv(bev_img, (320, 240))
        assert reprojected.shape == (240, 320, 3)
        assert np.any(reprojected > 0)

    def test_matrix_properties_return_defensive_copies(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        m1 = transformer.matrix
        m1[:] = 0.0
        assert not np.allclose(transformer.matrix, 0.0)

    def test_collinear_points_raise_configuration_error(self) -> None:
        collinear_src = np.array(
            [[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [50.0, 100.0]], dtype=np.float32
        )
        dst = np.array(
            [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], dtype=np.float32
        )
        with pytest.raises(ConfigurationError):
            PerspectiveTransformer(collinear_src, dst, bev_size=(100, 100))

    def test_duplicate_dst_points_and_invalid_normalized_config_raise(self) -> None:
        src = np.array(
            [[10.0, 200.0], [310.0, 200.0], [220.0, 120.0], [100.0, 120.0]],
            dtype=np.float32,
        )
        dup_dst = np.array(
            [[0.0, 100.0], [0.0, 100.0], [100.0, 0.0], [0.0, 0.0]], dtype=np.float32
        )
        with pytest.raises(ConfigurationError):
            PerspectiveTransformer(src, dup_dst, bev_size=(100, 100))

        collinear_norm = np.array(
            [[0.1, 0.5], [0.5, 0.5], [0.9, 0.5], [0.3, 0.2]], dtype=np.float32
        )
        with pytest.raises(ConfigurationError):
            PerspectiveTransformer.from_normalized(320, 240, src_norm=collinear_norm)

        with pytest.raises(ConfigurationError):
            PerspectiveTransformer.from_normalized(320, 240, dst_margin_ratio=0.45)

    def test_invalid_warp_image_raises_invalid_frame_error(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        with pytest.raises(InvalidFrameError):
            transformer.warp_to_bev(np.zeros((0, 10, 3), dtype=np.uint8))


class TestLaneMath:
    def test_fit_quadratic_and_evaluate_vectorized(self) -> None:
        ys = np.linspace(50.0, 230.0, 25)
        true_coeffs = np.array([0.002, -0.4, 180.0])
        xs = np.polyval(true_coeffs, ys)
        pts = np.column_stack((xs, ys))

        fitted = LaneMath.fit_polynomial(pts, degree=2)
        assert np.allclose(fitted, true_coeffs, atol=1e-6)

        sampled = LaneMath.sample_centerline(fitted, y_start=230.0, y_end=50.0, num_points=15)
        assert sampled.shape == (15, 2)
        assert np.allclose(sampled[:, 0], LaneMath.evaluate_x(fitted, sampled[:, 1]))

    def test_fit_errors_on_insufficient_or_degenerate_points(self) -> None:
        with pytest.raises(LaneDetectionError):
            LaneMath.fit_polynomial(np.array([[100.0, 10.0], [105.0, 20.0]]), degree=2)
        with pytest.raises(LaneDetectionError):
            LaneMath.fit_polynomial(
                np.array([[100.0, 50.0], [120.0, 50.0], [140.0, 50.0]]), degree=2
            )

    def test_lateral_offset_signs_and_clamping(self) -> None:
        # Straight vertical lane centered at x=160 in a 320px image
        centered = np.array([0.0, 0.0, 160.0])
        assert LaneMath.compute_lateral_offset(centered, 180.0, 320.0) == pytest.approx(0.0)

        # Lane right of center (x=240 in 320px -> (240-160)/160 = +0.5)
        right_lane = np.array([0.0, 0.0, 240.0])
        assert LaneMath.compute_lateral_offset(right_lane, 180.0, 320.0) == pytest.approx(0.5)

        # Lane left of center (x=80 in 320px -> (80-160)/160 = -0.5)
        left_lane = np.array([0.0, 0.0, 80.0])
        assert LaneMath.compute_lateral_offset(left_lane, 180.0, 320.0) == pytest.approx(-0.5)

        # Far outside -> clamped to [-1.0, 1.0]
        far_right = np.array([0.0, 0.0, 500.0])
        assert LaneMath.compute_lateral_offset(
            far_right, 180.0, 320.0, half_lane_width_px=60.0
        ) == pytest.approx(1.0)

    def test_heading_error_and_curvature_signs(self) -> None:
        # Vertical lane -> zero heading error and zero curvature
        vertical = np.array([0.0, 0.0, 160.0])
        assert LaneMath.compute_heading_error(vertical, 150.0) == pytest.approx(0.0)
        assert LaneMath.compute_curvature(vertical, 150.0) == pytest.approx(0.0)

        # Tilting right ahead: smaller y -> larger x => dx/dy < 0 => positive heading error
        tilting_right = np.array([0.0, -0.5, 200.0])
        assert LaneMath.compute_heading_error(tilting_right, 100.0) == pytest.approx(
            math.atan(0.5)
        )

        # Tilting left ahead: dx/dy > 0 => negative heading error
        tilting_left = np.array([0.0, 0.5, 100.0])
        assert LaneMath.compute_heading_error(tilting_left, 100.0) == pytest.approx(
            -math.atan(0.5)
        )

        # Curving right ahead: x(y) = -0.01*y^2 + ... => d2x/dy2 < 0 => curvature > 0
        curve_right = np.array([-0.01, 0.0, 200.0])
        assert LaneMath.compute_curvature(curve_right, 0.0) == pytest.approx(0.02)

    def test_merge_lane_lines_dual_and_single_boundary_extrapolation(self) -> None:
        ys = np.linspace(100.0, 200.0, 11)
        left = np.array([0.0, 0.0, 100.0])
        right = np.array([0.0, 0.0, 220.0])

        dual_pts, ext_dual = LaneMath.merge_lane_lines(left, right, ys, lane_width_px=120.0)
        assert ext_dual is False
        assert np.allclose(dual_pts[:, 0], 160.0)

        left_only, ext_left = LaneMath.merge_lane_lines(left, None, ys, lane_width_px=120.0)
        assert ext_left is True
        assert np.allclose(left_only[:, 0], 160.0)

        right_only, ext_right = LaneMath.merge_lane_lines(None, right, ys, lane_width_px=120.0)
        assert ext_right is True
        assert np.allclose(right_only[:, 0], 160.0)

        with pytest.raises(LaneDetectionError):
            LaneMath.merge_lane_lines(None, None, ys, lane_width_px=120.0)

    def test_analyze_centerline_returns_lane_geometry(self) -> None:
        math_helper = LaneMath(degree=2, lookahead_ratio=0.75, half_lane_width_px=80.0)
        ys = np.linspace(120.0, 239.0, 20)
        xs = np.full_like(ys, 200.0)  # +40px right of 160px center -> +0.5 offset
        geom = math_helper.analyze_centerline(
            np.column_stack((xs, ys)), image_width=320, image_height=240, confidence=0.9
        )
        assert geom.lateral_offset == pytest.approx(0.5)
        assert geom.heading_error_rad == pytest.approx(0.0)
        assert geom.confidence == pytest.approx(0.9)

    def test_empty_y_coords_handling_in_evaluate_and_merge(self) -> None:
        coeffs = np.array([0.0, 1.0, 100.0])
        empty_y = np.empty((0,), dtype=np.float64)
        evaluated = LaneMath.evaluate_x(coeffs, empty_y)
        assert evaluated.shape == (0,)
        assert evaluated.dtype == np.float64

        with pytest.raises(LaneDetectionError):
            LaneMath.merge_lane_lines(coeffs, None, empty_y, lane_width_px=100.0)


class TestBicycleKinematicsModel:
    def test_straight_motion_advances_along_heading(self) -> None:
        model = BicycleKinematicsModel(
            wheelbase_m=0.12,
            max_speed_mps=2.0,
            steering_tau_sec=0.0,
            speed_tau_sec=0.0,
        )
        state = VehicleState(x=0.0, y=0.0, heading_rad=0.0, velocity_mps=2.0)
        cmd = ControlCommand(wheel=50.0, speed=100.0)

        next_state = model.step(state, cmd, dt_sec=0.5)
        assert next_state.x == pytest.approx(1.0)
        assert next_state.y == pytest.approx(0.0, abs=1e-9)
        assert next_state.heading_rad == pytest.approx(0.0)
        assert next_state.timestamp_sec == pytest.approx(0.5)

    def test_right_and_left_steering_directions(self) -> None:
        model = BicycleKinematicsModel(
            wheelbase_m=0.12,
            max_steering_rad=math.radians(30.0),
            max_speed_mps=1.0,
            steering_tau_sec=0.0,
            speed_tau_sec=0.0,
        )
        start = VehicleState(x=0.0, y=0.0, heading_rad=0.0, velocity_mps=1.0)

        # wheel > 50 turns right -> heading decreases, y becomes negative
        right_state = model.step(start, ControlCommand(wheel=80.0, speed=100.0), dt_sec=0.1)
        assert right_state.heading_rad < 0.0
        assert right_state.y < 0.0

        # wheel < 50 turns left -> heading increases, y becomes positive
        left_state = model.step(start, ControlCommand(wheel=20.0, speed=100.0), dt_sec=0.1)
        assert left_state.heading_rad > 0.0
        assert left_state.y > 0.0

    def test_first_order_actuator_lag_smooths_response(self) -> None:
        model = BicycleKinematicsModel(
            max_speed_mps=2.0, steering_tau_sec=0.1, speed_tau_sec=0.1
        )
        state = VehicleState(x=0.0, y=0.0, heading_rad=0.0, velocity_mps=0.0)
        cmd = ControlCommand(wheel=100.0, speed=100.0)

        step1 = model.step(state, cmd, dt_sec=0.05)
        assert 0.0 < step1.velocity_mps < 2.0
        assert -model.max_steering_rad < step1.steering_angle_rad < 0.0

    def test_angle_normalization_wraps_to_pi(self) -> None:
        assert BicycleKinematicsModel.normalize_angle(3.0 * math.pi) == pytest.approx(
            math.pi
        )
        assert BicycleKinematicsModel.normalize_angle(-1.5 * math.pi) == pytest.approx(
            0.5 * math.pi
        )

    def test_invalid_kinematics_params_or_dt_raise(self) -> None:
        with pytest.raises(ConfigurationError):
            BicycleKinematicsModel(wheelbase_m=0.0)
        with pytest.raises(ConfigurationError):
            BicycleKinematicsModel(max_steering_rad=math.pi / 2.0)

        model = BicycleKinematicsModel()
        state = VehicleState(x=0.0, y=0.0, heading_rad=0.0, velocity_mps=0.0)
        cmd = ControlCommand.stop()
        with pytest.raises(SimulationBoundsError):
            model.step(state, cmd, dt_sec=0.0)
        with pytest.raises(SimulationBoundsError):
            model.step(state, cmd, dt_sec=-0.1)

    def test_extreme_steering_and_zero_speed_edge_cases(self) -> None:
        model = BicycleKinematicsModel(
            wheelbase_m=0.12,
            max_steering_rad=math.radians(30.0),
            max_speed_mps=2.5,
            steering_tau_sec=0.0,
            speed_tau_sec=0.0,
        )
        stationary = VehicleState(x=1.0, y=2.0, heading_rad=0.2, velocity_mps=0.0)
        full_right_stop = ControlCommand(wheel=100.0, speed=0.0)
        next_stationary = model.step(stationary, full_right_stop, dt_sec=0.1)
        assert next_stationary.x == pytest.approx(1.0)
        assert next_stationary.y == pytest.approx(2.0)
        assert next_stationary.heading_rad == pytest.approx(0.2)
        assert next_stationary.velocity_mps == pytest.approx(0.0)
        assert next_stationary.steering_angle_rad == pytest.approx(-math.radians(30.0))

        full_left_max = ControlCommand(wheel=0.0, speed=100.0)
        steer_target, speed_target = model.command_to_targets(full_left_max)
        assert steer_target == pytest.approx(math.radians(30.0))
        assert speed_target == pytest.approx(2.5)
