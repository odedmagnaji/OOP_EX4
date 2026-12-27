"""Tests for dark_on_light vision, 100x70cm lab track presets, and closed-loop runs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.control import PIDLaneController
from src.core import ConfigurationError, FramePacket, LaneGeometry, RaceMetrics
from src.geom import LaneMath, PerspectiveTransformer
from src.sim import (
    AutonomousSimRunner,
    FPVCameraRenderer,
    FPVSimulator,
    LabControlProfile,
    RaceTrackMap,
    TechFPVSimProfile,
    create_lab_pipeline,
)
from src.vision import ClassicalLaneDetector, LaneImagePreprocessor


def _segments_intersect(
    a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray
) -> bool:
    """Return True if closed line segments [a1, a2] and [b1, b2] intersect."""

    def _ccw(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        return float((p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0]))

    d1 = _ccw(b1, b2, a1)
    d2 = _ccw(b1, b2, a2)
    d3 = _ccw(a1, a2, b1)
    d4 = _ccw(a1, a2, b2)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _tightest_curve_pose(track: RaceTrackMap) -> tuple[int, np.ndarray, float]:
    """Return the sampled centerline pose with the highest discrete curvature."""
    points = track.centerline_points_m
    segments = np.roll(points, -1, axis=0) - points
    next_segments = np.roll(segments, -1, axis=0)
    cross = (
        segments[:, 0] * next_segments[:, 1]
        - segments[:, 1] * next_segments[:, 0]
    )
    dot = np.einsum("ij,ij->i", segments, next_segments)
    curvature = np.abs(np.arctan2(cross, dot)) / np.maximum(
        np.linalg.norm(segments, axis=1), 1e-12
    )
    index = int(np.argmax(curvature))
    heading = float(np.arctan2(segments[index, 1], segments[index, 0]))
    return index, points[index], heading


def _project_forward_centerline_to_bev(
    track: RaceTrackMap,
    profile: TechFPVSimProfile,
    pose_index: int,
    frame_size: tuple[int, int],
    transformer: PerspectiveTransformer,
    far_field_crop_ratio: float,
) -> np.ndarray:
    """Project visible forward centerline samples through the simulated camera."""
    points = track.centerline_points_m
    segments = np.roll(points, -1, axis=0) - points
    pose = points[pose_index]
    heading = float(np.arctan2(segments[pose_index, 1], segments[pose_index, 0]))
    forward = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    right = np.array([np.sin(heading), -np.cos(heading)], dtype=np.float64)
    world_quad = np.vstack(
        [
            pose + profile.near_dist_m * forward - profile.half_fov_width_m * right,
            pose + profile.near_dist_m * forward + profile.half_fov_width_m * right,
            pose + profile.far_dist_m * forward + profile.half_fov_width_m * right,
            pose + profile.far_dist_m * forward - profile.half_fov_width_m * right,
        ]
    )
    width, height = frame_size
    fpv_quad = np.array(
        [
            [0.10 * width, 0.95 * height],
            [0.90 * width, 0.95 * height],
            [0.68 * width, 0.55 * height],
            [0.32 * width, 0.55 * height],
        ],
        dtype=np.float32,
    )
    tex_quad = track.world_to_texture(world_quad).astype(np.float32)
    homography = cv2.getPerspectiveTransform(tex_quad, fpv_quad)
    indices = (pose_index + np.arange(points.shape[0])) % points.shape[0]
    arc_lengths = np.cumsum(
        np.linalg.norm(segments[indices], axis=1)
    )
    forward_points = points[indices[arc_lengths <= profile.far_dist_m]]
    if forward_points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    texture_points = track.world_to_texture(forward_points).astype(
        np.float32
    ).reshape(-1, 1, 2)
    fpv_points = cv2.perspectiveTransform(texture_points, homography).reshape(-1, 2)
    bev_points = transformer.points_to_bev(fpv_points)
    min_y = int(round(transformer.bev_size[1] * far_field_crop_ratio))
    visible = (
        (bev_points[:, 0] >= 0.20 * transformer.bev_size[0])
        & (bev_points[:, 0] <= 0.80 * transformer.bev_size[0])
        & (bev_points[:, 1] >= min_y)
        & (bev_points[:, 1] <= transformer.bev_size[1] - 1)
    )
    return bev_points[visible]


def _run_lab_closed_loop(
    preset: str,
    *,
    control_profile: LabControlProfile,
    max_sim_sec: float = 25.0,
) -> tuple[RaceMetrics, np.ndarray | None, float]:
    """Run the 320x240 lab-track simulator and return final normalized progress."""
    profile = TechFPVSimProfile()
    track = RaceTrackMap(track_preset=preset, distractors=True)  # type: ignore[arg-type]
    camera = FPVCameraRenderer.from_tech_fpv(
        track, profile=profile, frame_size=(320, 240)
    )
    _, detector, controller, renderer, kinematics = create_lab_pipeline(
        (320, 240), profile=control_profile
    )
    simulator = FPVSimulator(
        track=track,
        camera=camera,
        kinematics=kinematics,
        fps=profile.fps,
        max_sim_sec=max_sim_sec,
    )
    runner = AutonomousSimRunner(
        simulator=simulator,
        detector=detector,
        controller=controller,
        renderer=renderer,
        target_laps=1,
        max_sim_sec=max_sim_sec,
    )
    metrics, preview = runner.run(preview_frame_index=30)
    progress = track.lap_progress(simulator.state.x, simulator.state.y)
    return (metrics, preview, progress)


class TestDarkOnLightVision:
    def test_1280_frame_rejects_wide_dark_floor_and_keeps_centerline(self) -> None:
        frame_width, frame_height = (1280, 720)
        profile = LabControlProfile(far_field_crop_ratio=0.0)
        transformer, detector, _, _, _ = create_lab_pipeline(
            (frame_width, frame_height),
            profile=profile,
            edge_crop_ratio=0.0,
            use_blackhat_dark_filter=True,
        )
        image = np.full((frame_height, frame_width, 3), 245, dtype=np.uint8)
        image[:, :260] = (59, 45, 33)

        roi_top = 0.58
        roi_bottom = 0.95
        for lane_fraction in (0.30, 0.50, 0.70):
            top_left = 0.32 + lane_fraction * (0.68 - 0.32)
            bottom_left = 0.10 + lane_fraction * (0.90 - 0.10)
            points = np.array(
                [
                    [round(top_left * frame_width), round(roi_top * frame_height)],
                    [round(bottom_left * frame_width), round(roi_bottom * frame_height)],
                ],
                dtype=np.int32,
            )
            cv2.line(
                image,
                tuple(points[0]),
                tuple(points[1]),
                (33, 5, 5),
                thickness=28,
            )

        line_hsv = cv2.cvtColor(
            image[600:601, 640:641], cv2.COLOR_BGR2HSV
        )[0, 0]
        assert int(line_hsv[1]) > 200
        assert int(line_hsv[2]) <= 85

        identity_quad = np.array(
            [
                [0.0, 0.0],
                [frame_width - 1.0, 0.0],
                [frame_width - 1.0, frame_height - 1.0],
                [0.0, frame_height - 1.0],
            ],
            dtype=np.float32,
        )
        identity_transformer = PerspectiveTransformer(
            identity_quad, identity_quad, (frame_width, frame_height)
        )
        mask_preprocessor = LaneImagePreprocessor(
            identity_transformer,
            track_mode="dark_on_light",
            use_blackhat_dark_filter=True,
            edge_crop_ratio=0.0,
        )
        mask = mask_preprocessor.preprocess(
            FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        )
        assert int(np.count_nonzero(mask[:, :320])) == 0
        assert int(np.count_nonzero(mask[600:700, 350:480])) > 1000
        assert int(np.count_nonzero(mask[600:700, 600:680])) > 1000
        assert int(np.count_nonzero(mask[600:700, 800:930])) > 1000
        assert int(np.count_nonzero(mask[600, 500:610])) == 0
        assert int(np.count_nonzero(mask[600, 680:790])) == 0

        wide_line_image = np.full_like(image, 245)
        wide_line_image[:, :260] = (59, 45, 33)
        cv2.line(
            wide_line_image,
            (640, 450),
            (640, 719),
            (33, 5, 5),
            thickness=43,
        )
        wide_line_mask = mask_preprocessor.preprocess(
            FramePacket(image=wide_line_image, frame_index=1, timestamp_sec=0.1)
        )
        assert int(np.count_nonzero(wide_line_mask[600:700, 610:670])) > 1000
        assert int(np.count_nonzero(wide_line_mask[:, :320])) == 0

        warped_preprocessor = LaneImagePreprocessor(
            transformer,
            track_mode="dark_on_light",
            use_blackhat_dark_filter=True,
            edge_crop_ratio=0.0,
        )
        warped_mask = warped_preprocessor.preprocess(
            FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        )
        assert int(np.count_nonzero(warped_mask[:, :70])) == 0
        assert int(np.count_nonzero(warped_mask[200, 95:117])) == 0
        assert int(np.count_nonzero(warped_mask[200, 123:147])) == 0

        geometry = detector.detect(
            FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        )
        command = PIDLaneController().compute_command(
            geometry, frame_index=0, timestamp_sec=0.0
        )

        assert geometry.confidence > 0.7
        assert geometry.lateral_offset == pytest.approx(0.0, abs=0.08)
        assert command.wheel == pytest.approx(50.0, abs=5.0)
        assert transformer.bev_size == profile.bev_size
        top_roi_point = transformer.points_to_bev(
            np.array([[frame_width / 2.0, roi_top * frame_height]])
        )
        assert top_roi_point[0, 1] == pytest.approx(0.0, abs=1.0)

    @pytest.mark.parametrize("bg_bgr", [(242, 242, 240), (195, 175, 232)])
    def test_dark_on_light_rejects_blue_sign_glare_and_smudges(
        self, bg_bgr: tuple[int, int, int]
    ) -> None:
        transformer = PerspectiveTransformer.from_normalized(
            320, 240, dst_margin_ratio=0.20, bev_size=(240, 240)
        )
        preprocessor = LaneImagePreprocessor(
            transformer,
            track_mode="dark_on_light",
            min_component_area=20,
            edge_crop_ratio=0.04,
            camera_matrix=None,
            dist_coeffs=None,
        )

        # Synthetic BEV-like light mat with two black borders, blue sign, glare, and tiny smudge
        bev = np.full((240, 240, 3), bg_bgr, dtype=np.uint8)
        cv2.line(bev, (75, 0), (75, 239), (18, 18, 18), thickness=5)
        cv2.line(bev, (165, 0), (165, 239), (18, 18, 18), thickness=5)
        # Blue distractor rectangle in center
        cv2.rectangle(bev, (105, 80), (135, 120), (210, 90, 20), thickness=-1)
        # Bright glare patch
        cv2.circle(bev, (120, 170), 16, (255, 255, 255), thickness=-1)
        # Tiny 2x2 marker smudge
        bev[40:42, 120:122] = (20, 20, 20)

        mask = preprocessor.extract_mask(bev)
        assert int(np.count_nonzero(mask[:, 72:79])) > 150
        assert int(np.count_nonzero(mask[:, 162:169])) > 150
        # Blue sign, glare, tiny smudge, and cropped edges must be suppressed
        assert int(np.count_nonzero(mask[85:115, 110:130])) == 0
        assert int(np.count_nonzero(mask[160:180, 110:130])) == 0
        assert int(np.count_nonzero(mask[38:44, 118:124])) == 0
        assert int(np.count_nonzero(mask[:, :8])) == 0

    def test_border_fusion_reconstructs_centerline_without_dashed_center(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(
            320, 240, dst_margin_ratio=0.20, bev_size=(240, 240)
        )
        bev = np.full((240, 240, 3), (240, 240, 240), dtype=np.uint8)
        # Only left & right black borders (shifted +20px right -> +0.25 offset), no dashed center
        cv2.line(bev, (100, 0), (100, 239), (18, 18, 18), thickness=5)
        cv2.line(bev, (180, 0), (180, 239), (18, 18, 18), thickness=5)

        fpv = cv2.warpPerspective(
            bev,
            transformer.inverse_matrix,
            (320, 240),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(240, 240, 240),
        )
        fpv[:125, :] = (210, 212, 216)

        preprocessor = LaneImagePreprocessor(
            transformer,
            track_mode="dark_on_light",
            min_component_area=15,
            edge_crop_ratio=0.02,
        )
        detector = ClassicalLaneDetector(
            preprocessor,
            LaneMath(degree=2, lookahead_ratio=0.72, half_lane_width_px=80.0),
            lane_width_px=80.0,
            use_border_fusion=True,
        )
        geom = detector.detect(FramePacket(image=fpv, frame_index=0, timestamp_sec=0.0))
        assert geom.confidence > 0.5
        assert geom.is_extrapolated is False
        assert geom.lateral_offset == pytest.approx(0.25, abs=0.10)

    def test_border_peak_pair_prefers_nominal_width_over_outer_border(self) -> None:
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        image = np.full((240, 240, 3), (240, 240, 240), dtype=np.uint8)
        for x in (80, 140, 180):
            cv2.line(image, (x, 0), (x, 239), (18, 18, 18), thickness=5)

        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer, track_mode="dark_on_light", edge_crop_ratio=0.0
            ),
            LaneMath(degree=2, lookahead_ratio=0.78, half_lane_width_px=30.0),
            window_margin_px=12,
            min_lane_pixels=18,
            lane_width_px=60.0,
            min_lane_separation_px=27,
            use_border_fusion=True,
        )
        geometry = detector.detect(
            FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        )

        assert geometry.confidence > 0.8
        assert geometry.lateral_offset == pytest.approx(-1.0 / 3.0, abs=0.08)

    def test_single_right_border_near_dark_floor_extrapolates_left_onto_track(
        self,
    ) -> None:
        """A single right border left of midpoint must not extrapolate onto dark floor."""
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        # White foamboard (~155) on left, dark grey tile floor (~82) on right
        image = np.full((240, 240, 3), (155, 155, 155), dtype=np.uint8)
        image[:, 118:] = (82, 82, 82)
        # Right solid black border at x=92 (< midpoint 120) with a 20px white margin
        cv2.line(image, (92, 0), (92, 239), (15, 15, 15), thickness=5)
        # Step-edge artifact right at the foamboard-to-floor drop-off (x=118)
        cv2.line(image, (118, 0), (118, 239), (25, 25, 25), thickness=3)

        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer,
                track_mode="dark_on_light",
                use_blackhat_dark_filter=True,
                edge_crop_ratio=0.0,
            ),
            LaneMath(degree=2, lookahead_ratio=0.65, half_lane_width_px=66.0),
            window_margin_px=16,
            min_lane_pixels=18,
            lane_width_px=78.0,
            min_lane_separation_px=35,
            use_border_fusion=True,
        )
        geometry = detector.detect(
            FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        )
        command = PIDLaneController(kp=50.0, heading_weight=2.2).compute_command(
            geometry, frame_index=0, timestamp_sec=0.0
        )

        assert geometry.confidence > 0.5
        assert geometry.left_points is None
        assert geometry.right_points is not None
        assert geometry.lateral_offset < -0.5
        assert command.wheel < 35.0

    def test_border_pair_rejects_dark_floor_interior(self) -> None:
        """Candidate border pairs whose interior lies on dark off-board floor are rejected."""
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        image = np.full((240, 240, 3), (155, 155, 155), dtype=np.uint8)
        image[:, 135:] = (78, 78, 78)
        # Real left and right borders on bright foamboard (width=76px)
        cv2.line(image, (44, 0), (44, 239), (14, 14, 14), thickness=5)
        cv2.line(image, (120, 0), (120, 239), (14, 14, 14), thickness=5)
        # Spurious dark seam on the dark grey tile floor at x=196 (also width=76px from 120)
        cv2.line(image, (196, 0), (196, 239), (14, 14, 14), thickness=5)

        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer,
                track_mode="dark_on_light",
                use_blackhat_dark_filter=True,
                edge_crop_ratio=0.0,
            ),
            LaneMath(degree=2, lookahead_ratio=0.65, half_lane_width_px=66.0),
            window_margin_px=16,
            min_lane_pixels=18,
            lane_width_px=76.0,
            min_lane_separation_px=35,
            use_border_fusion=True,
        )
        geometry = detector.detect(
            FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        )

        assert geometry.confidence > 0.6
        assert geometry.is_extrapolated is False
        # Center of (44, 120) is x=82 -> negative offset; (120, 196) would be positive
        assert geometry.lateral_offset < -0.4

    def test_whole_road_mode_tracks_outer_borders_and_half_lane_center(self) -> None:
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer,
                track_mode="dark_on_light",
                use_blackhat_dark_filter=True,
                edge_crop_ratio=0.0,
            ),
            LaneMath(degree=2, lookahead_ratio=0.75, half_lane_width_px=68.0),
            window_margin_px=15,
            min_lane_pixels=18,
            lane_width_px=136.0,
            min_lane_separation_px=26,
            use_border_fusion=True,
            whole_road_mode=True,
            dark_floor_gray_max=105.0,
        )

        # Case 1: 3 lines visible (left outer=52, center dashed=120, right outer=188)
        three_line = np.full((240, 240, 3), (155, 155, 155), dtype=np.uint8)
        three_line[:, :30] = (75, 75, 75)
        three_line[:, 210:] = (75, 75, 75)
        cv2.line(three_line, (52, 0), (52, 239), (15, 15, 15), thickness=5)
        cv2.line(three_line, (120, 0), (120, 239), (15, 15, 15), thickness=4)
        cv2.line(three_line, (188, 0), (188, 239), (15, 15, 15), thickness=5)
        g3 = detector.detect(FramePacket(image=three_line, frame_index=0, timestamp_sec=0.0))
        assert g3.confidence > 0.6
        assert g3.lateral_offset == pytest.approx(0.0, abs=0.08)

        # Case 2: Only center dashed (120) + right outer (188) visible (half-lane spacing=68px)
        # Must extrapolate from right outer onto whole-road center (120), NOT right half-lane (154)!
        half_lane = np.full((240, 240, 3), (155, 155, 155), dtype=np.uint8)
        half_lane[:, 206:] = (75, 75, 75)
        cv2.line(half_lane, (120, 0), (120, 239), (15, 15, 15), thickness=4)
        cv2.line(half_lane, (188, 0), (188, 239), (15, 15, 15), thickness=5)
        g2 = detector.detect(FramePacket(image=half_lane, frame_index=1, timestamp_sec=0.033))
        assert g2.confidence > 0.5
        assert g2.lateral_offset == pytest.approx(0.0, abs=0.12)

    def test_off_board_dark_floor_drops_confidence_to_zero(self) -> None:
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer,
                track_mode="dark_on_light",
                use_blackhat_dark_filter=True,
                edge_crop_ratio=0.0,
            ),
            LaneMath(degree=2, lookahead_ratio=0.75, half_lane_width_px=68.0),
            window_margin_px=15,
            min_lane_pixels=18,
            lane_width_px=136.0,
            min_lane_separation_px=26,
            use_border_fusion=True,
            whole_road_mode=True,
            dark_floor_gray_max=105.0,
        )

        # Car drove off right edge of white foamboard onto dark grey floor (< 105)
        off_board = np.full((240, 240, 3), (82, 82, 82), dtype=np.uint8)
        off_board[:, :100] = (122, 122, 122)
        cv2.line(off_board, (74, 0), (74, 239), (18, 18, 18), thickness=5)
        cv2.line(off_board, (100, 0), (100, 239), (28, 28, 28), thickness=3)

        geom = detector.detect(FramePacket(image=off_board, frame_index=0, timestamp_sec=0.0))
        cmd = PIDLaneController().compute_command(geom, frame_index=0, timestamp_sec=0.0)
        assert geom.confidence == 0.0
        assert cmd.speed == 0.0

    def test_live_centerline_holds_and_bounds_hypothesis_switches(self) -> None:
        identity = np.array(
            [
                [0.0, 0.0],
                [239.0, 0.0],
                [239.0, 239.0],
                [0.0, 239.0],
            ],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer,
                track_mode="dark_on_light",
                edge_crop_ratio=0.0,
            ),
            LaneMath(degree=2, lookahead_ratio=0.9, half_lane_width_px=40.0),
            window_margin_px=16,
            min_lane_pixels=18,
            lane_width_px=80.0,
            min_lane_separation_px=36,
            use_border_fusion=True,
            continuity_max_jump_px=20.0,
        )

        road = np.full((240, 240, 3), (240, 240, 240), dtype=np.uint8)
        cv2.line(road, (80, 0), (80, 239), (18, 18, 18), thickness=5)
        cv2.line(road, (160, 0), (160, 239), (18, 18, 18), thickness=5)
        for start_y in (0, 65, 130, 195):
            cv2.line(
                road,
                (120, start_y),
                (120, min(start_y + 52, 239)),
                (18, 18, 18),
                thickness=5,
            )

        def detect(image: np.ndarray, frame_index: int) -> float:
            geometry = detector.detect(
                FramePacket(
                    image=image,
                    frame_index=frame_index,
                    timestamp_sec=frame_index / 30.0,
                )
            )
            assert geometry.confidence > 0.0
            return float(np.polyval(geometry.poly_coeffs, 0.9 * 239.0))

        centers = [detect(road, 0)]
        assert centers[0] == pytest.approx(120.0, abs=2.0)

        alternate = np.full_like(road, (240, 240, 240))
        cv2.line(alternate, (140, 0), (140, 239), (18, 18, 18), thickness=5)
        cv2.line(alternate, (220, 0), (220, 239), (18, 18, 18), thickness=5)
        centers.extend(detect(alternate, index) for index in (1, 2, 3, 4))

        assert centers[1] == pytest.approx(centers[0], abs=2.0)
        assert np.all(np.abs(np.diff(centers)) <= 20.0 + 1e-6)
        assert centers[-1] == pytest.approx(180.0, abs=2.0)

    def test_border_fit_quality_penalizes_inconsistent_boundaries(self) -> None:
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(transformer, track_mode="dark_on_light"),
            LaneMath(degree=2, half_lane_width_px=30.0),
            min_lane_pixels=18,
            lane_width_px=60.0,
            use_border_fusion=True,
        )
        ys = np.linspace(0.0, 239.0, 120, dtype=np.float64)
        clean_left = np.column_stack((np.full_like(ys, 80.0), ys))
        clean_right = np.column_stack((np.full_like(ys, 140.0), ys))
        noisy_shift = 12.0 * np.sin(2.0 * np.pi * ys / 239.0)
        noisy_left = np.column_stack((80.0 + noisy_shift, ys))
        noisy_right = np.column_stack((140.0 + noisy_shift, ys))

        clean_confidence = detector._compute_confidence(
            clean_left,
            clean_right,
            LaneMath.fit_polynomial(clean_left),
            LaneMath.fit_polynomial(clean_right),
            False,
            240,
        )
        noisy_confidence = detector._compute_confidence(
            noisy_left,
            noisy_right,
            LaneMath.fit_polynomial(noisy_left),
            LaneMath.fit_polynomial(noisy_right),
            False,
            240,
        )

        assert noisy_confidence < clean_confidence * 0.5

    @pytest.mark.parametrize("far_field_crop_ratio", [-0.01, 1.0, float("nan"), True])
    def test_far_field_crop_ratio_rejects_invalid_values(
        self, far_field_crop_ratio: float
    ) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        preprocessor = LaneImagePreprocessor(
            transformer, track_mode="dark_on_light"
        )
        with pytest.raises(ConfigurationError):
            ClassicalLaneDetector(
                preprocessor, far_field_crop_ratio=far_field_crop_ratio
            )

    @pytest.mark.parametrize(
        "continuity_max_jump_px", [-1.0, 0.0, float("nan"), True]
    )
    def test_continuity_max_jump_rejects_invalid_values(
        self, continuity_max_jump_px: float
    ) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        preprocessor = LaneImagePreprocessor(
            transformer, track_mode="dark_on_light"
        )
        with pytest.raises(ConfigurationError):
            ClassicalLaneDetector(
                preprocessor, continuity_max_jump_px=continuity_max_jump_px
            )

    def test_dark_mode_default_is_unchanged(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        assert LaneImagePreprocessor(transformer).track_mode == "light_on_dark"

    @pytest.mark.parametrize(
        ("border_x", "expected_sign"),
        [(70, -1.0), (170, 1.0)],
    )
    def test_dark_mode_single_border_extrapolates_in_correct_direction(
        self, border_x: int, expected_sign: float
    ) -> None:
        transformer = PerspectiveTransformer.from_normalized(
            320, 240, dst_margin_ratio=0.20, bev_size=(240, 240)
        )
        bev = np.full((240, 240, 3), (242, 242, 240), dtype=np.uint8)
        cv2.line(bev, (border_x, 0), (border_x, 239), (18, 18, 18), thickness=5)
        fpv = transformer.warp_to_fpv(bev, (320, 240))
        fpv[:125, :] = (210, 212, 216)
        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer, track_mode="dark_on_light", edge_crop_ratio=0.0
            ),
            LaneMath(degree=2, lookahead_ratio=0.72, half_lane_width_px=40.0),
            lane_width_px=80.0,
            min_lane_pixels=18,
            use_border_fusion=True,
        )

        geometry = detector.detect(
            FramePacket(image=fpv, frame_index=0, timestamp_sec=0.0)
        )
        assert geometry.confidence > 0.0
        assert geometry.is_extrapolated is True
        assert geometry.lateral_offset * expected_sign > 0.1

    def test_empty_dark_mask_and_glare_on_dashes_do_not_create_spikes(self) -> None:
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        preprocessor = LaneImagePreprocessor(
            transformer, track_mode="dark_on_light", edge_crop_ratio=0.0
        )
        detector = ClassicalLaneDetector(
            preprocessor,
            LaneMath(degree=2, lookahead_ratio=0.78, half_lane_width_px=40.0),
            lane_width_px=80.0,
            min_lane_pixels=18,
            min_lane_separation_px=30,
            use_border_fusion=True,
        )
        empty = np.full((240, 240, 3), (242, 242, 240), dtype=np.uint8)
        empty_geometry = detector.detect(
            FramePacket(image=empty, frame_index=0, timestamp_sec=0.0)
        )
        assert empty_geometry.confidence == 0.0
        assert empty_geometry.centerline_points.shape == (0, 2)
        assert np.isfinite(empty_geometry.poly_coeffs).all()

        estimates: list[float] = []
        for index, dashed in enumerate((True, False, True, False)):
            bev = np.full((240, 240, 3), (242, 242, 240), dtype=np.uint8)
            ys = np.arange(240, dtype=np.float64)
            dy = ys - 120.0
            center_x = 120.0 + 0.16 * dy + 0.003 * dy**2
            for delta_x in (-40.0, 40.0):
                points = np.column_stack((center_x + delta_x, ys))
                cv2.polylines(
                    bev,
                    [np.round(points).astype(np.int32).reshape(-1, 1, 2)],
                    isClosed=False,
                    color=(18, 18, 18),
                    thickness=5,
                )
            if dashed:
                for start in range(8, 232, 30):
                    end = min(start + 12, 239)
                    cv2.line(
                        bev,
                        (int(round(center_x[start])), start),
                        (int(round(center_x[end])), end),
                        (18, 18, 18),
                        thickness=4,
                    )
            glare_y = 150
            cv2.circle(
                bev,
                (
                    int(round(center_x[glare_y])),
                    glare_y,
                ),
                14,
                (255, 255, 255),
                thickness=-1,
            )
            geometry = detector.detect(
                FramePacket(
                    image=bev,
                    frame_index=index + 1,
                    timestamp_sec=(index + 1) / 30,
                )
            )
            estimates.append(geometry.lateral_offset)

        assert max(estimates) - min(estimates) < 0.15

    @pytest.mark.parametrize(
        "bg_bgr",
        [(175, 175, 175), (205, 205, 205), (242, 242, 240), (195, 175, 232)],
    )
    def test_brightness_and_shadow_changes_preserve_centerline(
        self, bg_bgr: tuple[int, int, int]
    ) -> None:
        identity = np.array(
            [[0.0, 0.0], [239.0, 0.0], [239.0, 239.0], [0.0, 239.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(identity, identity, (240, 240))
        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(
                transformer, track_mode="dark_on_light", edge_crop_ratio=0.0
            ),
            LaneMath(degree=2, lookahead_ratio=0.72, half_lane_width_px=40.0),
            lane_width_px=80.0,
            min_lane_pixels=18,
            use_border_fusion=True,
        )
        estimates: list[float] = []
        for frame_index, apply_shadow in enumerate((False, True)):
            bev = np.full((240, 240, 3), bg_bgr, dtype=np.uint8)
            cv2.line(bev, (80, 0), (80, 239), (18, 18, 18), thickness=5)
            cv2.line(bev, (160, 0), (160, 239), (18, 18, 18), thickness=5)
            for start in range(10, 230, 30):
                cv2.line(
                    bev,
                    (120, start),
                    (120, min(start + 10, 239)),
                    (18, 18, 18),
                    thickness=4,
                )
            if apply_shadow:
                roi = bev[70:145, 10:230].astype(np.float32)
                bev[70:145, 10:230] = np.clip(roi * 0.75, 0, 255).astype(
                    np.uint8
                )
            cv2.circle(bev, (120, 155), 14, (255, 255, 255), thickness=-1)
            geometry = detector.detect(
                FramePacket(
                    image=bev,
                    frame_index=frame_index,
                    timestamp_sec=frame_index / 30,
                )
            )
            assert geometry.confidence > 0.5
            assert geometry.is_extrapolated is False
            estimates.append(geometry.lateral_offset)

        assert abs(estimates[0] - estimates[1]) < 0.05

    @pytest.mark.parametrize(
        "edge_crop_ratio",
        [-0.01, 0.25, float("nan"), float("inf"), True],
    )
    def test_edge_crop_ratio_rejects_out_of_range_and_nonfinite_values(
        self, edge_crop_ratio: float
    ) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        with pytest.raises(ConfigurationError):
            LaneImagePreprocessor(transformer, edge_crop_ratio=edge_crop_ratio)

    @pytest.mark.parametrize(
        ("camera_matrix", "dist_coeffs"),
        [
            (np.eye(2), np.zeros(5)),
            (np.eye(3), np.zeros((2, 2))),
            (np.array([["invalid"]]), np.zeros(5)),
            (np.zeros((3, 3)), np.zeros(5)),
        ],
    )
    def test_invalid_camera_calibration_is_rejected(
        self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray
    ) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        with pytest.raises(ConfigurationError):
            LaneImagePreprocessor(
                transformer,
                camera_matrix=camera_matrix,
                dist_coeffs=dist_coeffs,
            )

    def test_valid_camera_calibration_is_copied_and_applied(self) -> None:
        transformer = PerspectiveTransformer.from_normalized(320, 240)
        camera_matrix = np.array(
            [[250.0, 0.0, 160.0], [0.0, 250.0, 120.0], [0.0, 0.0, 1.0]]
        )
        dist_coeffs = np.zeros(5)
        preprocessor = LaneImagePreprocessor(
            transformer,
            track_mode="dark_on_light",
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
        )
        camera_matrix.fill(0.0)
        dist_coeffs.fill(float("nan"))
        image = np.full((240, 320, 3), (242, 242, 240), dtype=np.uint8)
        mask = preprocessor.preprocess(
            FramePacket(image=image, frame_index=0, timestamp_sec=0.0)
        )
        assert mask.shape == (240, 320)
        assert mask.dtype == np.uint8


class TestLabTrackPresetsAndTechFPVProfile:
    @pytest.mark.parametrize("preset", ["lab_pink", "lab_white_1", "lab_white_2"])
    def test_lab_presets_fit_100x70cm_without_self_intersection(
        self, preset: str
    ) -> None:
        track = RaceTrackMap(track_preset=preset, distractors=True)  # type: ignore[arg-type]
        assert track.board_size_m == pytest.approx((1.00, 0.70))

        pts = track.centerline_points_m
        hw = track.track_half_width_m
        assert hw == pytest.approx(0.065)
        assert np.all(pts[:, 0] >= hw) and np.all(pts[:, 0] <= 1.00 - hw)
        assert np.all(pts[:, 1] >= hw) and np.all(pts[:, 1] <= 0.70 - hw)
        assert np.linalg.norm(pts[0] - pts[-1]) < 0.01

        delta = np.roll(pts, -1, axis=0) - pts
        assert np.all(np.linalg.norm(delta, axis=1) > 1e-6)
        next_delta = np.roll(delta, -1, axis=0)
        turn_cross = delta[:, 0] * next_delta[:, 1] - delta[:, 1] * next_delta[:, 0]
        turn_dot = np.einsum("ij,ij->i", delta, next_delta)
        radius = np.linalg.norm(delta, axis=1) / np.maximum(
            np.abs(np.arctan2(turn_cross, turn_dot)), 1e-12
        )
        assert float(np.min(radius)) > hw + 0.015

        tangents = delta / np.maximum(
            np.linalg.norm(delta, axis=1)[:, None], 1e-12
        )
        right_normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))
        borders = (
            pts - right_normals * hw,
            pts + right_normals * hw,
        )
        for border in borders:
            assert np.all(border[:, 0] > 0.0) and np.all(border[:, 0] < 1.00)
            assert np.all(border[:, 1] > 0.0) and np.all(border[:, 1] < 0.70)

        for loop in (pts, *borders):
            sub = loop[::4]
            n = sub.shape[0]
            for i in range(n):
                a1, a2 = sub[i], sub[(i + 1) % n]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    b1, b2 = sub[j], sub[(j + 1) % n]
                    assert not _segments_intersect(a1, a2, b1, b2)

    def test_lab_track_shapes_are_distinct_and_not_convex_ellipses(self) -> None:
        tracks = [
            RaceTrackMap(track_preset=preset)
            for preset in ("lab_pink", "lab_white_1", "lab_white_2")
        ]
        signatures: list[np.ndarray] = []
        for track in tracks:
            points = track.centerline_points_m
            segments = np.roll(points, -1, axis=0) - points
            next_segments = np.roll(segments, -1, axis=0)
            turn_cross = (
                segments[:, 0] * next_segments[:, 1]
                - segments[:, 1] * next_segments[:, 0]
            )

            assert np.any(turn_cross > 1e-10)
            assert np.any(turn_cross < -1e-10)
            signatures.append(
                np.concatenate(
                    (
                        np.quantile(points[:, 0], [0.1, 0.5, 0.9]),
                        np.quantile(points[:, 1], [0.1, 0.5, 0.9]),
                    )
                )
            )

        for left_index, left_signature in enumerate(signatures):
            for right_signature in signatures[left_index + 1 :]:
                assert np.linalg.norm(left_signature - right_signature) > 0.1

    def test_tech_fpv_profile_1280x720_at_20fps_renders_and_saves_previews(self) -> None:
        profile = TechFPVSimProfile()
        assert profile.frame_size == (1280, 720)
        assert profile.fps == pytest.approx(20.0)
        assert profile.dt_sec == pytest.approx(0.05)
        assert profile.wheelbase_m == pytest.approx(0.044)
        assert profile.car_length_m == pytest.approx(0.07)
        assert profile.car_width_m == pytest.approx(0.03)
        assert profile.camera_height_m == pytest.approx(0.032)
        assert profile.camera_forward_offset_m == pytest.approx(0.036)
        assert profile.max_steering_deg == pytest.approx(19.0)
        assert profile.camera_pitch_deg == pytest.approx(18.0)
        assert LabControlProfile().lane_width_m == pytest.approx(0.13)
        assert LabControlProfile().max_steering_rad == pytest.approx(
            np.deg2rad(19.0)
        )

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)

        for preset in ("lab_pink", "lab_white_1", "lab_white_2"):
            track = RaceTrackMap(track_preset=preset, distractors=True)  # type: ignore[arg-type]
            assert track.texture.shape == (560, 800, 3)
            camera = FPVCameraRenderer.from_tech_fpv(
                track, profile=profile, top_right_occlusion=True
            )
            assert camera.frame_size == profile.frame_size
            curve_index, curve_pose, curve_heading = _tightest_curve_pose(track)
            pkt = camera.render_frame(
                float(curve_pose[0]),
                float(curve_pose[1]),
                curve_heading,
                frame_index=curve_index,
                timestamp_sec=curve_index / profile.fps,
            )
            assert pkt.shape == (720, 1280, 3)

            transformer, detector, controller, renderer, _ = create_lab_pipeline(
                (1280, 720)
            )
            start = track.start_pose()
            straight_frame = camera.render_frame(start.x, start.y, start.heading_rad)
            straight_lane = detector.detect(straight_frame)
            assert abs(straight_lane.lateral_offset) < 0.05
            assert straight_lane.confidence > 0.5
            straight_truth = _project_forward_centerline_to_bev(
                track,
                profile,
                0,
                profile.frame_size,
                transformer,
                far_field_crop_ratio=LabControlProfile().far_field_crop_ratio,
            )
            straight_supported = straight_truth[
                (
                    straight_truth[:, 1]
                    >= float(np.min(straight_lane.centerline_points[:, 1]))
                )
                & (
                    straight_truth[:, 1]
                    <= float(np.max(straight_lane.centerline_points[:, 1]))
                )
            ]
            straight_fit = straight_lane.centerline_points[
                np.argsort(straight_lane.centerline_points[:, 1])
            ]
            straight_error = np.abs(
                np.interp(
                    straight_supported[:, 1],
                    straight_fit[:, 1],
                    straight_fit[:, 0],
                )
                - straight_supported[:, 0]
            )
            assert len(straight_supported) > 5
            assert float(np.mean(straight_error)) < 10.0

            lane = detector.detect(pkt)
            cmd = controller.compute_command(
                lane, pkt.frame_index, pkt.timestamp_sec
            )
            overlay = renderer.render(pkt, lane, cmd)
            assert lane.centerline_points.shape[0] >= 2
            truth = _project_forward_centerline_to_bev(
                track,
                profile,
                curve_index,
                profile.frame_size,
                transformer,
                far_field_crop_ratio=LabControlProfile().far_field_crop_ratio,
            )
            supported = truth[
                (truth[:, 1] >= float(np.min(lane.centerline_points[:, 1])))
                & (truth[:, 1] <= float(np.max(lane.centerline_points[:, 1])))
            ]
            fitted = lane.centerline_points[np.argsort(lane.centerline_points[:, 1])]
            projected_x = np.interp(supported[:, 1], fitted[:, 1], fitted[:, 0])
            fit_error_px = np.abs(projected_x - supported[:, 0])

            assert len(supported) > 5
            assert float(np.mean(fit_error_px)) < 10.0
            assert float(np.quantile(fit_error_px, 0.9)) < 15.0
            assert 0.0 < lane.confidence < 0.9
            assert np.count_nonzero(
                np.all(overlay == renderer.YELLOW_BGR, axis=2)
            ) > 20
            assert cv2.imwrite(
                str(out_dir / f"stage5_75_{preset}_top.png"), track.texture
            )
            assert cv2.imwrite(
                str(out_dir / f"stage5_75_{preset}_fpv.png"), overlay
            )

    @pytest.mark.parametrize("preset", ["lab_pink", "lab_white_1", "lab_white_2"])
    def test_30_degree_pipeline_regression_has_no_off_track_frames(
        self, preset: str
    ) -> None:
        profile = TechFPVSimProfile()
        # This stability regression uses slower speed/lookahead tuning and a
        # 25-second cap. lab_pink progresses about 40% then stalls; only the white
        # tracks complete a lap, so this is not a lap-completion claim for all tracks.
        control_profile = LabControlProfile(
            max_steering_rad=float(np.deg2rad(30.0)),
            lookahead_ratio=0.64,
            min_speed=5.0,
        )
        metrics, preview, progress = _run_lab_closed_loop(
            preset, control_profile=control_profile
        )
        assert metrics.off_track_frames == 0
        assert metrics.mean_abs_lateral_offset < 0.35
        assert metrics.total_frames == round(metrics.elapsed_sec * profile.fps)
        if preset == "lab_pink":
            assert metrics.elapsed_sec == pytest.approx(25.0)
            assert metrics.total_frames == round(25.0 * profile.fps)
            assert metrics.laps_completed == 0
            assert 0.35 <= progress <= 0.45
        else:
            assert metrics.laps_completed == 1
            assert len(metrics.lap_times_sec) == 1
            assert metrics.elapsed_sec < 25.0
        assert preview is not None

    @pytest.mark.parametrize(
        ("preset", "lap_time_bounds", "lateral_bounds", "off_track_bounds"),
        [
            ("lab_pink", (18.0, 22.0), (0.25, 0.37), (50, 90)),
            ("lab_white_1", (15.0, 19.0), (0.20, 0.32), (100, 150)),
            ("lab_white_2", None, (0.12, 0.23), (50, 90)),
        ],
    )
    def test_calibrated_19_degree_pid_physical_baseline(
        self,
        preset: str,
        lap_time_bounds: tuple[float, float] | None,
        lateral_bounds: tuple[float, float],
        off_track_bounds: tuple[int, int],
    ) -> None:
        # This is the measured 19-degree, centerline-PID baseline, not a claim that
        # the tight bends are solved. Stage 6B will target the wide-line/steering
        # limitation; lab_white_2 is expected to time out at the 25-second cap.
        metrics, _, _ = _run_lab_closed_loop(
            preset, control_profile=LabControlProfile()
        )
        assert off_track_bounds[0] <= metrics.off_track_frames <= off_track_bounds[1]
        assert lateral_bounds[0] <= metrics.mean_abs_lateral_offset <= lateral_bounds[1]

        if lap_time_bounds is None:
            assert preset == "lab_white_2"
            assert metrics.laps_completed == 0
            assert metrics.elapsed_sec == pytest.approx(25.0)
            assert metrics.lap_times_sec == ()
        else:
            assert metrics.laps_completed == 1
            assert len(metrics.lap_times_sec) == 1
            assert lap_time_bounds[0] <= metrics.lap_times_sec[0] <= lap_time_bounds[1]


class TestTurnAheadCue:
    """Verify early 90-degree turn-ahead detection in the upper BEV band."""

    def test_turn_ahead_detects_left_and_right_openings_and_stays_quiet_on_straight(
        self,
    ) -> None:
        _, detector, _, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        bev_h, bev_w = 240, 240
        valid = np.ones((bev_h, bev_w), dtype=bool)
        empty_bin = np.zeros((bev_h, bev_w), dtype=np.uint8)

        # 1. Straight bright road -> no turn-ahead cue.
        straight_gray = np.full((bev_h, bev_w), 210, dtype=np.uint8)
        d_str, s_str = detector._compute_turn_ahead_cue(straight_gray, valid, empty_bin)
        assert d_str == pytest.approx(0.0)
        assert s_str == pytest.approx(0.0)

        # 2. Forward center blocked by dark floor, left side white, right side dark -> LEFT.
        left_gray = np.full((bev_h, bev_w), 210, dtype=np.uint8)
        left_gray[:84, 70:] = 60  # dark floor across top-center and right
        left_gray[36:132, 130:] = 60  # right side closed, left side stays bright white
        d_left, s_left = detector._compute_turn_ahead_cue(left_gray, valid, empty_bin)
        assert d_left < -0.5
        assert s_left >= 0.5

        # 3. Mirror: forward center blocked, right side white, left side dark -> RIGHT.
        right_gray = np.full((bev_h, bev_w), 210, dtype=np.uint8)
        right_gray[:84, :170] = 60
        right_gray[36:132, :110] = 60
        d_right, s_right = detector._compute_turn_ahead_cue(right_gray, valid, empty_bin)
        assert d_right > 0.5
        assert s_right >= 0.5

    def test_outer_border_adjacent_to_dark_floor_is_retained_and_single_dashed_center_has_zero_shift(
        self,
    ) -> None:
        _, detector, _, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        bev_h, bev_w = 240, 240
        hist_h = 60
        valid = np.ones((hist_h, bev_w), dtype=bool)
        binary = np.zeros((hist_h, bev_w), dtype=np.uint8)

        # Case 1: Real outer right border at x=190 (bright white left, dark floor right)
        # must NOT be discarded by the dark-floor filter.
        binary[:, 188:193] = 255
        surf_outer = np.full((hist_h, bev_w), 210, dtype=np.uint8)
        surf_outer[:, 193:] = 60  # dark floor outside right border
        hist = np.sum(binary > 0, axis=0)
        detector._single_peak_is_center = False
        lb, rb = detector._find_border_peaks(
            hist,
            bev_w // 2,
            surface_gray=surf_outer,
            surface_valid=valid,
            binary_region=binary,
        )
        assert lb is None and rb is not None and abs(rb - 190) <= 3
        assert detector._single_peak_is_center is False

        # Case 2: Dark floor on BOTH sides of peak -> rejected as off-board artifact.
        surf_both_dark = np.full((hist_h, bev_w), 60, dtype=np.uint8)
        lb_d, rb_d = detector._find_border_peaks(
            hist,
            bev_w // 2,
            surface_gray=surf_both_dark,
            surface_valid=valid,
            binary_region=binary,
        )
        assert lb_d is None and rb_d is None

        # Case 3: Single DASHED peak at x=120 with bright white road on BOTH sides ->
        # identified as dashed centerline (0px shift, not shifted by 68px).
        bin_center = np.zeros((hist_h, bev_w), dtype=np.uint8)
        bin_center[5:20, 118:123] = 255
        bin_center[38:53, 118:123] = 255  # 50% vertical coverage -> dashed
        surf_bright = np.full((hist_h, bev_w), 210, dtype=np.uint8)
        hist_c = np.sum(bin_center > 0, axis=0)
        detector._single_peak_is_center = False
        lb_c, rb_c = detector._find_border_peaks(
            hist_c,
            bev_w // 2,
            expected_center_x=118.0,
            surface_gray=surf_bright,
            surface_valid=valid,
            binary_region=bin_center,
        )
        assert lb_c is not None and rb_c is None and abs(lb_c - 120) <= 3
        assert detector._single_peak_is_center is True

        # Case 4: Single SOLID peak at x=110 (< midpoint) with bright white on BOTH sides
        # and expected_center_x=55.0 (road center to its left) -> must stay RIGHT border
        # (None, 110) and NEVER flip to left border or dashed center.
        bin_solid = np.zeros((hist_h, bev_w), dtype=np.uint8)
        bin_solid[:, 108:113] = 255  # 100% vertical coverage -> solid outer border
        hist_s = np.sum(bin_solid > 0, axis=0)
        detector._single_peak_is_center = False
        lb_s, rb_s = detector._find_border_peaks(
            hist_s,
            bev_w // 2,
            expected_center_x=55.0,
            surface_gray=surf_bright,
            surface_valid=valid,
            binary_region=bin_solid,
        )
        assert lb_s is None and rb_s is not None and abs(rb_s - 110) <= 3
        assert detector._single_peak_is_center is False

    def test_near_field_priority_weights_close_rows_over_far_rows(self) -> None:
        _, detector, _, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        # Points bend left near the car (y=180..239 -> x=90) while far rows (y=110..150) sit at x=150.
        near_y = np.linspace(180.0, 239.0, 30)
        near_x = np.full_like(near_y, 90.0)
        far_y = np.linspace(110.0, 150.0, 30)
        far_x = np.full_like(far_y, 150.0)
        pts = np.column_stack((np.concatenate([near_x, far_x]), np.concatenate([near_y, far_y])))

        coeffs_weighted = detector._try_fit(pts, bev_height=240)
        coeffs_unweighted = np.polyfit(pts[:, 1], pts[:, 0], deg=2)
        assert coeffs_weighted is not None
        # At the bottom (y=230), weighted fit must stay closer to near_x=90 than unweighted fit.
        x_weighted = float(np.polyval(coeffs_weighted, 230.0))
        x_unweighted = float(np.polyval(coeffs_unweighted, 230.0))
        assert abs(x_weighted - 90.0) <= abs(x_unweighted - 90.0) + 1e-6

    def test_half_pairs_uses_dashed_vs_solid_to_pick_correct_outer_border_on_white_margin(
        self,
    ) -> None:
        _, detector, _, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        bev_w = 240
        hist_h = 60
        valid = np.ones((hist_h, bev_w), dtype=bool)
        surf_bright = np.full((hist_h, bev_w), 210, dtype=np.uint8)

        # Case A: (dashed center at x=80, solid right outer border at x=148),
        # bright white mat on both sides, expected_center_x closer to 148 ->
        # must still recognize x=148 as RIGHT outer border (None, 148), NOT left border!
        bin_a = np.zeros((hist_h, bev_w), dtype=np.uint8)
        bin_a[5:20, 78:83] = 255
        bin_a[38:53, 78:83] = 255  # dashed at x=80
        bin_a[:, 146:151] = 255  # solid at x=148
        hist_a = np.sum(bin_a > 0, axis=0)
        lb_a, rb_a = detector._find_border_peaks(
            hist_a,
            bev_w // 2,
            expected_center_x=135.0,
            surface_gray=surf_bright,
            surface_valid=valid,
            binary_region=bin_a,
        )
        assert lb_a is None and rb_a is not None and abs(rb_a - 148) <= 3

        # Case B: Mirror — (solid left outer border at x=92, dashed center at x=160) ->
        # must recognize x=92 as LEFT outer border (92, None).
        bin_b = np.zeros((hist_h, bev_w), dtype=np.uint8)
        bin_b[:, 90:95] = 255  # solid at x=92
        bin_b[5:20, 158:163] = 255
        bin_b[38:53, 158:163] = 255  # dashed at x=160
        hist_b = np.sum(bin_b > 0, axis=0)
        lb_b, rb_b = detector._find_border_peaks(
            hist_b,
            bev_w // 2,
            expected_center_x=105.0,
            surface_gray=surf_bright,
            surface_valid=valid,
            binary_region=bin_b,
        )
        assert lb_b is not None and rb_b is None and abs(lb_b - 92) <= 3

    def test_pink_surface_v_channel_detection_and_preview_auto_calibration(self) -> None:
        """Pink mat (low Gray ~95, high HSV V ~140) must be detected and auto-calibrated."""
        w, h = 640, 360
        _, detector, _, _, _ = create_lab_pipeline(
            (w, h), use_blackhat_dark_filter=True
        )
        # Synthetic pink mat frame: BGR=(115, 70, 140) -> Gray~96 (<105) but V=140 (>105).
        img = np.full((h, w, 3), (115, 70, 140), dtype=np.uint8)
        for frac in (0.18, 0.50, 0.82):
            x_top = round((0.32 + frac * (0.68 - 0.32)) * w)
            x_bot = round((0.10 + frac * (0.90 - 0.10)) * w)
            cv2.line(img, (x_top, round(0.58 * h)), (x_bot, round(0.95 * h)), (18, 12, 20), 14)

        pkt = FramePacket(image=img, frame_index=0, timestamp_sec=0.0, source_id="pink")
        lane = detector.detect(pkt)
        assert lane.confidence > 0.5
        assert abs(lane.lateral_offset) < 0.25

        # Auto-calibration over 8 Preview frames locks dark_floor_gray_max in [85, 115].
        assert detector.is_surface_calibrated is False
        for idx in range(8):
            done = detector.calibrate_surface_from_frame(
                FramePacket(image=img, frame_index=idx, timestamp_sec=idx * 0.04)
            )
        assert done is True
        assert detector.is_surface_calibrated is True
        assert detector.dark_floor_gray_max is not None
        assert 85.0 <= detector.dark_floor_gray_max <= 115.0

    def test_clipped_solid_border_without_internal_gap_is_never_classified_as_dashed(
        self,
    ) -> None:
        """A solid border clipped to <72% height has 0 internal gaps -> NOT dashed."""
        _, detector, _, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        hist_h, bev_w = 60, 240
        # Clipped solid border occupying only bottom 30 rows (50% coverage, 0 internal gaps).
        clipped_solid = np.zeros((hist_h, bev_w), dtype=np.uint8)
        clipped_solid[30:60, 118:123] = 255
        assert detector._is_peak_dashed(clipped_solid, 120) is False

        # Genuine dashed line with an internal white gap (>= 3 rows) between two dashes.
        dashed = np.zeros((hist_h, bev_w), dtype=np.uint8)
        dashed[10:22, 118:123] = 255
        dashed[36:50, 118:123] = 255
        assert detector._is_peak_dashed(dashed, 120) is True

    def test_dashed_line_compass_prevents_border_flip_and_white_island_false_pair(
        self,
    ) -> None:
        """Dashed segments determine road interior even across bright inner-loop margins."""
        _, detector, _, _, _ = create_lab_pipeline(
            (640, 360), use_blackhat_dark_filter=True
        )
        bev_h, bev_w = 240, 240
        hist_h = 60
        valid = np.ones((hist_h, bev_w), dtype=bool)
        surf_bright = np.full((hist_h, bev_w), 210, dtype=np.uint8)

        # Case 1: Single solid left border at x=100, bright white mat on BOTH sides,
        # stale expected_center_x=60 (to the left!), AND dashed centerline at x=168 (right).
        # Dashed compass must override expected_center_x and classify x=100 as LEFT border.
        solid_bev = np.zeros((bev_h, bev_w), dtype=np.uint8)
        solid_bev[108:, 98:103] = 255
        dashed_bev = np.zeros((bev_h, bev_w), dtype=np.uint8)
        dashed_bev[125:150, 165:172] = 255
        dashed_bev[170:195, 165:172] = 255
        hist_bin = solid_bev[bev_h - hist_h :, :]
        hist = np.sum(hist_bin > 0, axis=0)
        lb, rb = detector._find_border_peaks(
            hist,
            bev_w // 2,
            expected_center_x=60.0,
            surface_gray=surf_bright,
            surface_valid=valid,
            binary_region=hist_bin,
            solid_bev=solid_bev,
            active_raw_bev=np.maximum(solid_bev, dashed_bev),
            dashed_bev=dashed_bev,
        )
        assert lb is not None and rb is None and abs(lb - 100) <= 3

        # Case 2: Adjacent return-track border at x=10 + our left border at x=140
        # spanning an empty white island (130px wide), while dashes lie OUTSIDE x=140
        # at x=205. Must reject the false white-island pair (10, 140) and pick (140, None).
        solid_pair = np.zeros((bev_h, bev_w), dtype=np.uint8)
        solid_pair[108:, 8:13] = 255
        solid_pair[108:, 138:143] = 255
        dashed_outside = np.zeros((bev_h, bev_w), dtype=np.uint8)
        dashed_outside[120:145, 202:209] = 255
        dashed_outside[165:190, 202:209] = 255
        hist_bin_2 = solid_pair[bev_h - hist_h :, :]
        hist_2 = np.sum(hist_bin_2 > 0, axis=0)
        lb2, rb2 = detector._find_border_peaks(
            hist_2,
            bev_w // 2,
            expected_center_x=80.0,
            surface_gray=surf_bright,
            surface_valid=valid,
            binary_region=hist_bin_2,
            solid_bev=solid_pair,
            active_raw_bev=np.maximum(solid_pair, dashed_outside),
            dashed_bev=dashed_outside,
        )
        assert lb2 is not None and rb2 is None and abs(lb2 - 140) <= 3

    def test_pink_lab_calibration_detects_bright_floor_turn_ahead_and_off_mat_flag(
        self,
    ) -> None:
        """Preview Lab calibration detects bright neutral floor beyond pink mat & triggers slowdown."""
        w, h = 640, 360
        _, detector, live_pid, _, _ = create_lab_pipeline(
            (w, h), use_blackhat_dark_filter=True
        )
        pink_bgr = (120, 75, 165)  # Pink mat (high Lab a)
        bright_tile_bgr = (175, 175, 175)  # Brighter than pink in V, but neutral grey in Lab!

        # 1. Calibrate on 8 Preview frames of the pink mat.
        cal_img = np.full((h, w, 3), pink_bgr, dtype=np.uint8)
        for idx in range(8):
            done = detector.calibrate_surface_from_frame(
                FramePacket(image=cal_img, frame_index=idx, timestamp_sec=idx * 0.04)
            )
        assert done is True
        assert detector.calibrated_surface_lab is not None
        assert detector.calibrated_surface_lab[1] > 145.0

        # 2. Construct BEV with pink mat in lower/right and BRIGHT neutral floor in top-center & top-left.
        bev_h, bev_w = 240, 240
        bev_bgr = np.full((bev_h, bev_w, 3), pink_bgr, dtype=np.uint8)
        bev_bgr[:90, :180] = bright_tile_bgr  # bright floor across top-center & top-left
        bev_bgr[35:135, :110] = bright_tile_bgr  # left closed, right stays pink!
        bev_gray = np.max(bev_bgr, axis=2)
        bev_lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2Lab)
        valid = np.ones((bev_h, bev_w), dtype=bool)
        empty_bin = np.zeros((bev_h, bev_w), dtype=np.uint8)

        off_mat, on_mat_now = detector._compute_off_mat_mask(
            bev_gray, valid, empty_bin, bev_lab
        )
        assert on_mat_now is True
        ta_dir, ta_str = detector._compute_turn_ahead_cue(
            bev_gray, valid, empty_bin, off_mat_mask=off_mat
        )
        assert ta_dir > 0.4
        assert ta_str >= 0.6

        # Controller must slow down immediately on this early turn-ahead cue.
        lane_preview = LaneGeometry(
            centerline_points=np.array([[120.0, 239.0], [120.0, 120.0]], dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
            lateral_offset=0.0,
            heading_error_rad=0.0,
            confidence=0.75,
            turn_ahead_direction=ta_dir,
            turn_ahead_strength=ta_str,
            surface_on_mat=True,
        )
        cmd = live_pid.compute_command(lane_preview, frame_index=0, timestamp_sec=0.0)
        assert cmd.speed <= 20.0

        # 3. When entire near-field is bright neutral floor, surface_on_mat becomes False.
        floor_bev = np.full((bev_h, bev_w, 3), bright_tile_bgr, dtype=np.uint8)
        _, on_mat_floor = detector._compute_off_mat_mask(
            np.max(floor_bev, axis=2),
            valid,
            empty_bin,
            cv2.cvtColor(floor_bev, cv2.COLOR_BGR2Lab),
        )
        assert on_mat_floor is False

    def test_bidirectional_thin_line_filter_keeps_horizontal_curve_and_rejects_large_blob(
        self,
    ) -> None:
        """Live blackhat filter preserves thin horizontal curve arcs while suppressing large 2D dark blobs."""
        w, h = 640, 360
        quad = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float32,
        )
        transformer = PerspectiveTransformer(quad, quad, (w, h))
        prep = LaneImagePreprocessor(
            transformer,
            track_mode="dark_on_light",
            use_blackhat_dark_filter=True,
            edge_crop_ratio=0.0,
        )
        img = np.full((h, w, 3), (140, 100, 180), dtype=np.uint8)
        # Thin horizontal curve line (260px wide, 12px thick) -> MUST BE KEPT!
        cv2.line(img, (220, 260), (480, 260), (20, 15, 22), thickness=12)
        # Large 2D dark blob (140x140px) -> MUST BE SUPPRESSED!
        img[20:160, 20:160] = (35, 30, 30)

        mask = prep.preprocess(FramePacket(image=img, frame_index=0, timestamp_sec=0.0))
        assert int(np.count_nonzero(mask[250:272, 230:470])) > 1200
        assert int(np.count_nonzero(mask[20:160, 20:160])) == 0
