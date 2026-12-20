"""Tests for dark_on_light vision, 100x70cm lab track presets, and closed-loop runs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core import ConfigurationError, FramePacket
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


class TestDarkOnLightVision:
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
        assert np.all(pts[:, 0] >= hw) and np.all(pts[:, 0] <= 1.00 - hw)
        assert np.all(pts[:, 1] >= hw) and np.all(pts[:, 1] <= 0.70 - hw)
        assert np.linalg.norm(pts[0] - pts[-1]) < 0.01

        delta = np.roll(pts, -1, axis=0) - pts
        next_delta = np.roll(delta, -1, axis=0)
        turn_cross = delta[:, 0] * next_delta[:, 1] - delta[:, 1] * next_delta[:, 0]
        turn_dot = np.einsum("ij,ij->i", delta, next_delta)
        radius = np.linalg.norm(delta, axis=1) / np.maximum(
            np.abs(np.arctan2(turn_cross, turn_dot)), 1e-12
        )
        assert float(np.min(radius)) > hw + 0.01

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
            sub = loop[::8]
            n = sub.shape[0]
            for i in range(n):
                a1, a2 = sub[i], sub[(i + 1) % n]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    b1, b2 = sub[j], sub[(j + 1) % n]
                    assert not _segments_intersect(a1, a2, b1, b2)

    def test_tech_fpv_profile_1280x720_at_20fps_renders_and_saves_previews(self) -> None:
        profile = TechFPVSimProfile()
        assert profile.frame_size == (1280, 720)
        assert profile.fps == pytest.approx(20.0)
        assert profile.dt_sec == pytest.approx(0.05)
        assert profile.wheelbase_m == pytest.approx(0.04)
        assert profile.car_length_m == pytest.approx(0.07)
        assert profile.car_width_m == pytest.approx(0.03)
        assert profile.camera_height_m == pytest.approx(0.04)
        assert profile.camera_pitch_deg == pytest.approx(18.0)
        assert LabControlProfile().lane_width_m == pytest.approx(0.13)

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)

        for preset in ("lab_pink", "lab_white_1", "lab_white_2"):
            track = RaceTrackMap(track_preset=preset, distractors=True)  # type: ignore[arg-type]
            camera = FPVCameraRenderer.from_tech_fpv(
                track, profile=profile, top_right_occlusion=True
            )
            assert camera.frame_size == profile.frame_size
            start = track.start_pose()
            pkt = camera.render_frame(start.x, start.y, start.heading_rad)
            assert pkt.shape == (720, 1280, 3)

            _, detector, controller, renderer, _ = create_lab_pipeline((1280, 720))
            lane = detector.detect(pkt)
            cmd = controller.compute_command(lane, 0, 0.0)
            overlay = renderer.render(pkt, lane, cmd)

            assert cv2.imwrite(str(out_dir / f"stage5_75_{preset}_top.png"), track.texture)
            assert cv2.imwrite(str(out_dir / f"stage5_75_{preset}_fpv.png"), overlay)

    @pytest.mark.parametrize("preset", ["lab_pink", "lab_white_1", "lab_white_2"])
    def test_closed_loop_autonomous_drive_on_lab_tracks(self, preset: str) -> None:
        profile = TechFPVSimProfile()
        track = RaceTrackMap(track_preset=preset, distractors=True)  # type: ignore[arg-type]
        # Use 320x240 with exact TechFPV 120-deg FOV geometry for fast CI execution
        camera = FPVCameraRenderer.from_tech_fpv(
            track, profile=profile, frame_size=(320, 240)
        )
        _, detector, controller, renderer, kinematics = create_lab_pipeline((320, 240))
        sim = FPVSimulator(
            track=track,
            camera=camera,
            kinematics=kinematics,
            fps=profile.fps,
            max_sim_sec=25.0,
        )
        runner = AutonomousSimRunner(
            simulator=sim,
            detector=detector,
            controller=controller,
            renderer=renderer,
            target_laps=1,
            max_sim_sec=25.0,
        )
        metrics, preview = runner.run(preview_frame_index=30)

        assert metrics.laps_completed == 1
        assert metrics.elapsed_sec < 25.0
        assert metrics.off_track_frames == 0
        assert metrics.mean_abs_lateral_offset < 0.35
        assert len(metrics.lap_times_sec) == 1
        assert preview is not None
