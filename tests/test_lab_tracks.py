"""Tests for dark_on_light vision, 100x70cm lab track presets, and closed-loop runs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core import FramePacket
from src.geom import LaneMath, PerspectiveTransformer
from src.sim import (
    AutonomousSimRunner,
    FPVCameraRenderer,
    FPVSimulator,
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

        # Subsample centerline to check closed-loop non-self-intersection
        sub = pts[::8]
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

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)

        for preset in ("lab_pink", "lab_white_2"):
            track = RaceTrackMap(track_preset=preset, distractors=True)  # type: ignore[arg-type]
            camera = FPVCameraRenderer.from_tech_fpv(
                track, profile=profile, top_right_occlusion=True
            )
            start = track.start_pose()
            pkt = camera.render_frame(start.x, start.y, start.heading_rad)
            assert pkt.shape == (720, 1280, 3)

            _, detector, controller, renderer, _ = create_lab_pipeline((1280, 720))
            lane = detector.detect(pkt)
            cmd = controller.compute_command(lane, 0, 0.0)
            overlay = renderer.render(pkt, lane, cmd)

            assert cv2.imwrite(str(out_dir / f"stage5_75_{preset}_top.png"), track.texture)
            assert cv2.imwrite(str(out_dir / f"stage5_75_{preset}_fpv.png"), overlay)

    def test_closed_loop_autonomous_drive_on_lab_white_2(self) -> None:
        profile = TechFPVSimProfile()
        track = RaceTrackMap(track_preset="lab_white_2", distractors=True)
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

        assert metrics.laps_completed >= 1
        assert metrics.elapsed_sec < 25.0
        # At least 92% of frames strictly inside the narrow 0.13 m lab lane
        assert metrics.off_track_frames <= int(0.08 * metrics.total_frames)
        assert metrics.mean_abs_lateral_offset < 0.35
        assert preview is not None
