"""Unit, edge-case, visual-overlay, and FPS tests for src/vision."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from src.core import (
    ConfigurationError,
    ControlCommand,
    FramePacket,
    InvalidControlCommandError,
    InvalidFrameError,
)
from src.geom import LaneMath, PerspectiveTransformer
from src.vision import (
    ClassicalLaneDetector,
    FPVOverlayRenderer,
    LaneImagePreprocessor,
)


def _make_transformer(
    frame_size: tuple[int, int] = (320, 240),
    bev_size: tuple[int, int] = (240, 240),
) -> PerspectiveTransformer:
    return PerspectiveTransformer.from_normalized(
        frame_width=frame_size[0],
        frame_height=frame_size[1],
        dst_margin_ratio=0.15,
        bev_size=bev_size,
    )


def _synthesize_fpv_lane_frame(
    transformer: PerspectiveTransformer,
    *,
    frame_size: tuple[int, int] = (320, 240),
    curve_quad: float = 0.0,
    curve_linear: float = 0.0,
    center_offset_px: float = 0.0,
    lane_width_px: float = 130.0,
    draw_left: bool = True,
    draw_right: bool = True,
    draw_dashed_center: bool = False,
) -> np.ndarray:
    """Render a synthetic track in BEV and project it back to FPV camera space."""
    bw, bh = transformer.bev_size
    bev = np.full((bh, bw, 3), 35, dtype=np.uint8)

    ys = np.linspace(0.0, float(bh - 1), bh)
    dy = ys - float(bh - 1)
    x_center = (bw / 2.0) + center_offset_px + curve_linear * dy + curve_quad * (dy**2)

    if draw_left:
        left_pts = np.column_stack((x_center - lane_width_px / 2.0, ys))
        cv2.polylines(
            bev,
            [np.round(left_pts).astype(np.int32).reshape(-1, 1, 2)],
            isClosed=False,
            color=(245, 245, 245),
            thickness=6,
        )

    if draw_right:
        right_pts = np.column_stack((x_center + lane_width_px / 2.0, ys))
        cv2.polylines(
            bev,
            [np.round(right_pts).astype(np.int32).reshape(-1, 1, 2)],
            isClosed=False,
            color=(245, 245, 245),
            thickness=6,
        )

    if draw_dashed_center:
        for start in range(0, bh - 12, 28):
            seg_y = ys[start : start + 14]
            seg_x = x_center[start : start + 14]
            pts = np.column_stack((seg_x, seg_y))
            cv2.polylines(
                bev,
                [np.round(pts).astype(np.int32).reshape(-1, 1, 2)],
                isClosed=False,
                color=(245, 245, 245),
                thickness=4,
            )

    fpv = transformer.warp_to_fpv(bev, frame_size)
    # Fill sky/horizon outside the projected trapezoid with dark background
    sky_h = int(frame_size[1] * 0.52)
    fpv[:sky_h, :] = (25, 25, 30)
    return fpv


class TestLaneImagePreprocessor:
    def test_preprocess_produces_binary_bev_mask(self) -> None:
        transformer = _make_transformer()
        preprocessor = LaneImagePreprocessor(transformer)
        img = _synthesize_fpv_lane_frame(transformer)
        pkt = FramePacket(image=img, frame_index=0, timestamp_sec=0.0)

        mask = preprocessor.preprocess(pkt)
        assert mask.shape == (240, 240)
        assert mask.dtype == np.uint8
        assert set(np.unique(mask).tolist()).issubset({0, 255})
        assert int(np.count_nonzero(mask)) > 200

    def test_invalid_preprocessor_config_and_input_raise(self) -> None:
        transformer = _make_transformer()
        with pytest.raises(ConfigurationError):
            LaneImagePreprocessor(transformer, morph_kernel_size=4)
        with pytest.raises(ConfigurationError):
            LaneImagePreprocessor(transformer, yellow_h_min=40, yellow_h_max=20)

        preprocessor = LaneImagePreprocessor(transformer)
        with pytest.raises(InvalidFrameError):
            preprocessor.preprocess("not_a_packet")  # type: ignore[arg-type]

    def test_blackhat_luma_keeps_pink_chroma_bleed_border_and_rejects_soft_shadow(
        self,
    ) -> None:
        transformer = _make_transformer(frame_size=(320, 240))
        preprocessor = LaneImagePreprocessor(
            transformer,
            track_mode="dark_on_light",
            use_blackhat_dark_filter=True,
            min_component_area=18,
        )
        # Saturated pink lab mat background (BGR = [165, 115, 200]).
        img = np.full((240, 320, 3), (165, 115, 200), dtype=np.uint8)

        # 1. Thin horizontal black border with H.264 4:2:0 pink chroma bleed:
        #    BGR = [60, 35, 115] => V=115 (>85), S=177 (>120), gray=62 (<=105).
        img[120:124, 60:260] = (60, 35, 115)

        # 2. Broad soft shadow patch on the pink mat (should be ignored by blackhat).
        img[160:220, 40:140] = (140, 95, 170)

        # 3. Bright red distractor stripe (V=210 > 150) should stay rejected.
        img[60:64, 80:220] = (10, 10, 210)

        mask = preprocessor.extract_mask(img)
        # Horizontal chroma-bleed black border must be solidly detected.
        assert float(np.mean(mask[121:123, 70:250] > 0)) >= 0.90
        # Broad soft shadow must not leak into the binary mask.
        assert int(np.count_nonzero(mask[165:215, 45:135])) == 0
        # Bright red distractor must remain rejected.
        assert int(np.count_nonzero(mask[59:65, 80:220])) == 0


class TestClassicalLaneDetector:
    def test_detects_straight_lane_near_center(self) -> None:
        transformer = _make_transformer()
        preprocessor = LaneImagePreprocessor(transformer)
        detector = ClassicalLaneDetector(
            preprocessor,
            LaneMath(degree=2, lookahead_ratio=0.75, half_lane_width_px=65.0),
            lane_width_px=130.0,
        )
        img = _synthesize_fpv_lane_frame(transformer)
        geom = detector.detect(FramePacket(image=img, frame_index=1, timestamp_sec=0.033))

        assert geom.confidence > 0.5
        assert geom.is_extrapolated is False
        assert abs(geom.lateral_offset) < 0.15
        assert abs(geom.heading_error_rad) < 0.15
        assert geom.centerline_points.shape[0] >= 10

    def test_detects_right_and_left_turns(self) -> None:
        transformer = _make_transformer()
        preprocessor = LaneImagePreprocessor(transformer)
        detector = ClassicalLaneDetector(
            preprocessor,
            LaneMath(degree=2, lookahead_ratio=0.65, half_lane_width_px=65.0),
            lane_width_px=130.0,
        )

        # Tilting/curving right ahead (smaller y -> larger x => dy < 0, curve_linear < 0)
        right_img = _synthesize_fpv_lane_frame(
            transformer, curve_linear=-0.22, curve_quad=-0.0005
        )
        right_geom = detector.detect(
            FramePacket(image=right_img, frame_index=2, timestamp_sec=0.066)
        )
        assert right_geom.confidence > 0.4
        assert right_geom.heading_error_rad > 0.05

        # Tilting/curving left ahead
        left_img = _synthesize_fpv_lane_frame(
            transformer, curve_linear=0.22, curve_quad=0.0005
        )
        left_geom = detector.detect(
            FramePacket(image=left_img, frame_index=3, timestamp_sec=0.100)
        )
        assert left_geom.confidence > 0.4
        assert left_geom.heading_error_rad < -0.05

    def test_single_boundary_extrapolation(self) -> None:
        transformer = _make_transformer()
        preprocessor = LaneImagePreprocessor(transformer)
        detector = ClassicalLaneDetector(
            preprocessor,
            LaneMath(degree=2, lookahead_ratio=0.75, half_lane_width_px=65.0),
            lane_width_px=130.0,
        )
        left_only_img = _synthesize_fpv_lane_frame(
            transformer, draw_left=True, draw_right=False
        )
        geom = detector.detect(
            FramePacket(image=left_only_img, frame_index=4, timestamp_sec=0.133)
        )
        assert geom.confidence > 0.2
        assert geom.is_extrapolated is True
        assert abs(geom.lateral_offset) < 0.25

    def test_empty_or_dark_frame_returns_zero_confidence_without_crashing(self) -> None:
        transformer = _make_transformer()
        detector = ClassicalLaneDetector(LaneImagePreprocessor(transformer))
        dark_img = np.zeros((240, 320, 3), dtype=np.uint8)

        geom = detector.detect(
            FramePacket(image=dark_img, frame_index=5, timestamp_sec=0.166)
        )
        assert geom.confidence == 0.0
        assert geom.centerline_points.shape == (0, 2)
        assert geom.lateral_offset == 0.0
        assert geom.heading_error_rad == 0.0

    def test_detector_fps_throughput_exceeds_30_fps(self) -> None:
        transformer = _make_transformer()
        detector = ClassicalLaneDetector(LaneImagePreprocessor(transformer))
        img = _synthesize_fpv_lane_frame(transformer, curve_linear=-0.15)
        pkt = FramePacket(image=img, frame_index=0, timestamp_sec=0.0)

        # Warm-up call
        detector.detect(pkt)

        num_frames = 30
        start = time.perf_counter()
        for _ in range(num_frames):
            detector.detect(pkt)
        elapsed = time.perf_counter() - start
        fps = num_frames / max(elapsed, 1e-9)
        assert fps >= 30.0


class TestFPVOverlayRenderer:
    def test_render_draws_yellow_centerline_and_does_not_mutate_input(self) -> None:
        transformer = _make_transformer()
        detector = ClassicalLaneDetector(
            LaneImagePreprocessor(transformer), lane_width_px=130.0
        )
        renderer = FPVOverlayRenderer(transformer)

        img = _synthesize_fpv_lane_frame(transformer, curve_linear=-0.18)
        original_copy = img.copy()
        pkt = FramePacket(image=img, frame_index=10, timestamp_sec=0.33)
        lane = detector.detect(pkt)
        cmd = ControlCommand(wheel=68.5, speed=55.0, frame_index=10, timestamp_sec=0.33)

        overlay = renderer.render(pkt, lane, cmd)

        assert np.array_equal(pkt.image, original_copy)
        assert overlay.shape == pkt.shape
        assert overlay.dtype == np.uint8
        # Verify bright yellow BGR pixels (B low, G high, R high) are present in the lower road region
        road_roi = overlay[130:, :]
        yellow_pixels = (
            (road_roi[:, :, 0] < 40)
            & (road_roi[:, :, 1] > 200)
            & (road_roi[:, :, 2] > 200)
        )
        assert int(np.count_nonzero(yellow_pixels)) > 30

        # Save visual preview artifact (gitignored under outputs/)
        out_path = Path("outputs/stage2_preview.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(out_path), overlay) is True
        assert out_path.exists() and out_path.stat().st_size > 0

    def test_render_handles_none_lane_and_validates_inputs(self) -> None:
        transformer = _make_transformer()
        renderer = FPVOverlayRenderer(transformer)
        pkt = FramePacket(
            image=np.zeros((240, 320, 3), dtype=np.uint8),
            frame_index=0,
            timestamp_sec=0.0,
        )
        cmd = ControlCommand.stop()

        overlay = renderer.render(pkt, None, cmd)
        assert overlay.shape == (240, 320, 3)
        assert np.any(overlay > 0)

        with pytest.raises(InvalidFrameError):
            renderer.render("bad_frame", None, cmd)  # type: ignore[arg-type]
        with pytest.raises(InvalidControlCommandError):
            renderer.render(pkt, None, "bad_cmd")  # type: ignore[arg-type]
