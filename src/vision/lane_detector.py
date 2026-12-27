"""Classical histogram + sliding-window lane detector in Bird's-Eye View."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError, InvalidFrameError, LaneDetectionError
from src.core.interfaces import LaneDetector
from src.core.models import FramePacket, LaneGeometry
from src.geom.lane_math import LaneMath
from src.vision.corridor import DrivableCorridorAnalyzer
from src.vision.preprocessor import LaneImagePreprocessor


def _validate_positive_int(value: int, name: str, *, min_val: int = 1) -> int:
    """Validate an integer >= ``min_val`` (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ConfigurationError(f"{name} must be an integer >= {min_val}, got {value}.")
    return value


class ClassicalLaneDetector(LaneDetector):
    """Histogram and sliding-window lane detector operating in BEV space.

    Uses ``LaneImagePreprocessor`` for vectorized BEV segmentation and
    ``LaneMath`` for polynomial fitting, single-boundary extrapolation, and
    normalized control-error computation.
    """

    def __init__(
        self,
        preprocessor: LaneImagePreprocessor,
        lane_math: LaneMath | None = None,
        *,
        num_windows: int = 9,
        window_margin_px: int = 40,
        min_pixels_recenter: int = 20,
        min_lane_pixels: int = 30,
        lane_width_px: float = 160.0,
        min_lane_separation_px: int = 40,
        use_border_fusion: bool | None = None,
        far_field_crop_ratio: float = 0.0,
        continuity_max_jump_px: float | None = None,
        whole_road_mode: bool = False,
        dark_floor_gray_max: float | None = None,
        corridor_mode: bool = False,
    ) -> None:
        """Configure the sliding-window detector and geometry math helper.

        Args:
            preprocessor: Preprocessor providing BEV binary lane masks.
            lane_math: Optional ``LaneMath`` instance; defaults to ``LaneMath()``.
            num_windows: Number of vertical sliding windows (``>= 3``).
            window_margin_px: Half-width of each sliding window in pixels (``>= 5``).
            min_pixels_recenter: Minimum pixels in a window to recenter the next window.
            min_lane_pixels: Minimum total pixels required per lane boundary.
            lane_width_px: Nominal BEV lane width in pixels for single-line extrapolation.
            min_lane_separation_px: Minimum horizontal distance between left and right
                histogram peaks to treat them as distinct lane boundaries.
            far_field_crop_ratio: Fraction of distant BEV rows to exclude when border
                fusion is active, preventing nearby track segments from merging.
            continuity_max_jump_px: Optional maximum centerline movement per frame in
                BEV pixels. Enable for sequential live-camera frames only.
        """
        if not isinstance(preprocessor, LaneImagePreprocessor):
            raise ConfigurationError(
                "preprocessor must be an instance of LaneImagePreprocessor."
            )
        if lane_math is not None and not isinstance(lane_math, LaneMath):
            raise ConfigurationError("lane_math must be an instance of LaneMath.")

        self._preprocessor = preprocessor
        self._lane_math = lane_math if lane_math is not None else LaneMath()
        self._num_windows = _validate_positive_int(num_windows, "num_windows", min_val=3)
        self._window_margin_px = _validate_positive_int(
            window_margin_px, "window_margin_px", min_val=5
        )
        self._min_pixels_recenter = _validate_positive_int(
            min_pixels_recenter, "min_pixels_recenter", min_val=1
        )
        self._min_lane_pixels = _validate_positive_int(
            min_lane_pixels, "min_lane_pixels", min_val=3
        )
        if isinstance(lane_width_px, bool) or not isinstance(lane_width_px, (int, float)) or lane_width_px <= 0.0:
            raise ConfigurationError(
                f"lane_width_px must be > 0, got {lane_width_px}."
            )
        self._lane_width_px = float(lane_width_px)
        self._min_lane_separation_px = _validate_positive_int(
            min_lane_separation_px, "min_lane_separation_px", min_val=1
        )
        if use_border_fusion is not None and not isinstance(use_border_fusion, bool):
            raise ConfigurationError("use_border_fusion must be a bool or None.")
        self._use_border_fusion: bool = (
            use_border_fusion
            if use_border_fusion is not None
            else (preprocessor.track_mode == "dark_on_light")
        )
        if (
            isinstance(far_field_crop_ratio, bool)
            or not isinstance(far_field_crop_ratio, (int, float))
            or not np.isfinite(far_field_crop_ratio)
            or not 0.0 <= far_field_crop_ratio < 1.0
        ):
            raise ConfigurationError(
                "far_field_crop_ratio must be finite and in [0.0, 1.0), "
                f"got {far_field_crop_ratio}."
            )
        self._far_field_crop_ratio: float = float(far_field_crop_ratio)
        if continuity_max_jump_px is not None and (
            isinstance(continuity_max_jump_px, bool)
            or not isinstance(continuity_max_jump_px, (int, float))
            or not np.isfinite(continuity_max_jump_px)
            or continuity_max_jump_px <= 0.0
        ):
            raise ConfigurationError(
                "continuity_max_jump_px must be finite and > 0 when provided, "
                f"got {continuity_max_jump_px}."
            )
        self._continuity_max_jump_px: float | None = (
            float(continuity_max_jump_px)
            if continuity_max_jump_px is not None
            else None
        )
        if not isinstance(whole_road_mode, bool):
            raise ConfigurationError("whole_road_mode must be a bool.")
        self._whole_road_mode: bool = whole_road_mode
        if dark_floor_gray_max is not None and (
            isinstance(dark_floor_gray_max, bool)
            or not isinstance(dark_floor_gray_max, (int, float))
            or not np.isfinite(dark_floor_gray_max)
            or not (0.0 < float(dark_floor_gray_max) < 255.0)
        ):
            raise ConfigurationError(
                "dark_floor_gray_max must be finite and in (0.0, 255.0) or None, "
                f"got {dark_floor_gray_max}."
            )
        self._dark_floor_gray_max: float | None = (
            float(dark_floor_gray_max) if dark_floor_gray_max is not None else None
        )
        if not isinstance(corridor_mode, bool):
            raise ConfigurationError("corridor_mode must be a bool.")
        self._corridor_mode: bool = corridor_mode
        self._corridor_analyzer: DrivableCorridorAnalyzer | None = (
            DrivableCorridorAnalyzer() if corridor_mode else None
        )
        self._previous_geometry: LaneGeometry | None = None
        self._pending_center_x: float | None = None
        self._pending_center_count: int = 0
        self._confirmed_pair_width_px: float | None = None
        self._single_peak_is_center: bool = False
        self._calibration_samples: list[float] = []
        self._calibration_lab_samples: list[np.ndarray] = []
        self._calibrated_surface_lab: np.ndarray | None = None
        self._surface_calibrated: bool = False

    @property
    def is_surface_calibrated(self) -> bool:
        """Return True once preview auto-lighting calibration has locked in."""
        return self._surface_calibrated

    @property
    def dark_floor_gray_max(self) -> float | None:
        """Current dark-floor surface threshold in V-channel units, or None."""
        return self._dark_floor_gray_max

    @property
    def calibrated_surface_lab(self) -> tuple[float, float, float] | None:
        """Locked CIE Lab ``(L, a, b)`` median of the calibrated mat surface, or None."""
        if self._calibrated_surface_lab is None:
            return None
        return (
            float(self._calibrated_surface_lab[0]),
            float(self._calibrated_surface_lab[1]),
            float(self._calibrated_surface_lab[2]),
        )

    def calibrate_surface_from_frame(
        self,
        frame: FramePacket,
        *,
        sample_count: int = 8,
        min_threshold: float = 85.0,
        max_threshold: float = 132.0,
    ) -> bool:
        """Sample road-surface V brightness and Lab color during Preview.

        Returns True once ``sample_count`` samples have been collected and the
        calibrated brightness threshold and surface Lab color have been locked.
        """
        if self._surface_calibrated or self._dark_floor_gray_max is None:
            return self._surface_calibrated
        if not isinstance(frame, FramePacket):
            raise InvalidFrameError(
                f"frame must be a FramePacket, got {type(frame).__name__}."
            )
        bev_bgr, valid = self._preprocessor.warp_bev_bgr(frame)
        bev_v = np.max(bev_bgr, axis=2)
        bev_lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2Lab)
        raw_bin = self._preprocessor.preprocess(frame)
        h, w = bev_v.shape
        y0 = int(round(0.50 * h))
        x0 = int(round(0.20 * w))
        x1 = int(round(0.80 * w))
        roi_mask = valid[y0:, x0:x1] & (raw_bin[y0:, x0:x1] == 0)
        pixels = bev_v[y0:, x0:x1][roi_mask]
        if pixels.size >= 40:
            self._calibration_samples.append(float(np.percentile(pixels, 75)))
            lab_pixels = bev_lab[y0:, x0:x1][roi_mask]
            self._calibration_lab_samples.append(
                np.median(lab_pixels, axis=0).astype(np.float64)
            )
        if len(self._calibration_samples) >= max(1, sample_count):
            surface_v = float(np.median(self._calibration_samples))
            self._dark_floor_gray_max = float(
                np.clip(surface_v - 38.0, min_threshold, max_threshold)
            )
            if self._calibration_lab_samples:
                self._calibrated_surface_lab = np.median(
                    np.vstack(self._calibration_lab_samples), axis=0
                )
            self._surface_calibrated = True
        return self._surface_calibrated

    def detect(self, frame: FramePacket) -> LaneGeometry:
        """Detect lane centerline geometry from ``frame`` in BEV coordinates.

        Returns a valid ``LaneGeometry`` with ``confidence=0.0`` when the frame
        contains insufficient lane pixels or cannot be fitted reliably.

        Raises:
            InvalidFrameError: If ``frame`` is not a ``FramePacket``.
        """
        if not isinstance(frame, FramePacket):
            raise InvalidFrameError(
                f"frame must be a FramePacket, got {type(frame).__name__}."
            )

        raw_binary_bev = self._preprocessor.preprocess(frame)
        if self._corridor_mode and self._corridor_analyzer is not None:
            bev_bgr, valid_mask = self._preprocessor.warp_bev_bgr(frame)
            corridor_res = self._corridor_analyzer.analyze(
                raw_binary_bev,
                bev_bgr,
                valid_mask,
                dark_floor_gray_max=self._dark_floor_gray_max,
                calibrated_surface_lab=self._calibrated_surface_lab,
            )
            return corridor_res.geometry

        binary_bev = raw_binary_bev.copy()
        bev_h, bev_w = binary_bev.shape
        active_raw_bev: np.ndarray | None = None
        dashed_bev: np.ndarray | None = None
        crop_rows = 0
        if self._use_border_fusion:
            crop_rows = int(round(bev_h * self._far_field_crop_ratio))
            if crop_rows > 0:
                binary_bev[:crop_rows, :] = 0
            if self._whole_road_mode:
                active_raw_bev = binary_bev.copy()
                binary_bev, dashed_bev = self._split_solid_and_dashed(
                    active_raw_bev, allow_wide_curves=True
                )
                # In sharp wide curves where continuous arcs fragment below the
                # solid span threshold, fall back to area-filtered raw markings
                # so the detector keeps tracking instead of dropping to conf=0.
                if int(np.count_nonzero(binary_bev)) < self._min_lane_pixels:
                    fallback_bin = self._filter_min_area_components(
                        active_raw_bev, min_area=35
                    )
                    if int(np.count_nonzero(fallback_bin)) >= self._min_lane_pixels:
                        binary_bev = fallback_bin
            else:
                binary_bev = self._remove_short_components(binary_bev)

        bev_gray_full: np.ndarray | None = None
        valid_mask_full: np.ndarray | None = None
        bev_lab_full: np.ndarray | None = None
        off_mat_full: np.ndarray | None = None
        surface_on_mat = True
        if self._use_border_fusion and self._preprocessor.track_mode == "dark_on_light":
            bev_gray_full, valid_mask_full = self._preprocessor.warp_surface_to_bev(frame)
            if self._whole_road_mode:
                bev_lab_full, _ = self._preprocessor.warp_lab_to_bev(frame)
                off_mat_full, surface_on_mat = self._compute_off_mat_mask(
                    bev_gray_full,
                    valid_mask_full,
                    raw_binary_bev,
                    bev_lab_full,
                )

        nonzero_y, nonzero_x = np.nonzero(binary_bev)

        if nonzero_x.size < self._min_lane_pixels:
            return self._empty_detection(bev_w, surface_on_mat=surface_on_mat)

        midpoint = bev_w // 2
        hist_start_y = (
            max(0, bev_h - max(1, bev_h // 4))
            if self._use_border_fusion
            else bev_h // 2
        )
        histogram_region = binary_bev[hist_start_y:, :]
        if self._whole_road_mode and histogram_region.shape[0] > 1:
            row_weights = np.linspace(
                1.0, 2.5, histogram_region.shape[0], dtype=np.float64
            )[:, None]
            histogram = np.sum((histogram_region > 0) * row_weights, axis=0)
        else:
            histogram = np.sum(histogram_region > 0, axis=0)
        if float(np.max(histogram)) <= 0.0:
            hist_start_y = 0
            histogram_region = binary_bev
            if self._whole_road_mode and histogram_region.shape[0] > 1:
                row_weights = np.linspace(
                    1.0, 2.5, histogram_region.shape[0], dtype=np.float64
                )[:, None]
                histogram = np.sum((histogram_region > 0) * row_weights, axis=0)
            else:
                histogram = np.sum(binary_bev > 0, axis=0)

        turn_ahead_direction = 0.0
        turn_ahead_strength = 0.0
        self._single_peak_is_center = False
        if self._use_border_fusion:
            expected_center_x = None
            if self._previous_geometry is not None:
                expected_center_x = float(
                    np.polyval(
                        self._previous_geometry.poly_coeffs,
                        0.91 * float(bev_h - 1),
                    )
                )
            surface_gray: np.ndarray | None = None
            surface_valid: np.ndarray | None = None
            off_mat_region: np.ndarray | None = None
            if bev_gray_full is not None and valid_mask_full is not None:
                surface_gray = bev_gray_full[hist_start_y:, :]
                surface_valid = valid_mask_full[hist_start_y:, :]
            if off_mat_full is not None:
                off_mat_region = off_mat_full[hist_start_y:, :]
            self._confirmed_pair_width_px = None
            left_base, right_base = self._find_border_peaks(
                histogram,
                midpoint,
                expected_center_x=expected_center_x,
                surface_gray=surface_gray,
                surface_valid=surface_valid,
                binary_region=histogram_region,
                solid_bev=binary_bev if self._whole_road_mode else None,
                active_raw_bev=active_raw_bev,
                dashed_bev=dashed_bev,
                off_mat_region=off_mat_region,
            )
            if (
                (left_base is not None or right_base is not None)
                and self._dark_floor_gray_max is not None
                and surface_gray is not None
                and surface_valid is not None
                and self._is_candidate_off_board(
                    left_base,
                    right_base,
                    midpoint,
                    surface_gray,
                    surface_valid,
                    histogram_region,
                    off_mat_region=off_mat_region,
                )
            ):
                return self._empty_detection(bev_w, surface_on_mat=surface_on_mat)
            if (
                self._whole_road_mode
                and self._dark_floor_gray_max is not None
                and bev_gray_full is not None
                and valid_mask_full is not None
            ):
                turn_ahead_direction, turn_ahead_strength = (
                    self._compute_turn_ahead_cue(
                        bev_gray_full,
                        valid_mask_full,
                        raw_binary_bev,
                        off_mat_mask=off_mat_full,
                    )
                )
        else:
            left_peak_val = int(np.max(histogram[:midpoint])) if midpoint > 0 else 0
            right_peak_val = int(np.max(histogram[midpoint:])) if midpoint < bev_w else 0

            left_base = int(np.argmax(histogram[:midpoint])) if left_peak_val > 0 else None
            right_base = (
                int(np.argmax(histogram[midpoint:])) + midpoint
                if right_peak_val > 0
                else None
            )

            # If both peaks collapse onto the same central marking, treat as one line.
            if (
                left_base is not None
                and right_base is not None
                and (right_base - left_base) < self._min_lane_separation_px
            ):
                if right_peak_val >= left_peak_val:
                    left_base = None
                else:
                    right_base = None

        effective_margin = self._window_margin_px
        if left_base is not None and right_base is not None:
            pair_span = right_base - left_base
            if pair_span > 0:
                effective_margin = min(
                    self._window_margin_px,
                    max(12, pair_span // 4 - 2),
                )

        left_pts = (
            self._sliding_window_points(
                nonzero_x, nonzero_y, left_base, bev_h, margin_px=effective_margin
            )
            if left_base is not None
            else np.empty((0, 2), dtype=np.float64)
        )
        right_pts = (
            self._sliding_window_points(
                nonzero_x, nonzero_y, right_base, bev_h, margin_px=effective_margin
            )
            if right_base is not None
            else np.empty((0, 2), dtype=np.float64)
        )

        left_coeffs = self._try_fit(left_pts, bev_height=bev_h)
        right_coeffs = self._try_fit(right_pts, bev_height=bev_h)

        # In whole-road mode, guard against a single diagonal/curved border being
        # split into two disjoint-y or collapsed segments pretending to be L+R.
        if (
            self._whole_road_mode
            and left_coeffs is not None
            and right_coeffs is not None
            and left_pts.shape[0] > 0
            and right_pts.shape[0] > 0
        ):
            overlap_lo = max(float(np.min(left_pts[:, 1])), float(np.min(right_pts[:, 1])))
            overlap_hi = min(float(np.max(left_pts[:, 1])), float(np.max(right_pts[:, 1])))
            overlap_span = overlap_hi - overlap_lo
            expected_w = (
                self._confirmed_pair_width_px
                if self._confirmed_pair_width_px is not None
                else self._lane_width_px
            )
            collapsed_pair = overlap_span < 15.0
            if not collapsed_pair:
                mid_y = 0.5 * (overlap_lo + overlap_hi)
                sep_px = float(np.polyval(right_coeffs, mid_y)) - float(
                    np.polyval(left_coeffs, mid_y)
                )
                if sep_px < 0.35 * expected_w:
                    collapsed_pair = True
            if collapsed_pair:
                # Merge the two fragments of the same diagonal/curved border and
                # determine whether it is a left or right border via Dashed Compass.
                merged_pts = np.vstack((left_pts, right_pts))
                merged_coeffs = self._try_fit(merged_pts, bev_height=bev_h)
                if merged_coeffs is not None:
                    use_left = left_pts.shape[0] >= right_pts.shape[0]
                    if dashed_bev is not None:
                        anchor_x = int(round(float(np.mean(merged_pts[:, 0]))))
                        l_d, r_d = self._measure_side_dashes(
                            binary_bev, dashed_bev, anchor_x, self._lane_width_px
                        )
                        if r_d >= 40.0 and r_d >= 1.5 * l_d:
                            use_left = True
                        elif l_d >= 40.0 and l_d >= 1.5 * r_d:
                            use_left = False
                    if use_left:
                        left_pts = merged_pts
                        left_coeffs = merged_coeffs
                        right_pts = np.empty((0, 2), dtype=np.float64)
                        right_coeffs = None
                    else:
                        right_pts = merged_pts
                        right_coeffs = merged_coeffs
                        left_pts = np.empty((0, 2), dtype=np.float64)
                        left_coeffs = None
                elif left_pts.shape[0] >= right_pts.shape[0]:
                    right_pts = np.empty((0, 2), dtype=np.float64)
                    right_coeffs = None
                else:
                    left_pts = np.empty((0, 2), dtype=np.float64)
                    left_coeffs = None

        if left_coeffs is None and right_coeffs is None:
            return self._empty_detection(bev_w, surface_on_mat=surface_on_mat)

        supported_y = (
            np.concatenate(
                [points[:, 1] for points in (left_pts, right_pts) if points.size]
            )
            if self._use_border_fusion
            else nonzero_y
        )
        y_min = float(np.min(supported_y))
        y_max = float(np.max(supported_y))
        if abs(y_max - y_min) <= 1e-6:
            return self._empty_detection(bev_w, surface_on_mat=surface_on_mat)

        ys = np.linspace(y_max, y_min, self._lane_math.num_samples, dtype=np.float64)
        try:
            if self._single_peak_is_center and left_coeffs is not None and right_coeffs is None:
                center_pts, is_extrapolated = LaneMath.merge_lane_lines(
                    left_coeffs,
                    left_coeffs,
                    ys,
                    lane_width_px=self._lane_width_px,
                )
            else:
                center_pts, is_extrapolated = LaneMath.merge_lane_lines(
                    left_coeffs,
                    right_coeffs,
                    ys,
                    lane_width_px=self._lane_width_px,
                )
            confidence = self._compute_confidence(
                left_pts,
                right_pts,
                left_coeffs,
                right_coeffs,
                is_extrapolated,
                bev_h,
            )
            geometry = self._lane_math.analyze_centerline(
                center_pts,
                image_width=bev_w,
                image_height=bev_h,
                confidence=confidence,
                left_points=left_pts if left_pts.shape[0] > 0 else None,
                right_points=right_pts if right_pts.shape[0] > 0 else None,
                is_extrapolated=is_extrapolated,
            )
            geometry = self._apply_centerline_continuity(geometry, bev_w, bev_h)
            if turn_ahead_strength > 0.0 or not surface_on_mat:
                geometry = replace(
                    geometry,
                    turn_ahead_direction=turn_ahead_direction,
                    turn_ahead_strength=turn_ahead_strength,
                    surface_on_mat=surface_on_mat,
                )
            return geometry
        except LaneDetectionError:
            return self._empty_detection(bev_w, surface_on_mat=surface_on_mat)

    def _compute_off_mat_mask(
        self,
        bev_gray: np.ndarray,
        valid_mask: np.ndarray,
        raw_binary_bev: np.ndarray,
        bev_lab: np.ndarray | None,
    ) -> tuple[np.ndarray, bool]:
        """Classify valid BEV pixels as off-mat via brightness drop or Lab chroma shift.

        Combining V-channel darkness with CIE Lab chroma distance detects both
        dark off-board floors (white mat) and bright neutral tiles (pink mat)
        while staying invariant to brightness gradients across the mat.
        """
        bev_h, bev_w = bev_gray.shape
        lower_y = int(round(0.45 * bev_h))
        lower_valid = valid_mask[lower_y:, :] & (raw_binary_bev[lower_y:, :] == 0)
        lower_pixels = bev_gray[lower_y:, :][lower_valid]
        dark_thresh = (
            self._dark_floor_gray_max
            if self._dark_floor_gray_max is not None
            else 90.0
        )
        if lower_pixels.size >= 20:
            track_bright = float(np.percentile(lower_pixels, 80))
            dark_thresh = max(dark_thresh, track_bright - 32.0)

        off_mat = bev_gray < dark_thresh

        if bev_lab is not None:
            ref_ab: tuple[float, float] | None = None
            if self._calibrated_surface_lab is not None:
                ref_ab = (
                    float(self._calibrated_surface_lab[1]),
                    float(self._calibrated_surface_lab[2]),
                )
            else:
                near_y = int(round(0.55 * bev_h))
                near_valid = valid_mask[near_y:, :] & (raw_binary_bev[near_y:, :] == 0)
                near_lab = bev_lab[near_y:, :][near_valid]
                if near_lab.shape[0] >= 40:
                    med_ab = np.median(near_lab[:, 1:3], axis=0)
                    ref_ab = (float(med_ab[0]), float(med_ab[1]))
            if ref_ab is not None:
                da = bev_lab[:, :, 1].astype(np.float32) - ref_ab[0]
                db = bev_lab[:, :, 2].astype(np.float32) - ref_ab[1]
                chroma_dist = np.hypot(da, db)
                off_mat = off_mat | (chroma_dist >= 18.0)

        # Check whether the near-field corridor directly in front of the car is on-mat.
        sy0 = int(round(0.65 * bev_h))
        sy1 = max(sy0 + 1, int(round(0.95 * bev_h)))
        sx0 = int(round(0.25 * bev_w))
        sx1 = max(sx0 + 1, int(round(0.75 * bev_w)))
        near_roi = valid_mask[sy0:sy1, sx0:sx1] & (raw_binary_bev[sy0:sy1, sx0:sx1] == 0)
        near_count = int(np.count_nonzero(near_roi))
        surface_on_mat = True
        if near_count >= 20:
            near_off_frac = float(
                np.count_nonzero(off_mat[sy0:sy1, sx0:sx1][near_roi])
            ) / float(near_count)
            surface_on_mat = near_off_frac < 0.55
        return (off_mat, surface_on_mat)

    def _compute_turn_ahead_cue(
        self,
        bev_gray: np.ndarray,
        valid_mask: np.ndarray,
        raw_binary_bev: np.ndarray,
        *,
        off_mat_mask: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Detect an upcoming sharp turn in the upper BEV band before vertical breakdown.

        Checks whether the forward center road surface is closing into an off-mat
        edge (dark floor or Lab color drop-off) or a horizontal/diagonal curve
        barrier in the upper BEV (prior to the 45% far-field crop), and compares
        on-mat openness on the left vs. right side of the upper-mid BEV band.

        Returns:
            ``(turn_ahead_direction, turn_ahead_strength)`` where direction is in
            ``[-1.0, 1.0]`` (negative = left, positive = right) and strength is
            in ``[0.0, 1.0]``.
        """
        bev_h, bev_w = bev_gray.shape
        if bev_h < 20 or bev_w < 20 or self._dark_floor_gray_max is None:
            return (0.0, 0.0)

        lower_y = int(round(0.45 * bev_h))
        lower_valid = valid_mask[lower_y:, :] & (raw_binary_bev[lower_y:, :] == 0)
        lower_pixels = bev_gray[lower_y:, :][lower_valid]
        if lower_pixels.size < 20:
            return (0.0, 0.0)

        track_bright = float(np.percentile(lower_pixels, 80))
        dark_thresh = max(self._dark_floor_gray_max, track_bright - 32.0)
        white_thresh = max(self._dark_floor_gray_max + 10.0, track_bright - 25.0)

        # Forward center blockage in the far band (top 35%) and close turn-in band (18%..45%).
        top_end = max(1, int(round(0.35 * bev_h)))
        c_x0 = int(round(0.35 * bev_w))
        c_x1 = max(c_x0 + 1, int(round(0.65 * bev_w)))
        ctr_valid = valid_mask[:top_end, c_x0:c_x1]
        ctr_count = int(np.count_nonzero(ctr_valid))
        if ctr_count < 20:
            return (0.0, 0.0)

        ctr_blocked_close = 1.0
        if off_mat_mask is not None:
            ctr_non_tape = ctr_valid & (raw_binary_bev[:top_end, c_x0:c_x1] == 0)
            non_tape_count = int(np.count_nonzero(ctr_non_tape))
            if non_tape_count >= 15:
                ctr_blocked_frac = float(
                    np.count_nonzero(off_mat_mask[:top_end, c_x0:c_x1][ctr_non_tape])
                ) / float(non_tape_count)
            else:
                ctr_blocked_frac = float(
                    np.count_nonzero(off_mat_mask[:top_end, c_x0:c_x1][ctr_valid])
                ) / float(ctr_count)

            close_y0 = int(round(0.18 * bev_h))
            close_y1 = max(close_y0 + 1, int(round(0.45 * bev_h)))
            close_valid = valid_mask[close_y0:close_y1, c_x0:c_x1] & (
                raw_binary_bev[close_y0:close_y1, c_x0:c_x1] == 0
            )
            close_count = int(np.count_nonzero(close_valid))
            if close_count >= 15:
                ctr_blocked_close = float(
                    np.count_nonzero(off_mat_mask[close_y0:close_y1, c_x0:c_x1][close_valid])
                ) / float(close_count)
            else:
                ctr_blocked_close = ctr_blocked_frac
        else:
            ctr_gray = bev_gray[:top_end, c_x0:c_x1]
            ctr_blocked_frac = float(
                np.count_nonzero(ctr_gray[ctr_valid] < dark_thresh)
            ) / float(ctr_count)

        # Measure horizontal/diagonal tape barrier in the upper-mid band (before 45% crop).
        h_y0 = int(round(0.06 * bev_h))
        h_y1 = max(h_y0 + 1, int(round(0.48 * bev_h)))
        h_x0 = int(round(0.25 * bev_w))
        h_x1 = max(h_x0 + 1, int(round(0.75 * bev_w)))
        h_band = raw_binary_bev[h_y0:h_y1, h_x0:h_x1] > 0
        max_row_cov = float(np.max(np.mean(h_band, axis=1))) if h_band.size else 0.0

        # Trigger when forward center is leaving the mat OR a broad horizontal curve
        # barrier cuts across the upper corridor.
        barrier_trigger = off_mat_mask is not None and max_row_cov >= 0.30
        if ctr_blocked_frac < 0.32 and not barrier_trigger:
            return (0.0, 0.0)

        raw_strength = (
            (ctr_blocked_frac - 0.30) / (0.65 - 0.30)
            if ctr_blocked_frac >= 0.32
            else 0.0
        )
        if barrier_trigger:
            raw_strength = max(raw_strength, (max_row_cov - 0.24) / 0.28)
        if max_row_cov >= 0.18 and ctr_blocked_frac >= 0.32:
            raw_strength += 0.15
        strength = float(np.clip(raw_strength, 0.0, 1.0))

        # Compare left vs. right on-mat openness in the upper-mid band.
        w_y0 = int(round(0.15 * bev_h))
        w_y1 = max(w_y0 + 1, int(round(0.55 * bev_h)))
        l_x0 = int(round(0.04 * bev_w))
        l_x1 = max(l_x0 + 1, int(round(0.48 * bev_w)))
        r_x0 = int(round(0.52 * bev_w))
        r_x1 = max(r_x0 + 1, int(round(0.96 * bev_w)))

        l_mask = valid_mask[w_y0:w_y1, l_x0:l_x1] & (raw_binary_bev[w_y0:w_y1, l_x0:l_x1] == 0)
        r_mask = valid_mask[w_y0:w_y1, r_x0:r_x1] & (raw_binary_bev[w_y0:w_y1, r_x0:r_x1] == 0)
        l_area = max(1, (w_y1 - w_y0) * (l_x1 - l_x0))
        r_area = max(1, (w_y1 - w_y0) * (r_x1 - r_x0))
        if off_mat_mask is not None:
            l_open = float(
                np.count_nonzero(~off_mat_mask[w_y0:w_y1, l_x0:l_x1] & l_mask)
            ) / float(l_area)
            r_open = float(
                np.count_nonzero(~off_mat_mask[w_y0:w_y1, r_x0:r_x1] & r_mask)
            ) / float(r_area)
        else:
            l_open = float(
                np.count_nonzero(bev_gray[w_y0:w_y1, l_x0:l_x1][l_mask] >= white_thresh)
            ) / float(l_area)
            r_open = float(
                np.count_nonzero(bev_gray[w_y0:w_y1, r_x0:r_x1][r_mask] >= white_thresh)
            ) / float(r_area)

        asymmetry = r_open - l_open
        if abs(asymmetry) < 0.08:
            # When using Lab+V off-mat detection, still emit a neutral slowdown cue
            # (direction=0.0, strength>0) so the car decelerates before the curve.
            if off_mat_mask is not None and strength >= 0.35:
                return (0.0, float(np.clip(strength * 0.85, 0.0, 1.0)))
            return (0.0, 0.0)
        direction = float(np.clip(asymmetry / 0.35, -1.0, 1.0))
        # Stage turn-in: when the off-mat edge is still only in the far band
        # (close turn-in band is still mostly on-mat), keep full slowdown strength
        # while scaling steering direction down so the car brakes BEFORE turning
        # instead of slamming full lock too early on the straightaway.
        if (
            off_mat_mask is not None
            and ctr_blocked_close < 0.25
            and not barrier_trigger
        ):
            direction *= 0.25
        return (direction, strength)

    @staticmethod
    def _split_solid_and_dashed(
        binary_bev: np.ndarray, *, allow_wide_curves: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Split active BEV markings into continuous borders and short dash segments.

        Continuous borders include tall vertical segments and, when
        ``allow_wide_curves`` is True, long horizontal/diagonal curve arcs.
        Short disconnected dashes are returned separately for the dashed-line
        compass instead of being discarded.
        """
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_bev, connectivity=8
        )
        if num_labels <= 1:
            empty = np.zeros_like(binary_bev)
            return (empty, empty.copy())
        heights = stats[:, cv2.CC_STAT_HEIGHT]
        widths = stats[:, cv2.CC_STAT_WIDTH]
        areas = stats[:, cv2.CC_STAT_AREA]
        min_vertical_span = max(3, binary_bev.shape[0] // 5)
        keep_solid = heights >= min_vertical_span
        if allow_wide_curves:
            keep_solid = keep_solid | (
                (widths >= max(52, min_vertical_span + 8))
                & (heights >= 12)
                & (areas >= 140)
            )
        keep_solid[0] = False

        keep_dash = (~keep_solid) & (heights >= 6) & (areas >= 20)
        keep_dash[0] = False

        solid_bev = np.where(keep_solid[labels], np.uint8(255), np.uint8(0))
        dashed_bev = np.where(keep_dash[labels], np.uint8(255), np.uint8(0))
        return (solid_bev, dashed_bev)

    @staticmethod
    def _filter_min_area_components(
        binary_bev: np.ndarray, *, min_area: int = 35
    ) -> np.ndarray:
        """Keep connected components with pixel area >= ``min_area``."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_bev, connectivity=8
        )
        if num_labels <= 1:
            return np.zeros_like(binary_bev)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        return np.where(keep[labels], np.uint8(255), np.uint8(0))

    @staticmethod
    def _measure_side_dashes(
        solid_bev: np.ndarray,
        dashed_bev: np.ndarray,
        base_x: int,
        lane_width_px: float,
    ) -> tuple[float, float]:
        """Count dashed-centerline pixels in parallel strips left/right of a solid line.

        Traces the solid border upward from ``base_x`` so diagonal borders are
        followed accurately across the entire active BEV height.
        """
        bev_h, bev_w = solid_bev.shape
        num_bands = 12
        band_h = max(1, bev_h // num_bands)
        inner_off = int(round(0.24 * lane_width_px))
        outer_off = int(round(0.78 * lane_width_px))
        current_x = float(base_x)
        left_px = 0.0
        right_px = 0.0
        tracked_any = False

        for band_idx in range(num_bands):
            y_hi = bev_h - band_idx * band_h
            y_lo = max(0, y_hi - band_h)
            x_lo = max(0, int(round(current_x)) - 28)
            x_hi = min(bev_w, int(round(current_x)) + 29)
            solid_band = solid_bev[y_lo:y_hi, x_lo:x_hi]
            _, sx = np.nonzero(solid_band)
            if sx.size >= 4:
                current_x = float(x_lo) + float(np.mean(sx))
                tracked_any = True
            elif not tracked_any:
                continue
            else:
                continue

            cx = int(round(current_x))
            l0 = max(0, cx - outer_off)
            l1 = max(0, cx - inner_off)
            if l1 > l0:
                left_px += float(np.count_nonzero(dashed_bev[y_lo:y_hi, l0:l1]))
            r0 = min(bev_w, cx + inner_off)
            r1 = min(bev_w, cx + outer_off)
            if r1 > r0:
                right_px += float(np.count_nonzero(dashed_bev[y_lo:y_hi, r0:r1]))
        return (left_px, right_px)

    @staticmethod
    def _count_band_pixels(
        mask: np.ndarray, x_start: int, x_end: int
    ) -> float:
        """Count foreground pixels in ``mask[:, x_start:x_end]``."""
        w = mask.shape[1]
        lo = max(0, min(w, int(x_start)))
        hi = max(0, min(w, int(x_end)))
        if hi <= lo:
            return 0.0
        return float(np.count_nonzero(mask[:, lo:hi]))

    @staticmethod
    def _remove_short_components(binary_bev: np.ndarray) -> np.ndarray:
        """Suppress short disconnected markings before fusing continuous borders."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_bev, connectivity=8
        )
        if num_labels <= 1:
            return np.zeros_like(binary_bev)
        min_vertical_span = max(3, binary_bev.shape[0] // 5)
        keep = stats[:, cv2.CC_STAT_HEIGHT] >= min_vertical_span
        keep[0] = False
        return np.where(keep[labels], np.uint8(255), np.uint8(0))

    @staticmethod
    def _dark_surface_fraction(
        surface_gray: np.ndarray,
        surface_valid: np.ndarray,
        binary_region: np.ndarray,
        x_start: int,
        x_end: int,
        dark_threshold: float,
    ) -> float | None:
        """Return fraction of valid non-marking pixels in ``[x_start, x_end)`` below threshold."""
        w = surface_gray.shape[1]
        lo = max(0, min(w, int(x_start)))
        hi = max(0, min(w, int(x_end)))
        if hi - lo < 3:
            return None
        valid_non_tape = surface_valid[:, lo:hi] & (binary_region[:, lo:hi] == 0)
        count = int(np.count_nonzero(valid_non_tape))
        if count < 10:
            return None
        dark_count = int(
            np.count_nonzero(surface_gray[:, lo:hi][valid_non_tape] < dark_threshold)
        )
        return float(dark_count) / float(count)

    @staticmethod
    def _off_mat_fraction(
        off_mat_region: np.ndarray,
        surface_valid: np.ndarray,
        binary_region: np.ndarray,
        x_start: int,
        x_end: int,
    ) -> float | None:
        """Return fraction of valid non-marking pixels in ``[x_start, x_end)`` marked off-mat."""
        w = off_mat_region.shape[1]
        lo = max(0, min(w, int(x_start)))
        hi = max(0, min(w, int(x_end)))
        if hi - lo < 3:
            return None
        valid_non_tape = surface_valid[:, lo:hi] & (binary_region[:, lo:hi] == 0)
        count = int(np.count_nonzero(valid_non_tape))
        if count < 10:
            return None
        off_count = int(np.count_nonzero(off_mat_region[:, lo:hi][valid_non_tape]))
        return float(off_count) / float(count)

    def _find_border_peaks(
        self,
        histogram: np.ndarray,
        midpoint: int,
        *,
        expected_center_x: float | None = None,
        surface_gray: np.ndarray | None = None,
        surface_valid: np.ndarray | None = None,
        binary_region: np.ndarray | None = None,
        solid_bev: np.ndarray | None = None,
        active_raw_bev: np.ndarray | None = None,
        dashed_bev: np.ndarray | None = None,
        off_mat_region: np.ndarray | None = None,
    ) -> tuple[int | None, int | None]:
        """Find nominal-width road boundaries using dark-floor, Lab mat, and dashed-line cues."""
        if histogram.size == 0 or float(np.max(histogram)) <= 0.0:
            return (None, None)

        kernel = np.ones(5, dtype=np.float64) / 5.0
        smooth = np.convolve(histogram.astype(np.float64), kernel, mode="same")
        peak_thresh = max(2.0, 0.18 * float(np.max(smooth)))
        active = np.flatnonzero(smooth >= peak_thresh)
        if active.size == 0:
            return (None, None)

        local_maxima = np.flatnonzero(
            (smooth[1:-1] >= smooth[:-2])
            & (smooth[1:-1] >= smooth[2:])
            & (smooth[1:-1] >= peak_thresh)
        ) + 1
        if smooth[0] >= smooth[1] and smooth[0] >= peak_thresh:
            local_maxima = np.insert(local_maxima, 0, 0)
        if smooth[-1] >= smooth[-2] and smooth[-1] >= peak_thresh:
            local_maxima = np.append(local_maxima, smooth.size - 1)
        if local_maxima.size == 0:
            local_maxima = np.array([int(np.argmax(smooth))], dtype=np.int64)

        splits = np.where(np.diff(local_maxima) > 4)[0] + 1
        clusters = np.split(local_maxima, splits)
        peaks = [
            int(c[int(np.argmax(smooth[c]))]) for c in clusters if c.size > 0
        ]
        if not peaks:
            return (None, None)

        dark_threshold: float | None = None
        if (
            surface_gray is not None
            and surface_valid is not None
            and binary_region is not None
        ):
            valid_pixels = surface_gray[surface_valid & (binary_region == 0)]
            if valid_pixels.size >= 20:
                track_bright = float(np.percentile(valid_pixels, 80))
                dark_threshold = track_bright - 32.0
                if self._dark_floor_gray_max is not None:
                    dark_threshold = max(dark_threshold, self._dark_floor_gray_max)

        # Reject step-edge artifacts where an immediate exterior strip drops
        # directly onto the dark off-board floor instead of bright track surface.
        if (
            dark_threshold is not None
            and surface_gray is not None
            and surface_valid is not None
            and binary_region is not None
        ):
            filtered_peaks: list[int] = []
            for peak in peaks:
                left_adj = self._dark_surface_fraction(
                    surface_gray,
                    surface_valid,
                    binary_region,
                    peak - 16,
                    peak - 4,
                    dark_threshold,
                )
                right_adj = self._dark_surface_fraction(
                    surface_gray,
                    surface_valid,
                    binary_region,
                    peak + 4,
                    peak + 16,
                    dark_threshold,
                )
                left_is_floor = left_adj is not None and left_adj >= 0.60
                right_is_floor = right_adj is not None and right_adj >= 0.60
                # Keep real outer borders (bright white road on one side, dark floor on the outside);
                # only discard peaks surrounded by dark off-board floor on both sides.
                if not (left_is_floor and right_is_floor):
                    filtered_peaks.append(peak)
            peaks = filtered_peaks
            if not peaks:
                return (None, None)

        if self._whole_road_mode and len(peaks) >= 3:
            dash_check_region = (
                active_raw_bev if active_raw_bev is not None else binary_region
            )
            triple_candidates: list[tuple[int, int, float]] = []
            for i in range(len(peaks)):
                for j in range(i + 1, len(peaks)):
                    for k in range(j + 1, len(peaks)):
                        p_left, p_mid, p_right = peaks[i], peaks[j], peaks[k]
                        span = p_right - p_left
                        if span < self._min_lane_separation_px:
                            continue
                        mid_err = abs(p_mid - 0.5 * (p_left + p_right))
                        if mid_err > max(8.0, 0.22 * span):
                            continue
                        if dash_check_region is not None:
                            left_d = self._is_peak_dashed(dash_check_region, p_left)
                            mid_d = self._is_peak_dashed(dash_check_region, p_mid)
                            right_d = self._is_peak_dashed(dash_check_region, p_right)
                            # Reject fake triples (e.g. adjacent_border, our_left_border, our_dashed)
                            # where an outer peak is dashed while the middle peak is solid.
                            if not mid_d and (left_d or right_d):
                                continue
                        if (
                            dark_threshold is not None
                            and surface_gray is not None
                            and surface_valid is not None
                            and binary_region is not None
                        ):
                            interior_dark = (
                                self._off_mat_fraction(
                                    off_mat_region,
                                    surface_valid,
                                    binary_region,
                                    p_left + 4,
                                    p_right - 4,
                                )
                                if off_mat_region is not None
                                else self._dark_surface_fraction(
                                    surface_gray,
                                    surface_valid,
                                    binary_region,
                                    p_left + 4,
                                    p_right - 4,
                                    dark_threshold,
                                )
                            )
                            if interior_dark is not None and interior_dark >= 0.30:
                                continue
                        center_x = 0.5 * (p_left + p_right)
                        ref_x = (
                            expected_center_x
                            if expected_center_x is not None
                            else float(midpoint)
                        )
                        score = abs(center_x - ref_x) + 0.5 * mid_err
                        if dashed_bev is not None:
                            mid_dash_px = self._count_band_pixels(
                                dashed_bev, p_mid - 14, p_mid + 15
                            )
                            if mid_dash_px >= 40.0:
                                score -= 25.0
                        triple_candidates.append((p_left, p_right, score))
            if triple_candidates:
                best_left, best_right, _ = min(
                    triple_candidates, key=lambda item: item[2]
                )
                self._confirmed_pair_width_px = float(best_right - best_left)
                return (best_left, best_right)

        candidate_pairs = [
            (left, right)
            for index, left in enumerate(peaks)
            for right in peaks[index + 1 :]
            if right - left >= self._min_lane_separation_px
        ]
        if (
            candidate_pairs
            and dark_threshold is not None
            and surface_gray is not None
            and surface_valid is not None
            and binary_region is not None
        ):
            valid_pairs: list[tuple[int, int]] = []
            for left, right in candidate_pairs:
                interior_dark = (
                    self._off_mat_fraction(
                        off_mat_region,
                        surface_valid,
                        binary_region,
                        left + 4,
                        right - 4,
                    )
                    if off_mat_region is not None
                    else self._dark_surface_fraction(
                        surface_gray,
                        surface_valid,
                        binary_region,
                        left + 4,
                        right - 4,
                        dark_threshold,
                    )
                )
                if interior_dark is None or interior_dark < 0.25:
                    valid_pairs.append((left, right))
            candidate_pairs = valid_pairs

        # Reject false pairs spanning an empty white/pink median island between
        # parallel track legs when dashed-centerline evidence lies OUTSIDE one border.
        if (
            self._whole_road_mode
            and candidate_pairs
            and solid_bev is not None
            and dashed_bev is not None
        ):
            compass_pairs: list[tuple[int, int]] = []
            for left, right in candidate_pairs:
                span = right - left
                is_full_width = abs(span - self._lane_width_px) <= max(
                    8.0, 0.35 * self._lane_width_px
                )
                if not is_full_width:
                    compass_pairs.append((left, right))
                    continue
                mid_lo = int(round(left + 0.22 * span))
                mid_hi = int(round(right - 0.22 * span))
                interior_dashes = self._count_band_pixels(dashed_bev, mid_lo, mid_hi)
                l_out_dashes, _ = self._measure_side_dashes(
                    solid_bev, dashed_bev, left, self._lane_width_px
                )
                _, r_out_dashes = self._measure_side_dashes(
                    solid_bev, dashed_bev, right, self._lane_width_px
                )
                outside_dashes = max(l_out_dashes, r_out_dashes)
                if interior_dashes < 40.0 and outside_dashes >= 90.0:
                    continue
                compass_pairs.append((left, right))
            candidate_pairs = compass_pairs

        if candidate_pairs:
            def pair_score(pair: tuple[int, int]) -> float:
                center_x = (pair[0] + pair[1]) / 2.0
                center_error = abs(
                    center_x
                    - (
                        expected_center_x
                        if expected_center_x is not None
                        else float(midpoint)
                    )
                )
                center_weight = 2.0 if expected_center_x is not None else 0.08
                score = (
                    abs((pair[1] - pair[0]) - self._lane_width_px)
                    + center_weight * center_error
                )
                if self._whole_road_mode and dashed_bev is not None:
                    span = pair[1] - pair[0]
                    mid_dashes = self._count_band_pixels(
                        dashed_bev,
                        int(round(pair[0] + 0.22 * span)),
                        int(round(pair[1] - 0.22 * span)),
                    )
                    if mid_dashes >= 60.0:
                        score -= 40.0
                return score

            best_pair = min(
                candidate_pairs,
                key=pair_score,
            )
            width_error = abs(
                (best_pair[1] - best_pair[0]) - self._lane_width_px
            )
            if width_error <= max(8.0, 0.35 * self._lane_width_px):
                return best_pair

            # In whole-road mode, a pair separated by ~half road width is
            # (center_dashed, outer_border): extrapolate from the outer border
            # so the target stays on the whole-road center instead of a half-lane.
            if self._whole_road_mode:
                half_w = 0.5 * self._lane_width_px
                half_pairs = [
                    pair
                    for pair in candidate_pairs
                    if abs((pair[1] - pair[0]) - half_w) <= max(10.0, 0.35 * half_w)
                ]
                if half_pairs:
                    p_left, p_right = min(
                        half_pairs,
                        key=lambda pair: abs((pair[1] - pair[0]) - half_w),
                    )
                    right_ext_dark: float | None = None
                    left_ext_dark: float | None = None
                    if (
                        dark_threshold is not None
                        and surface_gray is not None
                        and surface_valid is not None
                        and binary_region is not None
                    ):
                        ext_span = int(round(half_w))
                        if off_mat_region is not None:
                            right_ext_dark = self._off_mat_fraction(
                                off_mat_region,
                                surface_valid,
                                binary_region,
                                p_right + 4,
                                p_right + ext_span,
                            )
                            left_ext_dark = self._off_mat_fraction(
                                off_mat_region,
                                surface_valid,
                                binary_region,
                                p_left - ext_span,
                                p_left - 4,
                            )
                        else:
                            right_ext_dark = self._dark_surface_fraction(
                                surface_gray,
                                surface_valid,
                                binary_region,
                                p_right + 4,
                                p_right + ext_span,
                                dark_threshold,
                            )
                            left_ext_dark = self._dark_surface_fraction(
                                surface_gray,
                                surface_valid,
                                binary_region,
                                p_left - ext_span,
                                p_left - 4,
                                dark_threshold,
                            )
                    right_is_outer = right_ext_dark is not None and right_ext_dark >= 0.25
                    left_is_outer = left_ext_dark is not None and left_ext_dark >= 0.25
                    if right_is_outer and not left_is_outer:
                        return (None, p_right)
                    if left_is_outer and not right_is_outer:
                        return (p_left, None)
                    dash_check_region = (
                        active_raw_bev if active_raw_bev is not None else binary_region
                    )
                    if dash_check_region is not None:
                        left_dashed = self._is_peak_dashed(dash_check_region, p_left)
                        right_dashed = self._is_peak_dashed(dash_check_region, p_right)
                        if left_dashed and not right_dashed:
                            # (dashed center, solid right outer border) -> road center is p_left.
                            return (None, p_right)
                        if right_dashed and not left_dashed:
                            # (solid left outer border, dashed center) -> road center is p_right.
                            return (p_left, None)
                    if dashed_bev is not None:
                        l_dash_px = self._count_band_pixels(
                            dashed_bev, p_left - 18, p_left + 19
                        )
                        r_dash_px = self._count_band_pixels(
                            dashed_bev, p_right - 18, p_right + 19
                        )
                        if l_dash_px >= 40.0 and l_dash_px >= 2.0 * r_dash_px:
                            return (None, p_right)
                        if r_dash_px >= 40.0 and r_dash_px >= 2.0 * l_dash_px:
                            return (p_left, None)
                    ref_x = (
                        expected_center_x
                        if expected_center_x is not None
                        else float(midpoint)
                    )
                    # If p_right is right outer border, whole-road center is ~p_left.
                    # If p_left is left outer border, whole-road center is ~p_right.
                    if abs(float(p_left) - ref_x) <= abs(float(p_right) - ref_x):
                        return (None, p_right)
                    return (p_left, None)

        if (
            self._whole_road_mode
            and len(peaks) >= 2
            and solid_bev is not None
            and dashed_bev is not None
        ):
            def _single_peak_key(peak: int) -> tuple[float, float]:
                l_d, r_d = self._measure_side_dashes(
                    solid_bev, dashed_bev, peak, self._lane_width_px
                )
                best_dash = max(l_d, r_d)
                return (1.0 if best_dash >= 50.0 else 0.0, best_dash + float(smooth[peak]))

            single = max(peaks, key=_single_peak_key)
        else:
            single = max(peaks, key=lambda peak: smooth[peak])
        if (
            dark_threshold is not None
            and surface_gray is not None
            and surface_valid is not None
            and binary_region is not None
        ):
            lane_w = int(round(self._lane_width_px))
            check_span = min(lane_w, 72) if self._whole_road_mode else lane_w
            interior_thresh = (
                self._dark_floor_gray_max
                if self._dark_floor_gray_max is not None
                else dark_threshold
            )
            interior_ratio_thresh = (
                0.40 if self._dark_floor_gray_max is not None else 0.25
            )
            if off_mat_region is not None:
                left_interior_dark = self._off_mat_fraction(
                    off_mat_region,
                    surface_valid,
                    binary_region,
                    single - check_span + 4,
                    single - 4,
                )
                right_interior_dark = self._off_mat_fraction(
                    off_mat_region,
                    surface_valid,
                    binary_region,
                    single + 4,
                    single + check_span - 4,
                )
            else:
                left_interior_dark = self._dark_surface_fraction(
                    surface_gray,
                    surface_valid,
                    binary_region,
                    single - check_span + 4,
                    single - 4,
                    interior_thresh,
                )
                right_interior_dark = self._dark_surface_fraction(
                    surface_gray,
                    surface_valid,
                    binary_region,
                    single + 4,
                    single + check_span - 4,
                    interior_thresh,
                )
            left_off_board = (
                left_interior_dark is not None
                and left_interior_dark >= interior_ratio_thresh
            )
            right_off_board = (
                right_interior_dark is not None
                and right_interior_dark >= interior_ratio_thresh
            )
            if left_off_board and right_off_board:
                return (None, None)
            if right_off_board and not left_off_board:
                return (None, single)
            if left_off_board and not right_off_board:
                return (single, None)

            # Dashed-Line Compass: when both sides are bright mat (e.g. inner loop
            # margin), the side containing dashed-centerline segments is ALWAYS the
            # road interior — overriding any stale expected_center_x.
            if (
                self._whole_road_mode
                and solid_bev is not None
                and dashed_bev is not None
            ):
                l_dash_px, r_dash_px = self._measure_side_dashes(
                    solid_bev, dashed_bev, single, self._lane_width_px
                )
                if r_dash_px >= 50.0 and r_dash_px >= 2.0 * l_dash_px:
                    return (single, None)
                if l_dash_px >= 50.0 and l_dash_px >= 2.0 * r_dash_px:
                    return (None, single)

            # In whole-road mode, a single peak with bright road on BOTH sides
            # is treated as the central dashed line (0px shift) ONLY when it exhibits
            # dashed/interrupted vertical coverage (< 72%) and stays near the expected
            # centerline; a continuous solid line is always an outer road border.
            dash_check_region = (
                active_raw_bev if active_raw_bev is not None else binary_region
            )
            if (
                self._whole_road_mode
                and left_interior_dark is not None
                and right_interior_dark is not None
                and left_interior_dark < 0.25
                and right_interior_dark < 0.25
                and self._is_peak_dashed(dash_check_region, single)
                and (
                    expected_center_x is None
                    or abs(float(single) - expected_center_x) <= 35.0
                )
            ):
                self._single_peak_is_center = True
                return (single, None)

        if expected_center_x is not None:
            as_left_center = float(single) + 0.5 * self._lane_width_px
            as_right_center = float(single) - 0.5 * self._lane_width_px
            if abs(as_left_center - expected_center_x) <= abs(
                as_right_center - expected_center_x
            ):
                return (single, None)
            return (None, single)

        return (single, None) if single < midpoint else (None, single)

    def _is_candidate_off_board(
        self,
        left_base: int | None,
        right_base: int | None,
        midpoint: int,
        surface_gray: np.ndarray,
        surface_valid: np.ndarray,
        binary_region: np.ndarray,
        *,
        off_mat_region: np.ndarray | None = None,
    ) -> bool:
        """Return True if the candidate road interior or car side is off-mat/dark floor."""
        if self._dark_floor_gray_max is None:
            return False
        bev_w = surface_gray.shape[1]
        lane_w = int(round(self._lane_width_px))
        if self._single_peak_is_center and left_base is not None and right_base is None:
            half_w = lane_w // 2
            cand_left, cand_right = left_base - half_w, left_base + half_w
        elif left_base is not None and right_base is not None:
            cand_left, cand_right = left_base, right_base
        elif left_base is not None:
            cand_left, cand_right = left_base, left_base + lane_w
        elif right_base is not None:
            cand_left, cand_right = right_base - lane_w, right_base
        else:
            return True

        interior_dark = (
            self._off_mat_fraction(
                off_mat_region,
                surface_valid,
                binary_region,
                cand_left + 4,
                cand_right - 4,
            )
            if off_mat_region is not None
            else self._dark_surface_fraction(
                surface_gray,
                surface_valid,
                binary_region,
                cand_left + 4,
                cand_right - 4,
                self._dark_floor_gray_max,
            )
        )
        if interior_dark is not None and interior_dark > 0.40:
            return True

        right_near_dark = self._dark_surface_fraction(
            surface_gray,
            surface_valid,
            binary_region,
            midpoint,
            min(bev_w, midpoint + 48),
            self._dark_floor_gray_max,
        )
        right_half_dark = self._dark_surface_fraction(
            surface_gray,
            surface_valid,
            binary_region,
            midpoint,
            bev_w,
            self._dark_floor_gray_max,
        )
        if (
            right_near_dark is not None
            and right_near_dark > 0.45
            and right_half_dark is not None
            and right_half_dark > 0.75
        ):
            return True

        left_near_dark = self._dark_surface_fraction(
            surface_gray,
            surface_valid,
            binary_region,
            max(0, midpoint - 48),
            midpoint,
            self._dark_floor_gray_max,
        )
        left_half_dark = self._dark_surface_fraction(
            surface_gray,
            surface_valid,
            binary_region,
            0,
            midpoint,
            self._dark_floor_gray_max,
        )
        if (
            left_near_dark is not None
            and left_near_dark > 0.45
            and left_half_dark is not None
            and left_half_dark > 0.75
        ):
            return True

        return False

    def _empty_detection(
        self, bev_width: int, *, surface_on_mat: bool = True
    ) -> LaneGeometry:
        """Return empty geometry and clear any incomplete continuity confirmation."""
        self._pending_center_x = None
        self._pending_center_count = 0
        return self._empty_geometry(bev_width, surface_on_mat=surface_on_mat)

    def _apply_centerline_continuity(
        self, geometry: LaneGeometry, image_width: int, image_height: int
    ) -> LaneGeometry:
        """Reject isolated hypothesis jumps and bound confirmed centerline movement."""
        max_jump = self._continuity_max_jump_px
        if (
            max_jump is None
            or geometry.confidence <= 0.0
            or geometry.centerline_points.size == 0
        ):
            return geometry

        anchor_y = 0.91 * float(image_height - 1)
        center_x = float(np.polyval(geometry.poly_coeffs, anchor_y))
        previous = self._previous_geometry
        if previous is None:
            self._previous_geometry = geometry
            return geometry

        sample_y = np.unique(
            np.append(geometry.centerline_points[:, 1], anchor_y)
        )
        current_x = np.polyval(geometry.poly_coeffs, sample_y)
        previous_xs = np.polyval(previous.poly_coeffs, sample_y)
        displacement = current_x - previous_xs
        max_displacement = float(np.max(np.abs(displacement)))
        if max_displacement <= max_jump:
            self._previous_geometry = geometry
            self._pending_center_x = None
            self._pending_center_count = 0
            return geometry

        tolerance = max(4.0, 0.5 * max_jump)
        if (
            self._pending_center_x is not None
            and abs(center_x - self._pending_center_x) <= tolerance
        ):
            self._pending_center_count += 1
        else:
            self._pending_center_x = center_x
            self._pending_center_count = 1

        if self._pending_center_count < 2:
            return replace(
                previous,
                confidence=min(previous.confidence, geometry.confidence) * 0.75,
            )

        blend = max_jump / max_displacement
        bounded_points = np.column_stack(
            (previous_xs + blend * displacement, sample_y)
        )
        bounded_geometry = self._lane_math.analyze_centerline(
            bounded_points,
            image_width=image_width,
            image_height=image_height,
            confidence=geometry.confidence * 0.85,
            left_points=geometry.left_points,
            right_points=geometry.right_points,
            is_extrapolated=geometry.is_extrapolated,
        )
        self._previous_geometry = bounded_geometry
        self._pending_center_x = center_x
        return bounded_geometry

    def _sliding_window_points(
        self,
        nonzero_x: np.ndarray,
        nonzero_y: np.ndarray,
        base_x: int,
        image_height: int,
        *,
        margin_px: int | None = None,
    ) -> np.ndarray:
        """Collect ``(N, 2)`` ``(x, y)`` lane points using vertical sliding windows."""
        window_height = max(1, image_height // self._num_windows)
        effective_margin = self._window_margin_px if margin_px is None else margin_px
        current_x = base_x
        selected_indices: list[np.ndarray] = []
        empty_streak = 0

        for window_idx in range(self._num_windows):
            win_y_high = image_height - window_idx * window_height
            win_y_low = max(0, win_y_high - window_height)
            win_x_low = current_x - effective_margin
            win_x_high = current_x + effective_margin

            in_window = (
                (nonzero_y >= win_y_low)
                & (nonzero_y < win_y_high)
                & (nonzero_x >= win_x_low)
                & (nonzero_x < win_x_high)
            )
            good_inds = np.flatnonzero(in_window)
            if good_inds.size > 0:
                selected_indices.append(good_inds)
                empty_streak = 0
                if good_inds.size >= self._min_pixels_recenter:
                    current_x = int(np.mean(nonzero_x[good_inds]))
            elif self._whole_road_mode:
                if selected_indices:
                    empty_streak += 1
                    if empty_streak >= 2:
                        break
            elif self._use_border_fusion:
                break

        if not selected_indices:
            return np.empty((0, 2), dtype=np.float64)

        merged = np.concatenate(selected_indices)
        if merged.size < self._min_lane_pixels:
            return np.empty((0, 2), dtype=np.float64)
        return np.column_stack((nonzero_x[merged], nonzero_y[merged])).astype(np.float64)

    @staticmethod
    def _is_peak_dashed(binary_region: np.ndarray, peak_x: int) -> bool:
        """Return True if the marking around ``peak_x`` has an internal dashed gap.

        A continuous solid outer border clipped at the top/bottom of the BEV forms
        a single contiguous black segment (0 internal gaps) even if its overall
        coverage is < 72%. A genuine dashed center line must exhibit at least one
        internal white gap (>= 3 consecutive empty rows) between two black dashes.
        """
        if binary_region.size == 0 or binary_region.shape[0] < 8:
            return False
        w = binary_region.shape[1]
        lo = max(0, int(peak_x) - 10)
        hi = min(w, int(peak_x) + 11)
        if hi <= lo:
            return False
        row_has_px = np.any(binary_region[:, lo:hi] > 0, axis=1)
        active_rows = np.flatnonzero(row_has_px)
        if active_rows.size < 4:
            return False
        coverage = float(active_rows.size) / float(row_has_px.size)
        if coverage >= 0.72:
            return False
        # Require at least one internal white gap >= 3 rows between two black segments.
        internal = ~row_has_px[int(active_rows[0]) : int(active_rows[-1]) + 1]
        if not np.any(internal):
            return False
        padded = np.concatenate(([False], internal, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        max_gap = int(np.max(ends - starts)) if starts.size > 0 else 0
        return max_gap >= 3

    def _try_fit(
        self, points: np.ndarray, *, bev_height: int | None = None
    ) -> np.ndarray | None:
        """Attempt polynomial fit on ``points``, weighting near-field rows in live mode."""
        if points.shape[0] < self._min_lane_pixels:
            return None
        try:
            if self._whole_road_mode and bev_height is not None and bev_height > 1:
                ys = points[:, 1]
                xs = points[:, 0]
                y_span = float(np.ptp(ys))
                if y_span <= 1e-6:
                    return None
                y_norm = np.clip(ys / float(bev_height - 1), 0.0, 1.0)
                weights = 1.0 + 2.0 * np.square(y_norm)
                # Prevent quadratic blow-up when extrapolating a short curved arc
                # (e.g. < 45px vertical span in a sharp wide curve) to the lookahead row.
                fit_deg = 1 if (y_span < 45.0 and self._lane_math.degree >= 2) else self._lane_math.degree
                coeffs = np.polyfit(ys, xs, deg=fit_deg, w=weights)
                if not np.all(np.isfinite(coeffs)):
                    return None
                if fit_deg < self._lane_math.degree:
                    pad = np.zeros(self._lane_math.degree - fit_deg, dtype=np.float64)
                    coeffs = np.concatenate((pad, coeffs))
                return np.asarray(coeffs, dtype=np.float64)
            return self._lane_math.fit_polynomial(points, degree=self._lane_math.degree)
        except (LaneDetectionError, np.linalg.LinAlgError, ValueError):
            return None

    def _compute_confidence(
        self,
        left_pts: np.ndarray,
        right_pts: np.ndarray,
        left_coeffs: np.ndarray | None,
        right_coeffs: np.ndarray | None,
        is_extrapolated: bool,
        bev_height: int,
    ) -> float:
        """Compute detection confidence in ``(0.0, 1.0]`` from pixel support and span."""
        total_pts = left_pts.shape[0] + right_pts.shape[0]
        pixel_score = min(1.0, total_pts / float(self._min_lane_pixels * 8))

        all_y = (
            np.concatenate([pts[:, 1] for pts in (left_pts, right_pts) if pts.shape[0] > 0])
        )
        span_score = min(1.0, float(np.ptp(all_y)) / max(1.0, 0.5 * float(bev_height)))
        base_conf = 0.5 * pixel_score + 0.5 * span_score
        if is_extrapolated:
            base_conf *= 0.75
        if self._use_border_fusion:
            base_conf *= self._fit_quality(
                left_pts, right_pts, left_coeffs, right_coeffs
            )
        return float(np.clip(max(0.2, base_conf), 0.0, 1.0))

    def _fit_quality(
        self,
        left_pts: np.ndarray,
        right_pts: np.ndarray,
        left_coeffs: np.ndarray | None,
        right_coeffs: np.ndarray | None,
    ) -> float:
        """Reduce confidence for poor boundary fits or implausible lane widths."""
        quality = 1.0
        residual_scale = max(2.0, 0.12 * self._lane_width_px)
        fitted: list[tuple[np.ndarray, np.ndarray]] = []
        for points, coeffs in (
            (left_pts, left_coeffs),
            (right_pts, right_coeffs),
        ):
            if points.size == 0 or coeffs is None:
                continue
            residual = points[:, 0] - np.polyval(coeffs, points[:, 1])
            rmse = float(np.sqrt(np.mean(np.square(residual))))
            quality *= 1.0 / (1.0 + (rmse / residual_scale) ** 2)
            fitted.append((points, coeffs))

        if len(fitted) == 2:
            lower_y = max(float(np.min(fitted[0][0][:, 1])), float(np.min(fitted[1][0][:, 1])))
            upper_y = min(float(np.max(fitted[0][0][:, 1])), float(np.max(fitted[1][0][:, 1])))
            if upper_y > lower_y:
                sample_y = np.linspace(lower_y, upper_y, 12, dtype=np.float64)
                lane_widths = np.polyval(fitted[1][1], sample_y) - np.polyval(
                    fitted[0][1], sample_y
                )
                if np.any(lane_widths <= 0.0):
                    return 0.0
                expected_width = (
                    self._confirmed_pair_width_px
                    if self._confirmed_pair_width_px is not None
                    else self._lane_width_px
                )
                width_error = float(
                    np.median(np.abs(lane_widths - expected_width))
                    / expected_width
                )
                quality *= 1.0 / (1.0 + (width_error / 0.25) ** 2)
        return quality

    @staticmethod
    def _empty_geometry(
        bev_width: int, *, surface_on_mat: bool = True
    ) -> LaneGeometry:
        """Return a safe fallback ``LaneGeometry`` with ``confidence=0.0``."""
        return LaneGeometry(
            centerline_points=np.empty((0, 2), dtype=np.float64),
            poly_coeffs=np.array([0.0, 0.0, float(bev_width) / 2.0], dtype=np.float64),
            lateral_offset=0.0,
            heading_error_rad=0.0,
            confidence=0.0,
            left_points=None,
            right_points=None,
            curvature_rad_inv=0.0,
            is_extrapolated=False,
            surface_on_mat=surface_on_mat,
        )
