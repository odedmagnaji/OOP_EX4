"""2D Drivable Corridor analyzer (Wall Mask + Flood-Fill + Distance Transform).

Operates on a downscaled BEV grid (default ``120x120``) for sub-2ms live
execution. Continuous dark lane boundaries and off-mat regions form watertight
walls; disconnected centerline dashes remain free space and act as a gentle
centering magnet inside the flooded corridor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from src.core.models import LaneGeometry


@dataclass(frozen=True, slots=True)
class CorridorResult:
    """Output of a single 2D drivable-corridor analysis pass."""

    geometry: LaneGeometry
    d_forward_ratio: float
    left_clearance_px: float
    right_clearance_px: float
    target_bev_xy: tuple[float, float] | None


class DrivableCorridorAnalyzer:
    """Fast 2D drivable-corridor estimator using Wall Mask, Flood-Fill, and Distance Transform.

    Designed as an opt-in Live detector helper that handles straightaways,
    angled corners, and 90-degree horizontal bends without fixed lane-width
    extrapolation or left/right border-flip ambiguity.
    """

    def __init__(
        self,
        *,
        grid_size: int = 120,
        solid_min_span_px: int = 58,
        solid_wide_curve_width_px: int = 42,
        solid_wide_curve_area_px: int = 120,
        wall_margin_px: float = 11.0,
        wall_repulsion_gain: float = 0.65,
        chroma_off_mat_dist: float = 18.0,
        dash_magnet_weight: float = 4.0,
        min_corridor_area_px: int = 220,
        max_row_step_px: int = 8,
        curve_row_step_px: int = 14,
        max_straight_width_px: int = 76,
    ) -> None:
        """Configure corridor grid size, wall thresholds, and repulsion gains."""
        self._grid: int = int(grid_size)
        self._solid_min_span: int = int(solid_min_span_px)
        self._solid_wide_curve_width: int = int(solid_wide_curve_width_px)
        self._solid_wide_curve_area: int = int(solid_wide_curve_area_px)
        self._wall_margin_px: float = float(wall_margin_px)
        self._wall_repulsion_gain: float = float(wall_repulsion_gain)
        self._chroma_off_mat_dist: float = float(chroma_off_mat_dist)
        self._dash_magnet_weight: float = float(dash_magnet_weight)
        self._min_corridor_area: int = int(min_corridor_area_px)
        self._max_row_step: int = int(max_row_step_px)
        self._curve_row_step: int = int(curve_row_step_px)
        self._max_straight_width: int = int(max_straight_width_px)

        self._close_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._close_7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._close_h9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        self._dilate_3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        # Precompute polar ray unit vectors for [-80 deg, +80 deg] in 2-deg steps.
        angles_deg = np.arange(-80.0, 80.1, 2.0, dtype=np.float64)
        self._ray_angles_rad: np.ndarray = np.deg2rad(angles_deg)
        self._ray_sin: np.ndarray = np.sin(self._ray_angles_rad)
        self._ray_cos: np.ndarray = np.cos(self._ray_angles_rad)
        self._ray_radii: np.ndarray = np.arange(6.0, 108.0, 2.0, dtype=np.float64)
        # Precompute (num_rays, num_radii) integer offsets relative to seed.
        self._ray_dx: np.ndarray = np.round(
            self._ray_sin[:, None] * self._ray_radii[None, :]
        ).astype(np.int32)
        self._ray_dy: np.ndarray = np.round(
            -self._ray_cos[:, None] * self._ray_radii[None, :]
        ).astype(np.int32)
        self._smooth_kernel: np.ndarray = np.ones(5, dtype=np.float64) / 5.0

        self._prev_target_x: float | None = None
        self._prev_target_y: float | None = None

    def reset(self) -> None:
        """Clear temporal smoothing state."""
        self._prev_target_x = None
        self._prev_target_y = None

    def analyze(
        self,
        raw_binary_bev: np.ndarray,
        bev_bgr: np.ndarray,
        valid_mask: np.ndarray,
        *,
        dark_floor_gray_max: float | None = 105.0,
        calibrated_surface_lab: np.ndarray | None = None,
    ) -> CorridorResult:
        """Compute drivable corridor geometry, forward clearance, and wall repulsion."""
        orig_h, orig_w = raw_binary_bev.shape
        g = self._grid
        scale_x = float(orig_w) / float(g)
        scale_y = float(orig_h) / float(g)

        bin_s = (
            cv2.resize(raw_binary_bev, (g, g), interpolation=cv2.INTER_AREA) > 40
        ).astype(np.uint8) * 255
        bgr_s = cv2.resize(bev_bgr, (g, g), interpolation=cv2.INTER_AREA)
        valid_s = (
            cv2.resize(
                valid_mask.astype(np.uint8), (g, g), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        v_s = np.max(bgr_s, axis=2)
        lab_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2Lab)

        off_mat_s, surface_on_mat = self._build_off_mat_mask(
            bgr_s,
            v_s,
            lab_s,
            valid_s,
            bin_s,
            dark_floor_gray_max=dark_floor_gray_max,
            calibrated_surface_lab=calibrated_surface_lab,
        )

        wall_mask_s, dash_mask_s = self._build_wall_and_dash_masks(bin_s, off_mat_s)

        free_u8 = np.where(wall_mask_s, np.uint8(0), np.uint8(255))
        seed = self._find_bumper_seed(free_u8)
        if seed is None:
            return CorridorResult(
                geometry=self._empty_geometry(orig_w, surface_on_mat=surface_on_mat),
                d_forward_ratio=0.0,
                left_clearance_px=0.0,
                right_clearance_px=0.0,
                target_bev_xy=None,
            )

        seed_x, seed_y = seed
        corridor_s = self._expand_monotone_upward_corridor(free_u8, seed_x, seed_y)
        corridor_area = int(np.count_nonzero(corridor_s))
        if corridor_area < self._min_corridor_area:
            return CorridorResult(
                geometry=self._empty_geometry(orig_w, surface_on_mat=surface_on_mat),
                d_forward_ratio=0.0,
                left_clearance_px=0.0,
                right_clearance_px=0.0,
                target_bev_xy=None,
            )

        dist_s = cv2.distanceTransform(corridor_s, cv2.DIST_L2, 5)
        max_dist = float(np.max(dist_s))
        if max_dist < 4.0:
            return CorridorResult(
                geometry=self._empty_geometry(orig_w, surface_on_mat=surface_on_mat),
                d_forward_ratio=0.0,
                left_clearance_px=0.0,
                right_clearance_px=0.0,
                target_bev_xy=None,
            )

        # Dashed-line anchor: gently pull target toward dashes inside the corridor,
        # and detect empty-bristol drift when dashes lie strictly outside a border wall.
        corridor_dash_mask = (dash_mask_s > 0) & (corridor_s > 0)
        corridor_dash_px = int(np.count_nonzero(corridor_dash_mask))
        corridor_dashes = np.where(
            corridor_dash_mask, np.float32(1.0), np.float32(0.0)
        )
        if corridor_dash_px > 0:
            dash_field = cv2.GaussianBlur(corridor_dashes, (15, 15), 0)
            dash_max = float(np.max(dash_field))
            if dash_max > 1e-6:
                dash_field /= dash_max
            score_map = dist_s + (
                self._dash_magnet_weight * dash_field * (dist_s > 6.0).astype(np.float32)
            )
        else:
            score_map = dist_s

        outside_dash_dir = self._detect_outside_dashed_road(
            corridor_s, dash_mask_s, corridor_dash_px
        )

        d_forward_ratio = self._compute_forward_clearance_ratio(
            corridor_s, dist_s, seed_x, seed_y
        )
        # Reject off-mat floor, empty borderless mat, or pinned-nose / bristol sliver
        # (no dashes inside with d_forward < 0.25): return Conf=0.0 so the car halts
        # or triggers Reverse Recovery cleanly instead of driving across empty mat.
        solid_only_s = wall_mask_s & (~off_mat_s)
        left_flanks, right_flanks = self._count_solid_flank_rows(
            corridor_s, solid_only_s
        )
        nm_y0 = max(0, int(round(0.29 * g)))
        nm_y1 = min(g, int(round(0.96 * g)))
        near_mid_dash_px = int(
            np.count_nonzero(corridor_dash_mask[nm_y0:nm_y1, :])
        )
        no_solid_borders = (
            left_flanks < 2 and right_flanks < 2 and near_mid_dash_px < 30
        )
        pinned_without_dashes = (
            corridor_dash_px == 0
            and d_forward_ratio < 0.25
            and outside_dash_dir == 0.0
            and not (left_flanks >= 12 and right_flanks >= 12)
        )
        if (
            (not surface_on_mat and d_forward_ratio < 0.15)
            or no_solid_borders
            or pinned_without_dashes
            or (
                d_forward_ratio < 0.22
                and corridor_dash_px == 0
                and self._is_sliver_against_off_mat(corridor_s, off_mat_s)
            )
        ):
            return CorridorResult(
                geometry=self._empty_geometry(orig_w, surface_on_mat=surface_on_mat),
                d_forward_ratio=d_forward_ratio,
                left_clearance_px=0.0,
                right_clearance_px=0.0,
                target_bev_xy=None,
            )

        left_clear, right_clear = self._compute_side_clearances(
            corridor_s, seed_x, seed_y
        )

        # Compute upper-corridor bend before polar targeting so strong unambiguous
        # hairpins guide polar exit selection away from dead-end outer pockets.
        bend_dir, bend_strength = self._compute_upper_corridor_bend(
            corridor_s, score_map
        )

        # Cast vectorized polar rays inside corridor_s (stopping at first wall).
        (
            best_theta_rad,
            best_ray_len,
            target_x,
            target_y,
            turn_opening_bias,
        ) = self._select_polar_target(
            corridor_s,
            score_map,
            seed_x,
            seed_y,
            max_dist=max_dist,
            d_forward_ratio=d_forward_ratio,
            bend_dir=bend_dir,
            bend_strength=bend_strength,
        )

        # Imminent head-on outer-wall guard: if forward clearance is very short AND
        # even the best side-exit ray is blocked (< 52px regardless of dashes, or
        # < 62px with low dashes), return Conf=0.0 BEFORE the front wheels cross the
        # black border (leaves open hairpins with ray_len >= 70px untouched).
        if outside_dash_dir == 0.0 and (
            (d_forward_ratio < 0.18 and best_ray_len < 52.0)
            or (
                best_ray_len < 62.0
                and (
                    (d_forward_ratio < 0.24 and corridor_dash_px == 0)
                    or (d_forward_ratio < 0.14 and corridor_dash_px <= 25)
                )
            )
        ):
            return CorridorResult(
                geometry=self._empty_geometry(orig_w, surface_on_mat=surface_on_mat),
                d_forward_ratio=d_forward_ratio,
                left_clearance_px=0.0,
                right_clearance_px=0.0,
                target_bev_xy=None,
            )

        # Gentle temporal smoothing on near-field target (x, y) to eliminate
        # straightaway zigzag while keeping immediate response near walls or turns.
        if self._prev_target_x is not None and self._prev_target_y is not None:
            urgent = (
                d_forward_ratio < 0.55
                or left_clear < self._wall_margin_px
                or right_clear < self._wall_margin_px
            )
            alpha = 0.90 if urgent else 0.55
            target_x = alpha * target_x + (1.0 - alpha) * self._prev_target_x
            target_y = alpha * target_y + (1.0 - alpha) * self._prev_target_y
            best_theta_rad = math.atan2(
                target_x - float(seed_x), max(1.0, float(seed_y) - target_y)
            )
        self._prev_target_x = target_x
        self._prev_target_y = target_y

        # Quadratic wall repulsion: zero interference near lane center, smooth
        # progressive inward push when either side gets within wall_margin_px.
        # Soften repulsion on the INSIDE apex of an active strong bend so hugging
        # the inner hairpin corner does not slam steering outward into the outer wall.
        repulsion = 0.0
        margin = self._wall_margin_px
        if left_clear < margin:
            frac = (margin - left_clear) / margin
            scale = 0.35 if (bend_strength >= 0.75 and bend_dir < -0.5) else 1.0
            repulsion += scale * self._wall_repulsion_gain * (frac * frac)
        if right_clear < margin:
            frac = (margin - right_clear) / margin
            scale = 0.35 if (bend_strength >= 0.75 and bend_dir > 0.5) else 1.0
            repulsion -= scale * self._wall_repulsion_gain * (frac * frac)

        # Early slowdown & turn-in from BOTH forward wall clearance AND upper-third
        # corridor bend (detects rounded hairpins ~0.5s before hitting the outer wall).
        slowdown_strength = float(
            np.clip((0.78 - d_forward_ratio) / (0.78 - 0.28), 0.0, 1.0)
        )

        # Normalized lateral offset in [-1, 1] combining target x and wall repulsion.
        norm_half_w = max(18.0, min(36.0, max_dist * 1.15))
        raw_offset = (target_x - (0.5 * float(g))) / norm_half_w + repulsion
        # In genuine tight hairpins (d_forward < 0.52 and strong lateral opening >= 0.42
        # that agrees with upper-corridor bend), push steering authority earlier
        # without affecting straights or moderate white-track curves.
        sharp_turn_opening = (
            d_forward_ratio < 0.52
            and abs(turn_opening_bias) >= 0.42
            and (bend_strength < 0.30 or (turn_opening_bias * bend_dir) > 0.0)
        )
        if sharp_turn_opening:
            raw_offset += 0.24 * turn_opening_bias
        lateral_offset = float(np.clip(raw_offset, -1.0, 1.0))

        # Heading error in radians matches LaneGeometry convention (+ right, - left).
        heading_error_rad = float(best_theta_rad)

        combined_strength = max(slowdown_strength, bend_strength)
        if combined_strength >= 0.20:
            if sharp_turn_opening:
                ta_dir = float(np.clip(best_theta_rad / 0.75, -1.0, 1.0))
                if (
                    abs(best_theta_rad) < 0.14
                    and (best_theta_rad * turn_opening_bias) >= -0.02
                    and (raw_offset * turn_opening_bias) >= -0.05
                ):
                    ta_dir = float(np.clip(0.80 * turn_opening_bias, -1.0, 1.0))
            elif bend_strength > slowdown_strength and abs(bend_dir) >= 0.20:
                # Upper-corridor bend primarily slows the car early with only a
                # gentle pre-turn hint so far-field noise never triggers full-lock zigzag.
                ta_dir = float(np.clip(0.28 * bend_dir, -0.35, 0.35))
                if abs(heading_error_rad) < 0.22:
                    heading_error_rad = float(
                        heading_error_rad + 0.14 * bend_dir * bend_strength
                    )
            else:
                ta_dir = float(np.clip(best_theta_rad / 1.05, -0.85, 0.85))
                if abs(best_theta_rad) < 0.18:
                    ta_dir = 0.0
            ta_strength = combined_strength
        else:
            ta_dir = 0.0
            ta_strength = 0.0

        # One-sided empty-margin guard: if the corridor has no near-mid dashes
        # and only ONE flanking solid border (e.g. sitting on the empty outer
        # margin beside the track), prevent blind acceleration (hold 15% speed)
        # and nudge gently back toward the side with the real track border.
        if (
            outside_dash_dir == 0.0
            and near_mid_dash_px < 15
            and ((left_flanks < 2) ^ (right_flanks < 2))
        ):
            border_side = 1.0 if right_flanks >= 2 else -1.0
            lateral_offset = float(
                np.clip(lateral_offset + 0.25 * border_side, -1.0, 1.0)
            )
            ta_strength = max(ta_strength, 0.85)

        # Empty-bristol guard: if the flooded region has no dashes inside while a
        # clear dashed centerline runs immediately outside one border wall, slow to
        # minimum speed and steer back toward the real track instead of accelerating.
        if outside_dash_dir != 0.0:
            lateral_offset = float(np.clip(0.85 * outside_dash_dir, -1.0, 1.0))
            heading_error_rad = float(0.55 * outside_dash_dir)
            ta_dir = float(0.85 * outside_dash_dir)
            ta_strength = 1.0

        # Confidence combines corridor area, width clearance, and unobstructed ray depth.
        area_score = min(1.0, float(corridor_area) / 2200.0)
        width_score = min(1.0, max_dist / 20.0)
        depth_score = min(1.0, best_ray_len / 55.0)
        confidence = float(
            np.clip(
                0.35 * area_score + 0.35 * width_score + 0.30 * depth_score,
                0.22,
                0.95,
            )
        )

        # Build centerline polyline from bumper through corridor ridge to target (in 240p BEV).
        centerline_bev = self._build_centerline_polyline(
            corridor_s,
            score_map,
            seed_x,
            seed_y,
            target_x,
            target_y,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        # Fit a clean polynomial on centerline_bev for LaneGeometry compatibility.
        poly_coeffs = self._fit_centerline_poly(centerline_bev, orig_w)

        # Extract left and right corridor wall edges for overlay visualization.
        left_edge_bev, right_edge_bev = self._extract_corridor_edges(
            corridor_s, scale_x=scale_x, scale_y=scale_y
        )

        geometry = LaneGeometry(
            centerline_points=centerline_bev,
            poly_coeffs=poly_coeffs,
            lateral_offset=lateral_offset,
            heading_error_rad=heading_error_rad,
            confidence=confidence,
            left_points=left_edge_bev if left_edge_bev.shape[0] >= 2 else None,
            right_points=right_edge_bev if right_edge_bev.shape[0] >= 2 else None,
            curvature_rad_inv=0.0,
            is_extrapolated=False,
            turn_ahead_direction=ta_dir,
            turn_ahead_strength=ta_strength,
            surface_on_mat=surface_on_mat,
            d_forward=d_forward_ratio,
            bend_strength=bend_strength,
        )
        return CorridorResult(
            geometry=geometry,
            d_forward_ratio=d_forward_ratio,
            left_clearance_px=left_clear * scale_x,
            right_clearance_px=right_clear * scale_x,
            target_bev_xy=(target_x * scale_x, target_y * scale_y),
        )

    def _build_off_mat_mask(
        self,
        bgr_s: np.ndarray,
        v_s: np.ndarray,
        lab_s: np.ndarray,
        valid_s: np.ndarray,
        bin_s: np.ndarray,
        *,
        dark_floor_gray_max: float | None,
        calibrated_surface_lab: np.ndarray | None,
    ) -> tuple[np.ndarray, bool]:
        """Classify off-mat pixels via V-channel darkness and CIE Lab chroma distance.

        Bright blue/purple headlight LED glare near the bottom of the BEV is
        excluded from chroma off-mat classification so reflections on the white
        mat never form a fake wall in front of the bumper.
        """
        g = self._grid
        lower_y = int(round(0.45 * g))
        lower_valid = valid_s[lower_y:, :] & (bin_s[lower_y:, :] == 0)
        lower_v = v_s[lower_y:, :][lower_valid]
        dark_thresh = (
            float(dark_floor_gray_max) if dark_floor_gray_max is not None else 90.0
        )
        if lower_v.size >= 15:
            track_bright = float(np.percentile(lower_v, 80))
            dark_thresh = max(dark_thresh, track_bright - 32.0)

        # Exclude 5x5 anti-aliased dark/grey fringes immediately around black
        # lane markings from off_mat, then morphologically open (3x3) so tiny
        # isolated dark specks never cause near-field dashes to trigger
        # touches_off_mat and turn into solid walls.
        marking_halo = cv2.dilate(bin_s, self._close_5, iterations=1) > 0
        non_marking = ~marking_halo
        off_mat = non_marking & (v_s < dark_thresh)

        # Detect bright blue/purple car-headlight LED glare in the lower 35% of BEV.
        b_ch = bgr_s[:, :, 0].astype(np.int16)
        g_ch = bgr_s[:, :, 1].astype(np.int16)
        r_ch = bgr_s[:, :, 2].astype(np.int16)
        led_glare = np.zeros((g, g), dtype=bool)
        glare_y0 = int(round(0.65 * g))
        led_glare[glare_y0:, :] = (
            (v_s[glare_y0:, :] >= 160)
            & ((b_ch[glare_y0:, :] - r_ch[glare_y0:, :]) >= 18)
            & ((b_ch[glare_y0:, :] - g_ch[glare_y0:, :]) >= 10)
        )

        ref_ab: tuple[float, float] | None = None
        if calibrated_surface_lab is not None:
            ref_ab = (
                float(calibrated_surface_lab[1]),
                float(calibrated_surface_lab[2]),
            )
        else:
            near_y = int(round(0.55 * g))
            near_valid = (
                valid_s[near_y:, :] & non_marking[near_y:, :] & (~led_glare[near_y:, :])
            )
            near_lab = lab_s[near_y:, :][near_valid]
            if near_lab.shape[0] >= 25:
                med_ab = np.median(near_lab[:, 1:3], axis=0)
                ref_ab = (float(med_ab[0]), float(med_ab[1]))

        if ref_ab is not None:
            da = lab_s[:, :, 1].astype(np.float32) - ref_ab[0]
            db = lab_s[:, :, 2].astype(np.float32) - ref_ab[1]
            chroma_dist = np.hypot(da, db)
            off_mat = off_mat | (
                non_marking & (~led_glare) & (chroma_dist >= self._chroma_off_mat_dist)
            )

        # Open dark/chroma off_mat (3x3) to remove 1px anti-aliasing speckles
        # before combining with out-of-FOV (~valid_s).
        off_mat = (
            cv2.morphologyEx(
                off_mat.astype(np.uint8) * 255, cv2.MORPH_OPEN, self._close_3
            )
            > 0
        ) | (~valid_s)

        sy0, sy1 = int(round(0.65 * g)), int(round(0.96 * g))
        sx0, sx1 = int(round(0.25 * g)), int(round(0.75 * g))
        near_roi = valid_s[sy0:sy1, sx0:sx1] & (bin_s[sy0:sy1, sx0:sx1] == 0)
        near_count = int(np.count_nonzero(near_roi))
        surface_on_mat = True
        if near_count >= 12:
            off_frac = float(
                np.count_nonzero(off_mat[sy0:sy1, sx0:sx1][near_roi])
            ) / float(near_count)
            surface_on_mat = off_frac < 0.55

        return (off_mat, surface_on_mat)

    def _build_wall_and_dash_masks(
        self, bin_s: np.ndarray, off_mat_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Separate continuous solid borders (watertight walls) from short dashes.

        Connected-component separation runs directly on ``bin_s`` BEFORE any
        morphological closing so adjacent dashes are never bridged into a false
        wall. A component qualifies as a solid wall only if it spans >= 58px,
        forms a wide curved arc (width >= 42 and area >= 120), or directly
        touches the off-mat border.
        """
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            bin_s, connectivity=8
        )
        if num_labels <= 1:
            empty = np.zeros_like(bin_s)
            return (off_mat_s.copy(), empty)

        # Bridge 1-7px horizontal/slightly-angled breaks ONLY between wide
        # horizontal wall fragments (w >= 17, h <= 10, w >= 2*h) and already-solid
        # borders without ever touching vertical dashes or short 12-15px curved dashes.
        init_w = stats[:, cv2.CC_STAT_WIDTH]
        init_h = stats[:, cv2.CC_STAT_HEIGHT]
        init_a = stats[:, cv2.CC_STAT_AREA]
        init_max = np.maximum(init_w, init_h)
        is_thin_horiz = (init_w >= 17) & (init_h <= 10) & (init_w >= 2 * init_h)
        is_thin_horiz[0] = False
        is_seed_wall = (
            is_thin_horiz
            | (init_max >= self._solid_min_span)
            | (init_a >= 220)
            | ((init_w >= 24) & (init_a >= 85))
        )
        is_seed_wall[0] = False
        if int(np.count_nonzero(is_thin_horiz)) >= 1 and int(np.count_nonzero(is_seed_wall)) >= 2:
            horiz_only = np.where(is_seed_wall[labels], np.uint8(255), np.uint8(0))
            horiz_bridged = cv2.morphologyEx(
                horiz_only, cv2.MORPH_CLOSE, self._close_h9
            )
            bin_work = cv2.bitwise_or(bin_s, horiz_bridged)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                bin_work, connectivity=8
            )

        widths = stats[:, cv2.CC_STAT_WIDTH]
        heights = stats[:, cv2.CC_STAT_HEIGHT]
        tops = stats[:, cv2.CC_STAT_TOP]
        bottoms = tops + heights
        areas = stats[:, cv2.CC_STAT_AREA]
        max_dim = np.maximum(widths, heights)
        cxs_all = centroids[:, 0]

        # Dilate off_mat slightly (3x3) to detect borders directly adjacent to the mat edge.
        off_mat_edge = cv2.dilate(
            off_mat_s.astype(np.uint8) * 255, self._dilate_3, iterations=1
        ) > 0
        touches_off_mat = np.zeros(num_labels, dtype=bool)
        if np.any(off_mat_edge):
            edge_labels = np.unique(labels[off_mat_edge])
            touches_off_mat[edge_labels] = True
            touches_off_mat[0] = False

        # Side-edge borders exiting curves on the left/right edges can clip to 46-57px
        # in BEV while central dashes stay strictly protected by the 58px threshold.
        grid_h, grid_w = bin_s.shape
        is_side_border = (
            ((cxs_all < 34.0) | (cxs_all > float(grid_w) - 34.0))
            & (bottoms >= grid_h - 4)
            & (max_dim >= 46)
        )

        # Solid walls: continuous borders (>=58px), large dark wall blobs (>=220px
        # area), curved/diagonal wall arcs (width>=24 & area>=85, or width>=42 &
        # area>=120), off-mat-adjacent borders, or side-edge borders. Vertical
        # central dashes (width<=14, area~25-150) remain free space.
        is_solid = (
            (max_dim >= self._solid_min_span)
            | (areas >= 220)
            | ((widths >= 24) & (areas >= 85))
            | (
                (widths >= self._solid_wide_curve_width)
                & (areas >= self._solid_wide_curve_area)
            )
            | (touches_off_mat & (max_dim >= 20))
            | is_side_border
        )
        is_solid[0] = False

        # If a central solid line sits symmetrically between two flanking solid
        # borders (e.g., synthetic 3-solid-line test or merged double dash), keep
        # the outer borders as walls and treat the center line as a guide/dash.
        solid_ids = np.flatnonzero(is_solid)
        if solid_ids.size >= 3:
            cxs = np.array([float(centroids[i][0]) for i in solid_ids])
            order = np.argsort(cxs)
            ordered_ids = solid_ids[order]
            ordered_x = cxs[order]
            for idx in range(1, ordered_ids.size - 1):
                cid = int(ordered_ids[idx])
                # Only exclude a thin vertical center divider (never a wide horizontal/U-shaped wall).
                if widths[cid] > 18 or heights[cid] < 2 * widths[cid]:
                    continue
                left_gap = ordered_x[idx] - ordered_x[idx - 1]
                right_gap = ordered_x[idx + 1] - ordered_x[idx]
                span = ordered_x[idx + 1] - ordered_x[idx - 1]
                if (
                    10.0 <= left_gap <= 55.0
                    and 10.0 <= right_gap <= 55.0
                    and abs(left_gap - right_gap) <= 0.30 * span
                ):
                    is_solid[cid] = False

        is_dash = (~is_solid) & (areas >= 8)
        is_dash[0] = False

        solid_s = np.where(is_solid[labels], np.uint8(255), np.uint8(0))
        dash_s = np.where(is_dash[labels], np.uint8(255), np.uint8(0))

        # Watertight sealing: close 3-6px glare pinholes with 7x7 closing and
        # dilate 1px so borders stay strictly 4-connected and sealed.
        solid_sealed = cv2.morphologyEx(solid_s, cv2.MORPH_CLOSE, self._close_7)
        solid_sealed = cv2.dilate(solid_sealed, self._dilate_3, iterations=1)

        # Ensure dark anti-aliased fringes around classified dashes never enter off_mat.
        dash_halo = cv2.dilate(dash_s, self._close_5, iterations=1) > 0
        wall_mask = (solid_sealed > 0) | (off_mat_s & ~dash_halo)
        return (wall_mask, dash_s)

    def _find_bumper_seed(self, free_u8: np.ndarray) -> tuple[int, int] | None:
        """Find a safe free-space Flood-Fill seed near the bottom-center car bumper."""
        g = self._grid
        nom_x = g // 2
        nom_y = g - 5
        if free_u8[nom_y, nom_x] > 0:
            return (nom_x, nom_y)

        # Fallback: nearest free pixel in a small bottom-center search window.
        y0, y1 = max(0, g - 26), g
        x0, x1 = max(0, nom_x - 24), min(g, nom_x + 25)
        ys, xs = np.nonzero(free_u8[y0:y1, x0:x1])
        if xs.size == 0:
            return None
        abs_x = xs + x0
        abs_y = ys + y0
        d2 = np.square(abs_x - nom_x) + np.square(abs_y - nom_y)
        best_i = int(np.argmin(d2))
        return (int(abs_x[best_i]), int(abs_y[best_i]))

    def _expand_monotone_upward_corridor(
        self, free_u8: np.ndarray, seed_x: int, seed_y: int
    ) -> np.ndarray:
        """Expand drivable corridor strictly upward row-by-row from ``(seed_x, seed_y)``.

        Because propagation only moves upward (``y`` decreasing), the corridor can
        never wrap over the top of a solid border and flow back down behind it into
        the white bristol or parallel loop track. Per-row step and straight-width
        caps prevent side-bleeding through small border breaks while preserving full
        sideways expansion when a 90-degree wall blocks straight ahead.
        """
        h, w = free_u8.shape
        corridor = np.zeros((h, w), dtype=np.uint8)
        free_bool = free_u8 > 0

        def _row_interval_containing(row_b: np.ndarray, x: int) -> tuple[int, int] | None:
            if not row_b[x]:
                return None
            left_zeros = np.flatnonzero(~row_b[:x])
            l_idx = int(left_zeros[-1]) + 1 if left_zeros.size > 0 else 0
            right_zeros = np.flatnonzero(~row_b[x:])
            r_idx = x + int(right_zeros[0]) - 1 if right_zeros.size > 0 else (w - 1)
            return (l_idx, r_idx)

        def _best_overlapping_run(
            row_b: np.ndarray, prev_l: int, prev_r: int
        ) -> tuple[int, int] | None:
            if not np.any(row_b[prev_l : prev_r + 1]):
                return None
            padded = np.concatenate(([False], row_b, [False]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1) - 1
            best_run: tuple[int, int] | None = None
            best_overlap = -1
            for s, e in zip(starts, ends):
                ov = min(int(e), prev_r) - max(int(s), prev_l) + 1
                if ov > best_overlap:
                    best_overlap = ov
                    best_run = (int(s), int(e))
            return best_run if best_overlap > 0 else None

        init = _row_interval_containing(free_bool[seed_y], seed_x)
        if init is None:
            return corridor
        cur_l, cur_r = init
        corridor[seed_y, cur_l : cur_r + 1] = 255

        # Fill the few bumper rows below seed_y cleanly without outward expansion.
        down_l, down_r = cur_l, cur_r
        for y in range(seed_y + 1, h):
            run = _best_overlapping_run(free_bool[y], down_l, down_r)
            if run is None:
                break
            down_l = max(run[0], down_l - 4)
            down_r = min(run[1], down_r + 4)
            corridor[y, down_l : down_r + 1] = 255

        # March strictly UPWARD (y = seed_y - 1 .. 0).
        prev_l, prev_r = cur_l, cur_r
        max_step = self._max_row_step
        max_straight_w = self._max_straight_width
        for y in range(seed_y - 1, -1, -1):
            run = _best_overlapping_run(free_bool[y], prev_l, prev_r)
            if run is None:
                # Stopped cleanly at the nearest continuous wall ahead!
                break
            run_l, run_r = run

            # Check if a horizontal wall blocks straight ahead within 32 rows
            # (genuine 90-degree bend), allowing wider sideways turn expansion.
            cx = (prev_l + prev_r) // 2
            y_ahead_top = max(0, y - 32)
            blocked_ahead = bool(np.any(~free_bool[y_ahead_top:y, cx])) if y > 0 else False

            if blocked_ahead:
                step_cap = self._curve_row_step
                new_l = max(run_l, prev_l - step_cap)
                new_r = min(run_r, prev_r + step_cap)
            else:
                new_l = max(run_l, prev_l - max_step)
                new_r = min(run_r, prev_r + max_step)
                if (new_r - new_l + 1) > max_straight_w:
                    # Trim whichever side expanded further outward from the previous row.
                    left_exp = max(0, prev_l - new_l)
                    right_exp = max(0, new_r - prev_r)
                    excess = (new_r - new_l + 1) - max_straight_w
                    if left_exp > right_exp:
                        trim_l = min(left_exp, excess)
                        new_l += trim_l
                        excess -= trim_l
                        if excess > 0:
                            new_r = max(new_l, new_r - excess)
                    elif right_exp > left_exp:
                        trim_r = min(right_exp, excess)
                        new_r -= trim_r
                        excess -= trim_r
                        if excess > 0:
                            new_l = min(new_r, new_l + excess)
                    else:
                        half_ex = excess // 2
                        new_l += half_ex
                        new_r -= excess - half_ex

            if new_r < new_l:
                break
            corridor[y, new_l : new_r + 1] = 255
            prev_l, prev_r = new_l, new_r

        return corridor

    @staticmethod
    def _detect_outside_dashed_road(
        corridor_s: np.ndarray,
        dash_mask_s: np.ndarray,
        corridor_dash_px: int,
    ) -> float:
        """Return ``+1.0``/``-1.0`` if corridor is empty bristol next to a dashed road, else ``0.0``."""
        if corridor_dash_px >= 15:
            return 0.0
        h, w = corridor_s.shape
        # Check active lower-mid rows where dashes are clearest.
        left_out = 0
        right_out = 0
        band_w = 48
        for y in range(h - 4, max(0, h // 4), -2):
            xs = np.flatnonzero(corridor_s[y] > 0)
            if xs.size < 6:
                continue
            cl, cr = int(xs[0]), int(xs[-1])
            l0 = max(0, cl - band_w)
            if cl > l0:
                left_out += int(np.count_nonzero(dash_mask_s[y, l0:cl]))
            r1 = min(w, cr + band_w)
            if r1 > cr + 1:
                right_out += int(np.count_nonzero(dash_mask_s[y, cr + 1 : r1]))
        # Scale by 2 because we stepped by 2 rows.
        left_out *= 2
        right_out *= 2
        if right_out >= 40 and right_out >= 2 * left_out:
            return 1.0
        if left_out >= 40 and left_out >= 2 * right_out:
            return -1.0
        return 0.0

    @staticmethod
    def _count_solid_flank_rows(
        corridor_s: np.ndarray, solid_only_s: np.ndarray
    ) -> tuple[int, int]:
        """Count near-to-mid rows where solid lane borders directly flank the corridor."""
        h, w = corridor_s.shape
        y0 = max(0, int(round(0.25 * h)))
        y1 = min(h, int(round(0.95 * h)))
        left_count = 0
        right_count = 0
        for y in range(y0, y1, 2):
            xs = np.flatnonzero(corridor_s[y] > 0)
            if xs.size < 6:
                continue
            cl, cr = int(xs[0]), int(xs[-1])
            if np.any(solid_only_s[y, max(0, cl - 4) : cl + 1]):
                left_count += 1
            if np.any(solid_only_s[y, cr : min(w, cr + 5)]):
                right_count += 1
        return (left_count, right_count)

    @staticmethod
    def _is_sliver_against_off_mat(
        corridor_s: np.ndarray, off_mat_s: np.ndarray
    ) -> bool:
        """Return True if the flooded corridor is a thin margin sliver directly below off-mat floor."""
        ys, xs = np.nonzero(corridor_s > 0)
        if ys.size == 0:
            return False
        top_y = int(np.min(ys))
        check_lo = max(0, top_y - 12)
        check_hi = max(check_lo + 1, top_y + 2)
        x_lo = max(0, int(np.min(xs)))
        x_hi = min(off_mat_s.shape[1], int(np.max(xs)) + 1)
        above_band = off_mat_s[check_lo:check_hi, x_lo:x_hi]
        if above_band.size == 0:
            return False
        return float(np.mean(above_band)) >= 0.45

    @staticmethod
    def _compute_forward_clearance_ratio(
        corridor_s: np.ndarray,
        dist_s: np.ndarray,
        seed_x: int,
        seed_y: int,
    ) -> float:
        """Measure unobstructed straight-ahead distance ratio in ``[0.0, 1.0]``.

        Uses a car-width forward corridor strip (``seed_x +- 9`` at 120p) so an
        outer hairpin wall curving in from either front corner triggers early braking.
        """
        w = corridor_s.shape[1]
        x0 = max(0, seed_x - 4)
        x1 = min(w, seed_x + 5)
        y_hit = 0
        min_free = max(1, int(math.ceil(0.75 * float(x1 - x0))))
        for y in range(seed_y, -1, -1):
            strip = corridor_s[y, x0:x1]
            if int(np.count_nonzero(strip)) < min_free or dist_s[y, seed_x] < 3.5:
                y_hit = y
                break
        return float(max(0, seed_y - y_hit)) / float(max(1, seed_y))

    @staticmethod
    def _compute_upper_corridor_bend(
        corridor_s: np.ndarray, score_map: np.ndarray
    ) -> tuple[float, float]:
        """Detect upcoming hairpin bend by comparing upper (y=5..45) vs lower (y=70..110) corridor center.

        Returns:
            ``(bend_direction, bend_strength)`` with direction in ``[-1, 1]``
            (negative = bends left ahead, positive = bends right ahead) and
            strength in ``[0, 1]``.
        """
        h, w = corridor_s.shape
        u0, u1 = max(0, int(round(0.04 * h))), max(1, int(round(0.38 * h)))
        l0, l1 = max(0, int(round(0.58 * h))), min(h, int(round(0.92 * h)))
        upper_corr = corridor_s[u0:u1, :] > 0
        lower_corr = corridor_s[l0:l1, :] > 0
        if int(np.count_nonzero(upper_corr)) < 60 or int(np.count_nonzero(lower_corr)) < 100:
            return (0.0, 0.0)

        xs = np.arange(w, dtype=np.float64)[None, :]
        u_w = score_map[u0:u1, :] * upper_corr
        l_w = score_map[l0:l1, :] * lower_corr
        u_sum = float(np.sum(u_w))
        l_sum = float(np.sum(l_w))
        if u_sum <= 1e-6 or l_sum <= 1e-6:
            return (0.0, 0.0)

        upper_cx = float(np.sum(u_w * xs)) / u_sum
        lower_cx = float(np.sum(l_w * xs)) / l_sum
        bend_dx = upper_cx - lower_cx
        abs_bend = abs(bend_dx)
        if abs_bend < 10.0:
            return (0.0, 0.0)
        strength = float(np.clip((abs_bend - 10.0) / (22.0 - 10.0), 0.0, 1.0))
        direction = float(np.clip(bend_dx / 22.0, -1.0, 1.0))
        return (direction, strength)

    @staticmethod
    def _compute_side_clearances(
        corridor_s: np.ndarray, seed_x: int, seed_y: int
    ) -> tuple[float, float]:
        """Measure near-bumper distance (in 120p px) to left and right corridor walls."""
        h, w = corridor_s.shape
        sample_ys = [
            max(0, min(h - 1, seed_y - dy)) for dy in (2, 8, 16)
        ]
        left_vals: list[float] = []
        right_vals: list[float] = []
        for y in sample_ys:
            if corridor_s[y, seed_x] == 0:
                continue
            row = corridor_s[y, :]
            # Walk left
            left_zeros = np.flatnonzero(row[:seed_x] == 0)
            l_dist = float(seed_x - int(left_zeros[-1])) if left_zeros.size > 0 else float(seed_x)
            # Walk right
            right_zeros = np.flatnonzero(row[seed_x:] == 0)
            r_dist = float(int(right_zeros[0])) if right_zeros.size > 0 else float(w - 1 - seed_x)
            left_vals.append(l_dist)
            right_vals.append(r_dist)
        if not left_vals:
            return (0.0, 0.0)
        return (float(np.min(left_vals)), float(np.min(right_vals)))

    def _select_polar_target(
        self,
        corridor_s: np.ndarray,
        score_map: np.ndarray,
        seed_x: int,
        seed_y: int,
        *,
        max_dist: float,
        d_forward_ratio: float,
        bend_dir: float = 0.0,
        bend_strength: float = 0.0,
    ) -> tuple[float, float, float, float, float]:
        """Cast vectorized polar rays inside ``corridor_s`` and pick the optimal target."""
        g = self._grid
        rx = seed_x + self._ray_dx
        ry = seed_y + self._ray_dy
        in_bounds = (rx >= 0) & (rx < g) & (ry >= 0) & (ry < g)
        rx_c = np.clip(rx, 0, g - 1)
        ry_c = np.clip(ry, 0, g - 1)

        is_free = in_bounds & (corridor_s[ry_c, rx_c] > 0)
        # Stop each ray at its first wall pixel (cumulative AND along radius axis).
        unblocked = np.cumprod(is_free.astype(np.uint8), axis=1).astype(bool)
        steps_clear = np.sum(unblocked, axis=1)
        ray_lens = np.where(
            steps_clear > 0,
            self._ray_radii[np.clip(steps_clear - 1, 0, self._ray_radii.size - 1)],
            0.0,
        )

        # Average clearance score along each ray's unobstructed segment.
        ray_scores_raw = score_map[ry_c, rx_c] * unblocked
        denom = np.maximum(steps_clear, 1).astype(np.float64)
        mean_clearance = np.sum(ray_scores_raw, axis=1) / denom

        # Combined ray objective: deep unobstructed reach + wide medial-axis clearance.
        capped_len = np.minimum(ray_lens, 92.0)
        ray_objective = capped_len * (0.35 + 0.65 * (mean_clearance / max(1.0, max_dist)))

        # When a wall blocks straight ahead (d_forward_ratio < 0.65, e.g. a 90-deg
        # L-turn), straight rays can be occluded by the inner corner and favor the
        # dead-end outer corner pocket. Use the flooded corridor's upper-band
        # medial-axis opening to bias toward the true turn exit around the corner.
        turn_opening_bias = 0.0
        y_band_hi = max(8, seed_y - 14)
        if d_forward_ratio < 0.65:
            band_scores = score_map[:y_band_hi, :]
            total_w = float(np.sum(band_scores))
            if total_w > 1.0:
                xs_grid = np.arange(g, dtype=np.float64)[None, :]
                open_cx = float(np.sum(band_scores * xs_grid)) / total_w
                turn_opening_bias = float(
                    np.clip((open_cx - float(seed_x)) / 24.0, -1.0, 1.0)
                )
            # If the upper corridor clearly bends one way (e.g. tight hairpin around
            # an inner apex), never let a wide dead-end outer corner pocket flip
            # turn_opening_bias to the opposite side.
            if bend_strength >= 0.70 and abs(bend_dir) >= 0.50:
                if turn_opening_bias * bend_dir <= 0.0:
                    turn_opening_bias = float(np.clip(0.75 * bend_dir, -1.0, 1.0))
            if abs(turn_opening_bias) >= 0.25:
                # Boost rays aligned with the flooded turn exit; penalize dead-end side.
                dir_sign = math.copysign(1.0, turn_opening_bias)
                align = np.clip(self._ray_sin * dir_sign, -0.5, 1.0)
                ray_objective = ray_objective * (1.0 + 0.85 * abs(turn_opening_bias) * align)

        smooth_obj = np.convolve(ray_objective, self._smooth_kernel, mode="same")

        best_idx = int(np.argmax(smooth_obj))
        best_theta = float(self._ray_angles_rad[best_idx])
        best_len = float(ray_lens[best_idx])

        # Dynamic lookahead focused on the clean near-to-mid field (20..42px at 120p)
        # so steering follows the immediate lane instead of chasing noisy far-field walls.
        dynamic_lookahead = float(
            np.clip(20.0 + 22.0 * d_forward_ratio, 20.0, 42.0)
        )
        r_target = min(dynamic_lookahead, max(12.0, 0.78 * best_len))
        tx = float(np.clip(seed_x + math.sin(best_theta) * r_target, 0.0, float(g - 1)))
        ty = float(np.clip(seed_y - math.cos(best_theta) * r_target, 0.0, float(g - 1)))

        # Snap target slightly toward the local medial-axis peak inside a small box
        # so the lookahead point always sits centered between both walls.
        bx0 = max(0, int(round(tx)) - 6)
        bx1 = min(g, int(round(tx)) + 7)
        by0 = max(0, int(round(ty)) - 6)
        by1 = min(g, int(round(ty)) + 7)
        patch = score_map[by0:by1, bx0:bx1]
        if patch.size > 0 and float(np.max(patch)) > 0.0:
            py, px = np.unravel_index(int(np.argmax(patch)), patch.shape)
            tx = float(bx0 + int(px))
            ty = float(by0 + int(py))
            best_theta = math.atan2(tx - float(seed_x), max(1.0, float(seed_y) - ty))

        # If a sharp L-turn is opening around an inner corner, blend target toward
        # the flooded corridor's exit ridge so the car initiates the turn cleanly.
        if d_forward_ratio < 0.65 and abs(turn_opening_bias) >= 0.30:
            band_scores = score_map[:y_band_hi, :]
            if float(np.max(band_scores)) > 0.0:
                xs_grid = np.arange(g, dtype=np.float64)[None, :]
                ys_grid = np.arange(y_band_hi, dtype=np.float64)[:, None]
                # Weight points further toward the open turn side slightly higher.
                dir_w = np.maximum(
                    0.1,
                    1.0 + 0.8 * turn_opening_bias * ((xs_grid - float(seed_x)) / 30.0),
                )
                w_map = band_scores * dir_w
                w_sum = float(np.sum(w_map))
                if w_sum > 1e-6:
                    exit_x = float(np.sum(w_map * xs_grid)) / w_sum
                    exit_y = float(np.sum(w_map * ys_grid)) / w_sum
                    tx = 0.35 * tx + 0.65 * exit_x
                    ty = 0.35 * ty + 0.65 * exit_y
                    best_theta = math.atan2(tx - float(seed_x), max(1.0, float(seed_y) - ty))

        return (best_theta, best_len, tx, ty, turn_opening_bias)

    @staticmethod
    def _build_centerline_polyline(
        corridor_s: np.ndarray,
        score_map: np.ndarray,
        seed_x: int,
        seed_y: int,
        target_x: float,
        target_y: float,
        *,
        scale_x: float,
        scale_y: float,
    ) -> np.ndarray:
        """Sample a smooth centerline path from bumper to target in original BEV coords."""
        num_pts = 14
        ts = np.linspace(0.0, 1.0, num_pts, dtype=np.float64)
        xs = float(seed_x) + ts * (target_x - float(seed_x))
        ys = float(seed_y) + ts * (target_y - float(seed_y))
        g = corridor_s.shape[0]
        # Gently snap interior points toward the local row-wise medial ridge.
        for i in range(1, num_pts - 1):
            iy = int(np.clip(round(ys[i]), 0, g - 1))
            ix = int(np.clip(round(xs[i]), 0, g - 1))
            lo = max(0, ix - 8)
            hi = min(g, ix + 9)
            row_scores = score_map[iy, lo:hi]
            if row_scores.size > 0 and float(np.max(row_scores)) > 0.0:
                best_x = float(lo + int(np.argmax(row_scores)))
                xs[i] = 0.5 * xs[i] + 0.5 * best_x
        return np.column_stack((xs * scale_x, ys * scale_y)).astype(np.float64)

    @staticmethod
    def _fit_centerline_poly(centerline_bev: np.ndarray, orig_w: int) -> np.ndarray:
        """Fit a degree-2 (or linear fallback) polynomial ``x(y)`` to ``centerline_bev``."""
        ys = centerline_bev[:, 1]
        xs = centerline_bev[:, 0]
        if float(np.ptp(ys)) <= 1e-3:
            return np.array([0.0, 0.0, float(np.mean(xs))], dtype=np.float64)
        try:
            deg = 2 if (centerline_bev.shape[0] >= 5 and float(np.ptp(ys)) >= 30.0) else 1
            coeffs = np.polyfit(ys, xs, deg=deg)
            if not np.all(np.isfinite(coeffs)):
                return np.array([0.0, 0.0, float(orig_w) / 2.0], dtype=np.float64)
            if deg == 1:
                return np.array([0.0, float(coeffs[0]), float(coeffs[1])], dtype=np.float64)
            return np.asarray(coeffs, dtype=np.float64)
        except (np.linalg.LinAlgError, ValueError):
            return np.array([0.0, 0.0, float(orig_w) / 2.0], dtype=np.float64)

    @staticmethod
    def _extract_corridor_edges(
        corridor_s: np.ndarray, *, scale_x: float, scale_y: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract left and right boundary polylines of the flooded corridor for HUD overlay."""
        g = corridor_s.shape[0]
        left_pts: list[tuple[float, float]] = []
        right_pts: list[tuple[float, float]] = []
        for y in range(g - 3, 4, -5):
            xs = np.flatnonzero(corridor_s[y, :] > 0)
            if xs.size >= 6:
                left_pts.append((float(xs[0]) * scale_x, float(y) * scale_y))
                right_pts.append((float(xs[-1]) * scale_x, float(y) * scale_y))
        left_arr = (
            np.asarray(left_pts, dtype=np.float64)
            if left_pts
            else np.empty((0, 2), dtype=np.float64)
        )
        right_arr = (
            np.asarray(right_pts, dtype=np.float64)
            if right_pts
            else np.empty((0, 2), dtype=np.float64)
        )
        return (left_arr, right_arr)

    @staticmethod
    def _empty_geometry(
        bev_width: int, *, surface_on_mat: bool = True
    ) -> LaneGeometry:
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
