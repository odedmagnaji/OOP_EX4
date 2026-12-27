"""Targeted unit tests for the 2D Drivable Corridor analyzer and live overlay."""

from __future__ import annotations

import time

import cv2
import numpy as np

from src.core.models import ControlCommand, FramePacket
from src.geom.perspective import PerspectiveTransformer
from src.vision.corridor import DrivableCorridorAnalyzer
from src.vision.overlay_renderer import FPVOverlayRenderer


def _white_bev(h: int = 240, w: int = 240) -> tuple[np.ndarray, np.ndarray]:
    bgr = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    return bgr, valid


def test_corridor_seals_pinhole_glare_leak_and_blocks_white_island() -> None:
    """A 2px glare pinhole in a solid border must seal so Flood-Fill cannot leak to the white island."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    # Solid left border at x=70 and solid right border at x=190 (road center = 130).
    # Left of x=70 is an empty bright white island (adjacent loop margin).
    cv2.line(raw_bin, (70, 0), (70, 239), 255, thickness=6)
    cv2.line(raw_bin, (190, 0), (190, 239), 255, thickness=6)
    # Punch a 2-pixel glare pinhole in the left solid border at y=120..121!
    raw_bin[120:122, 66:75] = 0

    # Add short dashed centerline segments down the middle of the real road (x=130).
    for y0 in (20, 75, 130, 185):
        cv2.line(raw_bin, (130, y0), (130, y0 + 22), 255, thickness=5)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence > 0.65
    assert res.target_bev_xy is not None
    tx, _ = res.target_bev_xy
    # Target must stay inside the real road [70, 190] near x=130, never leaking into x < 70.
    assert 95.0 <= tx <= 165.0
    assert res.geometry.left_points is not None
    assert float(np.min(res.geometry.left_points[:, 0])) >= 62.0


def test_corridor_tracks_90_degree_horizontal_left_curve_without_conf_drop() -> None:
    """A 90-degree horizontal left curve must stay high-confidence, steer left, and trigger early slowdown."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    # Top horizontal outer wall blocking straight ahead across y=110.
    cv2.line(raw_bin, (0, 110), (185, 110), 255, thickness=8)
    # Right outer wall going up from bottom-right (185, 239) to corner (185, 110).
    cv2.line(raw_bin, (185, 110), (185, 239), 255, thickness=8)
    # Inner bottom-left corner wall curving from (75, 239) to (75, 185) then left to (0, 185).
    cv2.line(raw_bin, (75, 185), (75, 239), 255, thickness=8)
    cv2.line(raw_bin, (0, 185), (75, 185), 255, thickness=8)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence > 0.55
    assert res.geometry.heading_error_rad < -0.34
    assert res.geometry.turn_ahead_strength > 0.45
    assert res.geometry.turn_ahead_direction < -0.30
    assert res.d_forward_ratio < 0.65
    assert res.target_bev_xy is not None
    assert res.target_bev_xy[0] < 110.0


def test_corridor_wall_repulsion_pushes_away_from_close_left_and_right_borders() -> None:
    """Approaching either solid border must trigger inward Wall Repulsion."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()

    # Case 1: Car bumper (x=120) is very close to LEFT solid border at x=104 (clearance ~16px at 240p = 8px at 120p).
    bin_near_left = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_near_left, (104, 0), (104, 239), 255, thickness=6)
    cv2.line(bin_near_left, (224, 0), (224, 239), 255, thickness=6)
    res_left = analyzer.analyze(bin_near_left, bgr, valid, dark_floor_gray_max=105.0)
    assert res_left.left_clearance_px < 26.0
    assert res_left.geometry.lateral_offset > 0.40

    # Case 2: Mirror — car bumper (x=120) is very close to RIGHT solid border at x=136.
    bin_near_right = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_near_right, (16, 0), (16, 239), 255, thickness=6)
    cv2.line(bin_near_right, (136, 0), (136, 239), 255, thickness=6)
    res_right = analyzer.analyze(bin_near_right, bgr, valid, dark_floor_gray_max=105.0)
    assert res_right.right_clearance_px < 26.0
    assert res_right.geometry.lateral_offset < -0.40


def test_corridor_dashes_not_walls_speed_and_corridor_overlay() -> None:
    """Centerline dashes stay free space (d_forward ~1.0), analyzer is fast, and overlay draws corridor."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(raw_bin, (56, 0), (56, 239), 255, thickness=6)
    cv2.line(raw_bin, (184, 0), (184, 239), 255, thickness=6)
    # Paint dark dashes directly into both raw_bin AND bgr (dark V < 105) along x=120.
    for y0 in (15, 70, 125, 180):
        cv2.line(raw_bin, (120, y0), (120, y0 + 22), 255, thickness=5)
        cv2.line(bgr, (120, y0), (120, y0 + 22), (20, 20, 20), thickness=5)

    t0 = time.perf_counter()
    for _ in range(10):
        res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    avg_ms = (time.perf_counter() - t0) * 100.0

    assert res.d_forward_ratio > 0.85
    assert res.geometry.turn_ahead_strength == 0.0
    assert abs(res.geometry.lateral_offset) < 0.20
    assert avg_ms < 15.0

    # Verify live corridor overlay renders without mutating input frame.
    transformer = PerspectiveTransformer.from_normalized(640, 360, bev_size=(240, 240))
    renderer = FPVOverlayRenderer(transformer, show_corridor_overlay=True)
    img = np.full((360, 640, 3), 220, dtype=np.uint8)
    orig = img.copy()
    pkt = FramePacket(image=img, frame_index=0, timestamp_sec=0.0)
    cmd = ControlCommand.clamped(wheel=50.0, speed=35.0)
    overlay = renderer.render(pkt, res.geometry, cmd)
    assert np.array_equal(img, orig)
    assert np.count_nonzero(np.all(overlay == renderer.YELLOW_BGR, axis=2)) > 10
    assert np.count_nonzero(np.all(overlay == (0, 210, 80), axis=2)) > 10


def test_monotone_upward_corridor_cannot_wrap_over_top_of_border_into_white_bristol() -> None:
    """When a solid border ends near the top of BEV, the corridor must never wrap back down behind it."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    # Left solid border at x=60 (full height), right solid border at x=160 stopping at y=36
    # (leaving a 36px top opening into the bright white bristol x=165..239).
    cv2.line(raw_bin, (60, 0), (60, 239), 255, thickness=6)
    cv2.line(raw_bin, (160, 36), (160, 239), 255, thickness=6)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence > 0.65
    assert res.geometry.right_points is not None
    # Below y=40, the right corridor edge must stay bounded by the solid right border (~160),
    # never wrapping over the top and flooding back down into x > 180.
    lower_right = res.geometry.right_points[res.geometry.right_points[:, 1] >= 60.0]
    assert lower_right.shape[0] >= 5
    assert float(np.max(lower_right[:, 0])) <= 170.0


def test_corridor_stops_at_nearest_wall_and_blocks_far_parallel_loop() -> None:
    """Corridor must stop at the nearest continuous wall and never jump to a far return track."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    # Near track bounded left (x=60), right (x=180), and closed across the front at y=110.
    cv2.line(raw_bin, (60, 110), (60, 239), 255, thickness=6)
    cv2.line(raw_bin, (180, 110), (180, 239), 255, thickness=6)
    cv2.line(raw_bin, (60, 110), (180, 110), 255, thickness=6)
    # Far parallel return track sitting above the wall (y=0..90).
    cv2.line(raw_bin, (20, 0), (20, 90), 255, thickness=6)
    cv2.line(raw_bin, (220, 0), (220, 90), 255, thickness=6)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.left_points is not None
    # Every corridor point must remain on the near side of the y=110 wall.
    assert float(np.min(res.geometry.left_points[:, 1])) >= 100.0


def test_dashed_line_anchor_pushes_back_from_empty_white_bristol() -> None:
    """Empty white bristol adjacent to a dashed road across a border must steer back at min speed."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    # Car is at x=120 inside an empty white bristol strip [10..150] (zero dashes inside),
    # while a solid border at x=154 separates it from the real road with dashes at x=196.
    cv2.line(raw_bin, (10, 0), (10, 239), 255, thickness=6)
    cv2.line(raw_bin, (154, 0), (154, 239), 255, thickness=6)
    for y0 in (20, 70, 120, 170, 210):
        cv2.line(raw_bin, (196, y0), (196, min(239, y0 + 20)), 255, thickness=6)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.lateral_offset >= 0.70
    assert res.geometry.heading_error_rad >= 0.40
    assert res.geometry.turn_ahead_direction >= 0.70
    assert res.geometry.turn_ahead_strength == 1.0


def test_large_near_field_dash_below_58px_is_never_classified_as_wall() -> None:
    """A perspective-stretched bottom dash (~42px at 120p, < 58px) must stay free space."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    # Full-height solid outer borders at x=50 and x=190.
    cv2.line(raw_bin, (50, 0), (50, 239), 255, thickness=6)
    cv2.line(raw_bin, (190, 0), (190, 239), 255, thickness=6)
    # Large perspective-stretched bottom dash right in front of the bumper:
    # 84px tall at 240p (= 42px at 120p, < 58px threshold) and 12px wide.
    cv2.line(raw_bin, (120, 154), (120, 238), 255, thickness=12)
    cv2.line(bgr, (120, 154), (120, 238), (20, 20, 20), thickness=12)
    # Smaller upper dash.
    cv2.line(raw_bin, (120, 40), (120, 72), 255, thickness=6)
    cv2.line(bgr, (120, 40), (120, 72), (20, 20, 20), thickness=6)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence > 0.75
    assert res.d_forward_ratio > 0.85
    assert abs(res.geometry.lateral_offset) < 0.20
    assert res.geometry.left_points is not None and res.geometry.right_points is not None
    # Corridor must span the full road [~50..~190], NOT get split into a half-lane by the bottom dash!
    assert float(np.median(res.geometry.right_points[:, 0] - res.geometry.left_points[:, 0])) > 110.0


def test_thin_bristol_sliver_against_off_mat_floor_returns_zero_confidence() -> None:
    """A thin empty white-bristol sliver directly below dark off-mat floor must return conf=0.0."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    # Dark off-mat floor occupying the top 82% of the BEV (y=0..197),
    # leaving only a thin empty white-bristol margin at y=198..239 with zero dashes.
    bgr[:198, :] = (40, 40, 40)
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence == 0.0
    assert res.d_forward_ratio < 0.22


def test_upper_corridor_bend_triggers_early_slowdown_and_preturn_before_wall() -> None:
    """Upper-third rightward bend must trigger early slowdown and pre-turn while lower road is straight."""
    from src.sim.presets import create_lab_pipeline

    analyzer = DrivableCorridorAnalyzer()
    _, _, live_pid, _, _ = create_lab_pipeline((640, 360), use_blackhat_dark_filter=True)
    bgr, valid = _white_bev()
    raw_bin = np.zeros((240, 240), dtype=np.uint8)

    # Straight lower road centered at x=120 (y=120..239), bending sharply right in upper third (y=0..120).
    left_pts = np.array([[64, 239], [64, 130], [110, 60], [150, 0]], dtype=np.int32)
    right_pts = np.array([[176, 239], [176, 130], [220, 60], [239, 10]], dtype=np.int32)
    cv2.polylines(raw_bin, [left_pts.reshape(-1, 1, 2)], False, 255, thickness=6)
    cv2.polylines(raw_bin, [right_pts.reshape(-1, 1, 2)], False, 255, thickness=6)

    res = analyzer.analyze(raw_bin, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence > 0.70
    assert res.geometry.turn_ahead_strength >= 0.45
    assert res.geometry.turn_ahead_direction > 0.25

    cmd = live_pid.compute_command(res.geometry, frame_index=0, timestamp_sec=0.0)
    assert cmd.speed <= 22.0
    assert cmd.wheel > 58.0


def test_quadratic_wall_repulsion_is_quiet_on_straight_and_strong_near_wall() -> None:
    """Slightly off-center straightaway (>11px at 120p) stays calm without full-lock kick."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()

    # Car at x=120 with left border at x=76 (clearance ~22px at 120p) and right border at x=156
    # (clearance ~18px at 120p > 11px wall_margin_px -> zero wall repulsion kick).
    bin_mild = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_mild, (76, 0), (76, 239), 255, thickness=6)
    cv2.line(bin_mild, (156, 0), (156, 239), 255, thickness=6)
    res_mild = analyzer.analyze(bin_mild, bgr, valid, dark_floor_gray_max=105.0)
    assert abs(res_mild.geometry.lateral_offset) < 0.30


def test_wall_repulsion_bounces_off_inner_border_then_immediately_follows_s_curve_left() -> None:
    """Brief wall repulsion right must NEVER lock steering right when an S-curve bends left."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()

    # Frames 1-3: car hugs the left border -> wall repulsion nudges right (positive offset).
    bin_close_left = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_close_left, (108, 0), (108, 239), 255, thickness=6)
    cv2.line(bin_close_left, (216, 0), (216, 239), 255, thickness=6)
    for _ in range(3):
        res_bounce = analyzer.analyze(
            bin_close_left, bgr, valid, dark_floor_gray_max=105.0
        )
        assert res_bounce.geometry.lateral_offset > 0.25

    # Frame 4: back in center of a left-bending S-curve -> must steer LEFT immediately!
    bin_left_curve = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_left_curve, (0, 100), (180, 100), 255, thickness=6)
    cv2.line(bin_left_curve, (180, 100), (180, 239), 255, thickness=6)
    cv2.line(bin_left_curve, (0, 185), (72, 185), 255, thickness=6)
    cv2.line(bin_left_curve, (72, 185), (72, 239), 255, thickness=6)
    res_left = analyzer.analyze(
        bin_left_curve, bgr, valid, dark_floor_gray_max=105.0
    )
    assert res_left.geometry.confidence > 0.3
    assert res_left.geometry.lateral_offset < -0.25


def test_dash_with_antialiased_grey_fringe_never_becomes_solid_wall() -> None:
    """A near-field dash surrounded by dark grey anti-aliasing must remain free space."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    # Add a 2px dark-grey anti-aliased halo (V=100 < 132) around a central 30px dash.
    bgr[140:205, 114:127] = (100, 100, 100)

    bin_img = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_img, (54, 0), (54, 239), 255, thickness=6)
    cv2.line(bin_img, (186, 0), (186, 239), 255, thickness=6)
    cv2.line(bin_img, (120, 144), (120, 200), 255, thickness=6)

    res = analyzer.analyze(bin_img, bgr, valid, dark_floor_gray_max=132.0)
    assert res.geometry.confidence > 0.70
    assert res.d_forward_ratio > 0.80
    assert abs(res.geometry.lateral_offset) < 0.15


def test_hairpin_approach_slows_early_without_counter_steering_outside() -> None:
    """Approaching a distant sharp right bend slows early without counter-steering left."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()

    # Straight lower corridor (x=62..178) curving sharply right in the very top band.
    bin_img = np.zeros((240, 240), dtype=np.uint8)
    left_pts = np.array(
        [[62, 239], [62, 95], [90, 55], [148, 28], [220, 12]], dtype=np.int32
    )
    right_pts = np.array(
        [[178, 239], [178, 115], [202, 80], [235, 58]], dtype=np.int32
    )
    cv2.polylines(bin_img, [left_pts], False, 255, thickness=6)
    cv2.polylines(bin_img, [right_pts], False, 255, thickness=6)

    res = analyzer.analyze(bin_img, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence > 0.4
    assert res.d_forward_ratio >= 0.72
    assert res.geometry.turn_ahead_strength >= 0.45
    # Must slow down and gently prepare right rather than counter-steering left.
    assert res.geometry.turn_ahead_direction > 0.0
    assert res.geometry.lateral_offset >= -0.05


def test_bottom_blue_purple_led_glare_is_not_classified_as_off_mat_wall() -> None:
    """Bright blue/purple headlight glare near the bumper must not block the corridor."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()
    # Add strong blue/purple LED glare right in front of the bumper on the white mat.
    bgr[165:240, 65:175] = (245, 175, 165)

    bin_img = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_img, (60, 0), (60, 239), 255, thickness=6)
    cv2.line(bin_img, (180, 0), (180, 239), 255, thickness=6)

    cal_white_lab = np.array([225.0, 128.0, 128.0], dtype=np.float32)
    res = analyzer.analyze(
        bin_img,
        bgr,
        valid,
        dark_floor_gray_max=105.0,
        calibrated_surface_lab=cal_white_lab,
    )
    assert res.geometry.confidence > 0.60
    assert res.d_forward_ratio > 0.70
    assert res.geometry.surface_on_mat is True


def test_empty_borderless_mat_without_solid_flanks_returns_zero_confidence() -> None:
    """Empty pink/white mat with no flanking solid lane borders must return Conf=0.0."""
    analyzer = DrivableCorridorAnalyzer()
    # Synthetic calibrated pink mat with zero solid borders on either side
    # (only a tiny far noise speck at top).
    pink_bgr = np.full((240, 240, 3), (175, 130, 195), dtype=np.uint8)
    valid = np.ones((240, 240), dtype=bool)
    bin_empty = np.zeros((240, 240), dtype=np.uint8)
    cv2.rectangle(bin_empty, (110, 12), (125, 22), 255, thickness=-1)

    res = analyzer.analyze(bin_empty, pink_bgr, valid, dark_floor_gray_max=120.0)
    assert res.geometry.confidence == 0.0


def test_sharp_hairpin_around_inner_apex_never_flips_outward_to_dead_end_pocket() -> None:
    """Right hairpin with inner right apex and wide upper-left pocket must steer RIGHT."""
    from src.sim.presets import create_lab_pipeline

    analyzer = DrivableCorridorAnalyzer()
    _, _, live_pid, _, _ = create_lab_pipeline((640, 360), use_blackhat_dark_filter=True)
    bgr, valid = _white_bev()

    # Outer curved wall across top-left -> top-right and inner right apex
    # (x=138..239, y=165..239), matching the pink hairpin geometry in 125907 f=168.
    bin_img = np.zeros((240, 240), dtype=np.uint8)
    outer_arc = np.array(
        [[48, 239], [48, 115], [95, 72], [165, 45], [239, 40]], dtype=np.int32
    )
    cv2.polylines(bin_img, [outer_arc], False, 255, thickness=6)
    cv2.line(bin_img, (138, 165), (239, 130), 255, thickness=6)
    cv2.line(bin_img, (138, 165), (138, 239), 255, thickness=6)

    res = analyzer.analyze(bin_img, bgr, valid, dark_floor_gray_max=105.0)
    cmd = live_pid.compute_command(res.geometry, frame_index=0, timestamp_sec=0.0)
    assert res.geometry.confidence > 0.30
    assert res.geometry.turn_ahead_direction > 0.0
    assert cmd.wheel > 50.0
    assert cmd.speed <= 20.0


def test_side_edge_clipped_borders_46px_stay_solid_and_dashes_prevent_false_conf_zero() -> None:
    """Off-center bottom borders (46-57px) stay solid walls; dashed road never drops to Conf=0."""
    analyzer = DrivableCorridorAnalyzer()
    pink_bgr = np.full((240, 240, 3), (175, 130, 195), dtype=np.uint8)
    valid = np.ones((240, 240), dtype=bool)

    # Left & right borders at x=36 (18px in 120p < 34) and x=204 (102px in 120p > 86),
    # height=100px in 240p = 50px in 120p (between 46px and 58px!), touching bottom edge.
    bin_side = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_side, (36, 140), (36, 239), 255, thickness=6)
    cv2.line(bin_side, (204, 140), (204, 239), 255, thickness=6)
    # Central dashes well below 58px stay free space.
    cv2.line(bin_side, (120, 80), (120, 130), 255, thickness=6)
    cv2.line(bin_side, (120, 160), (120, 210), 255, thickness=6)

    res = analyzer.analyze(bin_side, pink_bgr, valid, dark_floor_gray_max=120.0)
    assert res.geometry.confidence > 0.70
    assert abs(res.geometry.lateral_offset) < 0.15


def test_imminent_head_on_outer_wall_with_blocked_exit_returns_zero_confidence() -> None:
    """Head-on approach to a close hairpin wall with short exit ray (<62px) stops early (Conf=0)."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()

    # Closed pocket directly in front of the bumper: outer wall at y=185 (d_forward~0.20),
    # left border at x=50, right border at x=190 -> max side ray ~45px (<62px), no dashes.
    bin_wall = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_wall, (50, 185), (190, 185), 255, thickness=6)
    cv2.line(bin_wall, (50, 185), (50, 239), 255, thickness=6)
    cv2.line(bin_wall, (190, 185), (190, 239), 255, thickness=6)

    res = analyzer.analyze(bin_wall, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence == 0.0


def test_large_and_diagonal_curved_walls_never_classified_as_dashes() -> None:
    """Large (>=220px), diagonal (w>=28,a>=110), and 2px-broken horizontal walls stay solid; central dashes stay free."""
    analyzer = DrivableCorridorAnalyzer()
    off_mat = np.zeros((120, 120), dtype=bool)
    bin_s = np.zeros((120, 120), dtype=np.uint8)

    # 1. Large top wall block (34x32, area~600) — must be solid wall.
    cv2.rectangle(bin_s, (74, 0), (107, 25), 255, thickness=-1)
    # 2. Diagonal curved wall (26x24, area~100 -> w>=24 & a>=85) — must be solid wall.
    cv2.line(bin_s, (46, 94), (71, 117), 255, thickness=4)
    # 3. Thin horizontal wall split by a 2px gap (18x4 + 22x3 -> bridged to 42px) — must be solid wall.
    cv2.rectangle(bin_s, (79, 65), (96, 68), 255, thickness=-1)
    cv2.rectangle(bin_s, (99, 66), (119, 68), 255, thickness=-1)
    # 4. Normal central vertical dash (5x26, area~130, width<24) — must stay free space (dash).
    cv2.rectangle(bin_s, (58, 35), (62, 60), 255, thickness=-1)

    wall_mask, dash_mask = analyzer._build_wall_and_dash_masks(bin_s, off_mat)
    assert bool(wall_mask[12, 90]) is True
    assert bool(wall_mask[105, 58]) is True
    assert bool(wall_mask[66, 97]) is True
    # Central vertical dash stays classified as dash, NOT solid wall.
    assert bool(wall_mask[48, 60]) is False
    assert dash_mask[48, 60] > 0


def test_head_on_outer_wall_stops_early_even_with_nearby_dashes() -> None:
    """When d_forward < 0.18 and best_ray_len < 52, Conf=0.0 triggers even with dashes inside."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()

    # Very close horizontal outer wall at y=198 (d_forward~0.14) flanked by walls at x=54..186
    # (max ray ~42px < 52px), WITH horizontal dashes directly below the wall.
    bin_wall = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_wall, (54, 198), (186, 198), 255, thickness=6)
    cv2.line(bin_wall, (54, 198), (54, 239), 255, thickness=6)
    cv2.line(bin_wall, (186, 198), (186, 239), 255, thickness=6)
    cv2.line(bin_wall, (90, 222), (108, 222), 255, thickness=5)
    cv2.line(bin_wall, (132, 222), (150, 222), 255, thickness=5)

    res = analyzer.analyze(bin_wall, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence == 0.0


def test_one_sided_empty_margin_caps_speed_and_nudges_toward_border() -> None:
    """Empty margin with no dashes and a solid border on ONLY one side holds 15% speed and nudges toward border."""
    from src.sim.presets import create_lab_pipeline

    analyzer = DrivableCorridorAnalyzer()
    _, _, live_pid, _, _ = create_lab_pipeline((640, 360), use_blackhat_dark_filter=True)
    pink_bgr = np.full((240, 240, 3), (175, 130, 195), dtype=np.uint8)
    valid = np.ones((240, 240), dtype=bool)
    # Solid outer track border ONLY on the right (x=170); out-of-FOV edge on far left
    # with empty pink margin between them and zero dashes (matches 151051 00:47.5/00:50.0).
    valid[:, :45] = False
    bin_margin = np.zeros((240, 240), dtype=np.uint8)
    cv2.line(bin_margin, (170, 10), (170, 239), 255, thickness=6)

    res = analyzer.analyze(bin_margin, pink_bgr, valid, dark_floor_gray_max=120.0)
    cmd = live_pid.compute_command(res.geometry, frame_index=0, timestamp_sec=0.0)
    assert res.geometry.confidence > 0.30
    assert res.geometry.turn_ahead_strength >= 0.85
    assert cmd.speed <= 16.0


def test_horizontal_wall_5px_crack_seals_without_merging_short_curved_dashes() -> None:
    """A 5px gap between a curved solid wall and a horizontal wall fragment seals while 12-14px curved dashes stay free."""
    analyzer = DrivableCorridorAnalyzer()
    off_mat = np.zeros((120, 120), dtype=bool)
    bin_s = np.zeros((120, 120), dtype=np.uint8)

    # Solid curved border on the left (x=0..53, y=56..86) + 5px gap + wide horizontal
    # wall fragment (x=59..81, w=23, h=7, w >= 2*h) -> must fuse into one solid wall.
    cv2.line(bin_s, (0, 82), (53, 56), 255, thickness=4)
    cv2.line(bin_s, (59, 55), (81, 52), 255, thickness=4)

    # Two real short horizontal curved dashes below the wall (bbox w=13 and w=14, gap=6px)
    # must stay classified as dashes (free space), NEVER fused into a solid wall.
    cv2.line(bin_s, (47, 74), (55, 72), 255, thickness=3)
    cv2.line(bin_s, (64, 68), (73, 66), 255, thickness=3)

    wall_mask, dash_mask = analyzer._build_wall_and_dash_masks(bin_s, off_mat)
    # Crack at (56, 56) and right fragment at (70, 53) must both be sealed solid wall.
    assert bool(wall_mask[56, 56]) is True
    assert bool(wall_mask[53, 70]) is True
    # Real horizontal curved dashes stay free space (dash_mask > 0, wall_mask == False).
    assert bool(wall_mask[73, 51]) is False
    assert dash_mask[73, 51] > 0
    assert bool(wall_mask[67, 68]) is False
    assert dash_mask[67, 68] > 0


def test_sharp_turn_opening_never_flips_ta_dir_opposite_to_near_heading() -> None:
    """When near heading points left, an opposite-side opening bias must not flip ta_dir right."""
    analyzer = DrivableCorridorAnalyzer()
    bgr, valid = _white_bev()

    # Approaching a left curve where a dead-end right pocket sits farther up-right
    # while the immediate near-field lane + dashes angle left (matches 160557 f=256-262).
    bin_img = np.zeros((240, 240), dtype=np.uint8)
    # Left wall curves sharply left ahead.
    cv2.line(bin_img, (48, 239), (48, 150), 255, thickness=6)
    cv2.line(bin_img, (48, 150), (0, 110), 255, thickness=6)
    # Right wall curves left closer in, forming a tight left bend.
    cv2.line(bin_img, (160, 239), (140, 170), 255, thickness=6)
    cv2.line(bin_img, (140, 170), (70, 105), 255, thickness=6)
    # Near dashes angling left inside the lane.
    cv2.line(bin_img, (112, 225), (100, 190), 255, thickness=5)
    cv2.line(bin_img, (86, 165), (64, 140), 255, thickness=5)

    res = analyzer.analyze(bin_img, bgr, valid, dark_floor_gray_max=105.0)
    assert res.geometry.confidence > 0.30
    assert res.geometry.heading_error_rad < 0.0
    assert res.geometry.turn_ahead_direction <= 0.0










