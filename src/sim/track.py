"""Closed racing-mat track geometry, lateral error queries, and texture rendering."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError, SimulationBoundsError
from src.core.models import VehicleState

TrackPreset = Literal["default", "lab_pink", "lab_white_1", "lab_white_2"]
_LAB_PRESETS: tuple[str, ...] = ("lab_pink", "lab_white_1", "lab_white_2")


def _catmull_rom_closed(waypoints: np.ndarray, samples_per_segment: int = 40) -> np.ndarray:
    """Sample a smooth closed Catmull-Rom spline through ``(K, 2)`` waypoints."""
    num_pts = waypoints.shape[0]
    sampled: list[np.ndarray] = []
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False, dtype=np.float64)[:, None]
    t2 = t * t
    t3 = t2 * t

    for idx in range(num_pts):
        p0 = waypoints[(idx - 1) % num_pts]
        p1 = waypoints[idx]
        p2 = waypoints[(idx + 1) % num_pts]
        p3 = waypoints[(idx + 2) % num_pts]

        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        sampled.append(seg)
    return np.vstack(sampled)


def _sample_circle_arc(
    center: np.ndarray,
    radius_m: float,
    start_rad: float,
    sweep_rad: float,
    max_step_m: float = 0.004,
) -> np.ndarray:
    """Sample a circular arc at a bounded world-space interval."""
    arc_length = abs(sweep_rad) * radius_m
    sample_count = max(2, int(math.ceil(arc_length / max_step_m)) + 1)
    angles = start_rad + np.linspace(
        0.0, sweep_rad, sample_count, dtype=np.float64
    )
    return center + radius_m * np.column_stack((np.cos(angles), np.sin(angles)))


def _round_closed_polyline(
    waypoints: np.ndarray,
    radius_m: float,
    max_step_m: float = 0.004,
) -> np.ndarray:
    """Replace polygon corners with tangent circular arcs and sample the closed path."""
    vertex_count = waypoints.shape[0]
    entries: list[np.ndarray] = []
    exits: list[np.ndarray] = []
    centers: list[np.ndarray | None] = []
    start_angles: list[float] = []
    sweeps: list[float] = []
    cutbacks: list[float] = []

    for index, point in enumerate(waypoints):
        incoming = point - waypoints[index - 1]
        outgoing = waypoints[(index + 1) % vertex_count] - point
        incoming /= np.linalg.norm(incoming)
        outgoing /= np.linalg.norm(outgoing)
        cross = float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0])
        sweep = math.atan2(cross, float(np.dot(incoming, outgoing)))
        cutback = (
            radius_m * math.tan(abs(sweep) / 2.0)
            if abs(sweep) > 1e-8
            else 0.0
        )
        entry = point - cutback * incoming
        exit_point = point + cutback * outgoing
        entries.append(entry)
        exits.append(exit_point)
        cutbacks.append(cutback)
        sweeps.append(sweep)

        if abs(sweep) <= 1e-8:
            centers.append(None)
            start_angles.append(0.0)
            continue

        left_normal = np.array([-incoming[1], incoming[0]], dtype=np.float64)
        center = entry + math.copysign(radius_m, sweep) * left_normal
        centers.append(center)
        start_angles.append(
            math.atan2(float(entry[1] - center[1]), float(entry[0] - center[0]))
        )

    for index in range(vertex_count):
        edge_length = float(
            np.linalg.norm(waypoints[(index + 1) % vertex_count] - waypoints[index])
        )
        if cutbacks[index] + cutbacks[(index + 1) % vertex_count] >= edge_length:
            raise ConfigurationError(
                "Lab track corner radii overlap on a centerline segment."
            )

    sampled: list[np.ndarray] = []
    for index in range(vertex_count):
        center = centers[index]
        if center is None:
            corner = waypoints[index][None, :]
        else:
            corner = _sample_circle_arc(
                center,
                radius_m,
                start_angles[index],
                sweeps[index],
                max_step_m,
            )
        if sampled and np.linalg.norm(sampled[-1] - corner[0]) <= 1e-9:
            corner = corner[1:]
        sampled.extend(corner)

        next_entry = entries[(index + 1) % vertex_count]
        segment = next_entry - exits[index]
        segment_length = float(np.linalg.norm(segment))
        segment_steps = max(1, int(math.ceil(segment_length / max_step_m)))
        for step in range(1, segment_steps):
            sampled.append(exits[index] + segment * (step / segment_steps))

    return np.asarray(sampled, dtype=np.float64)


class RaceTrackMap:
    """Closed indoor racing mat with straights, hairpins, curbs, and start/finish line.

    Provides vectorized geometric queries (``signed_lateral_offset``,
    ``is_on_track``, ``lap_progress``) and pre-renders a high-resolution BGR
    top-down texture for fast ``cv2.warpPerspective`` FPV camera projection.
    """

    def __init__(
        self,
        *,
        track_preset: TrackPreset = "default",
        track_half_width_m: float | None = None,
        pixels_per_meter: int | None = None,
        mat_padding_m: float = 0.90,
        distractors: bool = False,
    ) -> None:
        """Build the closed track centerline and pre-render the mat texture."""
        if track_preset not in ("default", *_LAB_PRESETS):
            raise ConfigurationError(
                f"track_preset must be one of ('default', 'lab_pink', 'lab_white_1', 'lab_white_2'), "
                f"got {track_preset!r}."
            )
        if not isinstance(distractors, bool):
            raise ConfigurationError("distractors must be a bool.")

        is_lab = track_preset in _LAB_PRESETS
        eff_half_width = (
            track_half_width_m
            if track_half_width_m is not None
            else (0.065 if is_lab else 0.30)
        )
        eff_ppm = (
            pixels_per_meter
            if pixels_per_meter is not None
            else (800 if is_lab else 200)
        )
        min_hw = 0.02 if is_lab else 0.05

        if (
            isinstance(eff_half_width, bool)
            or not isinstance(eff_half_width, (int, float))
            or not math.isfinite(eff_half_width)
            or eff_half_width <= min_hw
        ):
            raise ConfigurationError(
                f"track_half_width_m must be > {min_hw}, got {eff_half_width}."
            )
        if (
            isinstance(eff_ppm, bool)
            or not isinstance(eff_ppm, int)
            or eff_ppm < 50
        ):
            raise ConfigurationError(
                f"pixels_per_meter must be an integer >= 50, got {eff_ppm}."
            )
        if (
            isinstance(mat_padding_m, bool)
            or not isinstance(mat_padding_m, (int, float))
            or not math.isfinite(mat_padding_m)
            or mat_padding_m < 0.2
        ):
            raise ConfigurationError(
                f"mat_padding_m must be >= 0.2, got {mat_padding_m}."
            )

        self._preset: TrackPreset = track_preset
        self._distractors: bool = distractors
        self._half_width_m: float = float(eff_half_width)
        self._ppm: int = eff_ppm

        if is_lab:
            raw_loop = self._build_lab_centerline(track_preset)
            self._centerline: np.ndarray = raw_loop
            self._world_width_m: float = 1.00
            self._world_height_m: float = 0.70
        else:
            # Closed loop (CCW) with long bottom straight, right hairpin, top chicane, left hairpin
            waypoints = np.array(
                [
                    [1.40, 0.95],
                    [2.60, 0.95],
                    [3.90, 0.95],
                    [4.65, 1.35],
                    [4.80, 2.00],
                    [4.50, 2.65],
                    [3.70, 2.90],
                    [2.90, 2.55],
                    [2.20, 2.25],
                    [1.50, 2.65],
                    [0.95, 2.50],
                    [0.75, 1.75],
                    [0.95, 1.15],
                ],
                dtype=np.float64,
            )
            # Keep the tightest hairpin radius larger than the drivable half-width.
            waypoints *= 1.3
            raw_loop = _catmull_rom_closed(waypoints, samples_per_segment=45)

            # Shift so minimum coordinate has mat_padding_m margin
            min_xy = np.min(raw_loop, axis=0) - mat_padding_m
            self._centerline = raw_loop - min_xy
            max_xy = np.max(self._centerline, axis=0) + mat_padding_m
            self._world_width_m = float(max_xy[0])
            self._world_height_m = float(max_xy[1])

        self._tex_w: int = int(math.ceil(self._world_width_m * self._ppm))
        self._tex_h: int = int(math.ceil(self._world_height_m * self._ppm))

        # Precompute tangents, right normals, and cumulative arc length
        next_pts = np.roll(self._centerline, -1, axis=0)
        diffs = next_pts - self._centerline
        seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
        next_diffs = np.roll(diffs, -1, axis=0)
        turn_cross = diffs[:, 0] * next_diffs[:, 1] - diffs[:, 1] * next_diffs[:, 0]
        turn_dot = np.einsum("ij,ij->i", diffs, next_diffs)
        curvature = np.abs(np.arctan2(turn_cross, turn_dot)) / np.maximum(
            seg_lengths, 1e-12
        )
        max_curvature = float(np.max(curvature))
        if (
            not is_lab
            and max_curvature > 0.0
            and self._half_width_m >= 1.0 / max_curvature
        ):
            raise ConfigurationError(
                "track_half_width_m must be smaller than the minimum centerline "
                f"turn radius ({1.0 / max_curvature:.3f} m)."
            )
        self._total_length_m: float = float(np.sum(seg_lengths))
        self._cum_arc_m: np.ndarray = np.concatenate(
            (np.array([0.0], dtype=np.float64), np.cumsum(seg_lengths[:-1]))
        )
        safe_lens = np.maximum(seg_lengths, 1e-9)[:, None]
        self._tangents: np.ndarray = diffs / safe_lens
        # For CCW loop, outward right normal is (tangent_y, -tangent_x)
        self._right_normals: np.ndarray = np.column_stack(
            (self._tangents[:, 1], -self._tangents[:, 0])
        )

        texture = self._render_texture()
        self._texture: np.ndarray = np.frombuffer(
            texture.tobytes(), dtype=np.uint8
        ).reshape(texture.shape)

    @property
    def track_half_width_m(self) -> float:
        """Half-width of the drivable asphalt lane in meters."""
        return self._half_width_m

    @property
    def total_length_m(self) -> float:
        """Total closed-loop centerline length in meters."""
        return self._total_length_m

    @property
    def pixels_per_meter(self) -> int:
        """Top-down texture resolution in pixels per meter."""
        return self._ppm

    @property
    def texture(self) -> np.ndarray:
        """Top-down BGR ``uint8`` texture of the racing mat (read-only view)."""
        return self._texture

    @property
    def board_size_m(self) -> tuple[float, float]:
        """Physical mat dimensions ``(width_m, height_m)``."""
        return (self._world_width_m, self._world_height_m)

    @property
    def centerline_points_m(self) -> np.ndarray:
        """Copy of the ``(N, 2)`` world centerline coordinates in meters."""
        return self._centerline.copy()

    @property
    def track_preset(self) -> TrackPreset:
        """Active track preset identifier."""
        return self._preset

    @staticmethod
    def _build_lab_centerline(preset: TrackPreset) -> np.ndarray:
        """Return a rounded lab loop oriented from portrait photos by 90° CCW."""
        # Portrait image coordinates (u across, v down) map to board coordinates
        # as (x, y) = (1 - v, u), putting each 1.00 m side horizontally.
        if preset == "lab_pink":
            waypoints = np.array(
                [
                    [0.10, 0.08],
                    [0.92, 0.08],
                    [0.92, 0.26],
                    [0.70, 0.26],
                    [0.70, 0.44],
                    [0.92, 0.44],
                    [0.92, 0.62],
                    [0.10, 0.62],
                ],
                dtype=np.float64,
            )
            centerline = _round_closed_polyline(waypoints, radius_m=0.085)
            start_index = int(
                np.argmin(
                    np.linalg.norm(
                        centerline - np.array([0.20, 0.08], dtype=np.float64),
                        axis=1,
                    )
                )
            )
            return np.roll(centerline, -start_index, axis=0)

        if preset == "lab_white_1":
            return RaceTrackMap._build_white_one_centerline()
        return RaceTrackMap._build_white_two_centerline()

    @staticmethod
    def _build_white_one_centerline() -> np.ndarray:
        """Build the #1 track with a top straight and two broad inward lobes."""
        left_x, right_x = 0.16, 0.84
        turn_radius = 0.085
        straight_y = 0.60
        wave_y = straight_y - 2.0 * turn_radius
        right_turn = _sample_circle_arc(
            np.array([right_x, straight_y - turn_radius], dtype=np.float64),
            turn_radius,
            math.pi / 2.0,
            -math.pi,
        )
        t = np.linspace(0.0, 1.0, 401, dtype=np.float64)
        double_lobe = wave_y - 0.06 * np.sin(2.0 * math.pi * t) ** 2
        lower_return = np.column_stack(
            (right_x - (right_x - left_x) * t, double_lobe)
        )
        left_turn = _sample_circle_arc(
            np.array([left_x, straight_y - turn_radius], dtype=np.float64),
            turn_radius,
            -math.pi / 2.0,
            -math.pi,
        )
        top_straight = np.column_stack(
            (
                np.linspace(left_x, right_x, 171, dtype=np.float64),
                np.full(171, straight_y, dtype=np.float64),
            )
        )
        return np.vstack(
            [segment[:-1] for segment in (top_straight, right_turn, lower_return, left_turn)]
        )

    @staticmethod
    def _build_white_two_centerline() -> np.ndarray:
        """Build the #2 track with rounded ends joined by a wide inward C-arc."""
        left_x, right_x = 0.16, 0.84
        turn_radius = 0.085
        bottom_y = 0.10
        arc_start_y = bottom_y + 2.0 * turn_radius
        bottom_straight = np.column_stack(
            (
                np.linspace(left_x, right_x, 171, dtype=np.float64),
                np.full(171, bottom_y, dtype=np.float64),
            )
        )
        right_turn = _sample_circle_arc(
            np.array([right_x, bottom_y + turn_radius], dtype=np.float64),
            turn_radius,
            -math.pi / 2.0,
            math.pi,
        )
        t = np.linspace(0.0, 1.0, 401, dtype=np.float64)
        inward_c_arc = arc_start_y + 0.14 * np.sin(math.pi * t) ** 2
        upper_return = np.column_stack(
            (right_x - (right_x - left_x) * t, inward_c_arc)
        )
        left_turn = _sample_circle_arc(
            np.array([left_x, bottom_y + turn_radius], dtype=np.float64),
            turn_radius,
            math.pi / 2.0,
            math.pi,
        )
        return np.vstack(
            [
                segment[:-1]
                for segment in (bottom_straight, right_turn, upper_return, left_turn)
            ]
        )

    def world_to_texture(self, points_m: np.ndarray) -> np.ndarray:
        """Convert ``(N, 2)`` world ``(x, y)`` meters to texture pixel ``(tx, ty)``."""
        if (
            not isinstance(points_m, np.ndarray)
            or points_m.ndim != 2
            or points_m.shape[1] != 2
            or not np.issubdtype(points_m.dtype, np.number)
            or not np.all(np.isfinite(points_m))
        ):
            raise SimulationBoundsError(
                "points_m must be a finite numeric numpy.ndarray with shape (N, 2)."
            )
        pts = np.asarray(points_m, dtype=np.float64)
        tx = pts[:, 0] * float(self._ppm)
        ty = float(self._tex_h) - pts[:, 1] * float(self._ppm)
        return np.column_stack((tx, ty))

    def start_pose(self) -> VehicleState:
        """Return the initial ``VehicleState`` aligned with the start/finish line."""
        x0, y0 = float(self._centerline[0, 0]), float(self._centerline[0, 1])
        tx, ty = float(self._tangents[0, 0]), float(self._tangents[0, 1])
        yaw = math.atan2(ty, tx)
        return VehicleState(
            x=x0,
            y=y0,
            heading_rad=yaw,
            velocity_mps=0.0,
            steering_angle_rad=0.0,
            timestamp_sec=0.0,
            laps_completed=0,
            off_track_frames=0,
            is_on_track=True,
        )

    def _nearest_index(self, x: float, y: float) -> int:
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
            or not (math.isfinite(x) and math.isfinite(y))
        ):
            raise SimulationBoundsError(f"Position (x, y) must be finite, got {(x, y)}.")
        dx = self._centerline[:, 0] - x
        dy = self._centerline[:, 1] - y
        return int(np.argmin(dx * dx + dy * dy))

    def signed_lateral_offset(self, x: float, y: float) -> float:
        """Return signed lateral distance in meters (positive = right of centerline)."""
        idx = self._nearest_index(x, y)
        vx = x - float(self._centerline[idx, 0])
        vy = y - float(self._centerline[idx, 1])
        nx, ny = float(self._right_normals[idx, 0]), float(self._right_normals[idx, 1])
        return vx * nx + vy * ny

    def is_on_track(self, x: float, y: float) -> bool:
        """Return True if ``(x, y)`` lies within ``track_half_width_m`` of centerline."""
        return bool(abs(self.signed_lateral_offset(x, y)) <= self._half_width_m)

    def lap_progress(self, x: float, y: float) -> float:
        """Return normalized progress along the closed track in ``[0.0, 1.0)``."""
        idx = self._nearest_index(x, y)
        return float(self._cum_arc_m[idx] / self._total_length_m)

    def _render_texture(self) -> np.ndarray:
        """Render mat surface, lane borders, dashed centerline, and start line."""
        if self._preset in _LAB_PRESETS:
            return self._render_lab_texture()
        tex_w = self._tex_w
        tex_h = self._tex_h
        # Mat background: dark studio/floor green-gray
        tex = np.full((tex_h, tex_w, 3), (36, 44, 38), dtype=np.uint8)

        center_px = self.world_to_texture(self._centerline)
        left_edge_m = self._centerline - self._right_normals * self._half_width_m
        right_edge_m = self._centerline + self._right_normals * self._half_width_m
        left_px = self.world_to_texture(left_edge_m)
        right_px = self.world_to_texture(right_edge_m)

        # 1. Asphalt road surface
        road_thickness = max(4, int(round(2.0 * self._half_width_m * self._ppm)))
        cv2.polylines(
            tex,
            [np.round(center_px).astype(np.int32).reshape(-1, 1, 2)],
            isClosed=True,
            color=(45, 45, 48),
            thickness=road_thickness,
            lineType=cv2.LINE_AA,
        )

        # 2. Red-white curbs along outer boundaries + crisp inner white boundary line
        curb_thickness = max(3, int(round(0.035 * self._ppm)))
        num_pts = self._centerline.shape[0]
        curb_block = 5
        for start in range(0, num_pts, curb_block):
            end = min(num_pts, start + curb_block + 1)
            is_white = (start // curb_block) % 2 == 0
            curb_color = (245, 245, 245) if is_white else (35, 35, 210)
            for edge_px in (left_px, right_px):
                seg = np.round(edge_px[start:end]).astype(np.int32).reshape(-1, 1, 2)
                if seg.shape[0] >= 2:
                    cv2.polylines(
                        tex,
                        [seg],
                        isClosed=False,
                        color=curb_color,
                        thickness=curb_thickness,
                        lineType=cv2.LINE_AA,
                    )

        # Thin solid white edge inside curbs for clean continuous BEV edge detection
        edge_line_thickness = max(2, int(round(0.015 * self._ppm)))
        inner_left = self.world_to_texture(
            self._centerline - self._right_normals * (self._half_width_m - 0.025)
        )
        inner_right = self.world_to_texture(
            self._centerline + self._right_normals * (self._half_width_m - 0.025)
        )
        for edge_px in (inner_left, inner_right):
            cv2.polylines(
                tex,
                [np.round(edge_px).astype(np.int32).reshape(-1, 1, 2)],
                isClosed=True,
                color=(240, 240, 240),
                thickness=edge_line_thickness,
                lineType=cv2.LINE_AA,
            )

        # 3. White/silver dashed centerline (visually crisp on dark asphalt)
        dash_thickness = max(2, int(round(0.02 * self._ppm)))
        dash_len = 6
        for start in range(0, num_pts, dash_len * 2):
            end = min(num_pts, start + dash_len)
            seg = np.round(center_px[start:end]).astype(np.int32).reshape(-1, 1, 2)
            if seg.shape[0] >= 2:
                cv2.polylines(
                    tex,
                    [seg],
                    isClosed=False,
                    color=(172, 172, 172),
                    thickness=dash_thickness,
                    lineType=cv2.LINE_AA,
                )

        # 4. Checkered start/finish line across track at index 0
        p_center = self._centerline[0]
        n_vec = self._right_normals[0]
        t_vec = self._tangents[0]
        num_checks = 8
        check_step = (2.0 * self._half_width_m * 0.85) / num_checks
        for row in range(2):
            for col in range(num_checks):
                if (row + col) % 2 == 0:
                    lat = -self._half_width_m * 0.85 + (col + 0.5) * check_step
                    lon = (row - 0.5) * check_step
                    world_pt = p_center + lat * n_vec + lon * t_vec
                    px_pt = self.world_to_texture(world_pt[None, :])[0]
                    r_px = max(2, int(round(0.45 * check_step * self._ppm)))
                    cv2.circle(
                        tex,
                        (int(round(px_pt[0])), int(round(px_pt[1]))),
                        r_px,
                        (210, 210, 210),
                        thickness=-1,
                    )

        return tex

    def _render_lab_texture(self) -> np.ndarray:
        """Render a 1.00 x 0.70 m light-background lab track with black marker lines."""
        tex_w = self._tex_w
        tex_h = self._tex_h
        bg_color = (195, 175, 232) if self._preset == "lab_pink" else (242, 242, 240)
        tex = np.full((tex_h, tex_w, 3), bg_color, dtype=np.uint8)

        center_px = self.world_to_texture(self._centerline)
        left_px = self.world_to_texture(
            self._centerline - self._right_normals * self._half_width_m
        )
        right_px = self.world_to_texture(
            self._centerline + self._right_normals * self._half_width_m
        )

        border_thickness = max(2, int(round(0.005 * self._ppm)))
        for edge_px in (left_px, right_px):
            cv2.polylines(
                tex,
                [np.round(edge_px).astype(np.int32).reshape(-1, 1, 2)],
                isClosed=True,
                color=(18, 18, 18),
                thickness=border_thickness,
                lineType=cv2.LINE_AA,
            )

        dash_thickness = max(2, int(round(0.004 * self._ppm)))
        num_pts = self._centerline.shape[0]
        dash_len = 5 if self._preset == "lab_white_1" else 7
        dash_step = 18 if self._preset == "lab_white_1" else 14
        for start in range(0, num_pts, dash_step):
            end = min(num_pts, start + dash_len)
            seg = np.round(center_px[start:end]).astype(np.int32).reshape(-1, 1, 2)
            if seg.shape[0] >= 2:
                cv2.polylines(
                    tex,
                    [seg],
                    isClosed=False,
                    color=(22, 22, 22),
                    thickness=dash_thickness,
                    lineType=cv2.LINE_AA,
                )

        if self._distractors:
            if self._preset == "lab_pink":
                # Blue-white arrow sign inside right area + tiny corner text marks
                sign_center = self.world_to_texture(np.array([[0.50, 0.35]]))[0]
                cx, cy = int(round(sign_center[0])), int(round(sign_center[1]))
                cv2.rectangle(
                    tex,
                    (cx - 28, cy - 18),
                    (cx + 28, cy + 18),
                    (205, 95, 20),
                    thickness=-1,
                )
                cv2.arrowedLine(
                    tex,
                    (cx - 16, cy),
                    (cx + 16, cy),
                    (245, 245, 245),
                    thickness=3,
                    tipLength=0.35,
                )
                cv2.putText(
                    tex,
                    "LAB",
                    (18, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (40, 40, 40),
                    1,
                )
            elif self._preset == "lab_white_2":
                # Light marker smudges near outer corners
                smudge_px = self.world_to_texture(np.array([[0.93, 0.64], [0.06, 0.06]]))
                for sx, sy in smudge_px:
                    cv2.circle(
                        tex,
                        (int(round(sx)), int(round(sy))),
                        6,
                        (140, 140, 140),
                        thickness=-1,
                    )

        return tex
