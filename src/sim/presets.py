"""Centralized TechFPV hardware/camera profile and calibrated lab-track presets."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.control.pid import PIDLaneController
from src.core.exceptions import ConfigurationError
from src.geom.kinematics import BicycleKinematicsModel
from src.geom.lane_math import LaneMath
from src.geom.perspective import PerspectiveTransformer
from src.vision.lane_detector import ClassicalLaneDetector
from src.vision.overlay_renderer import FPVOverlayRenderer
from src.vision.preprocessor import LaneImagePreprocessor


@dataclass(frozen=True, slots=True)
class TechFPVSimProfile:
    """Simulation profile with measured car dimensions and approximate optics.

    The simulator retains its stable 20 FPS cadence; hardware measurements suggest
    25 FPS, a 0.534 horizon ratio, +2.4-degree pitch, 95-degree pinhole HFOV
    (about 113 degrees real), and 168/196 ms p50/p95 latency.
    """

    frame_width: int = 1280
    frame_height: int = 720
    fps: float = 20.0
    # Keep simulator projection stable; hardware optical hints are documented above.
    fov_deg: float = 120.0
    near_dist_m: float = 0.04
    far_dist_m: float = 0.24
    half_fov_width_m: float = 0.16
    # Measured physical dimensions converted from millimeters to meters.
    wheelbase_m: float = 0.044
    car_width_m: float = 0.03
    car_length_m: float = 0.07
    camera_height_m: float = 0.032
    camera_forward_offset_m: float = 0.036
    max_steering_deg: float = 19.0
    # Do not apply the measured pitch to FPVCameraRenderer until projection is calibrated.
    camera_pitch_deg: float = 18.0
    barrel_k1: float = 0.0

    @property
    def frame_size(self) -> tuple[int, int]:
        """Return ``(frame_width, frame_height)``."""
        return (self.frame_width, self.frame_height)

    @property
    def dt_sec(self) -> float:
        """Simulation step duration ``1.0 / fps`` in seconds (``0.05 s`` at 20 FPS)."""
        return 1.0 / self.fps


@dataclass(frozen=True, slots=True)
class LabControlProfile:
    """Tuned vision, kinematics, and PID parameters for 1.00 x 0.70 m lab tracks."""

    bev_size: tuple[int, int] = (240, 240)
    dst_margin_ratio: float = 0.20
    lane_width_m: float = 0.13
    half_fov_width_m: float = 0.16
    max_steering_rad: float = math.radians(19.0)
    lookahead_ratio: float = 0.78
    max_speed_mps: float = 0.32
    steering_tau_sec: float = 0.015
    speed_tau_sec: float = 0.03
    # Exclude overlapping return lanes from the distant hairpin camera view.
    far_field_crop_ratio: float = 0.78
    kp: float = 50.0
    ki: float = 0.15
    kd: float = 2.0
    heading_weight: float = 1.6
    min_speed: float = 15.0
    max_speed: float = 55.0
    error_speed_gain: float = 0.55
    curvature_speed_gain: float = 12.0

    @classmethod
    def for_web_sim(cls) -> LabControlProfile:
        """Tuned simulator profile completing clean multi-lap runs on all 3 lab tracks.

        Uses 30-degree steering clearance (matching the existing zero-off-track
        sim regression) and stronger curvature/heading braking so all tight
        hairpins on ``lab_pink``, ``lab_white_1``, and ``lab_white_2`` clear cleanly.
        """
        return cls(
            max_steering_rad=math.radians(30.0),
            lookahead_ratio=0.70,
            far_field_crop_ratio=0.78,
            kp=78.0,
            heading_weight=2.7,
            min_speed=14.0,
            max_speed=52.0,
            error_speed_gain=1.1,
            curvature_speed_gain=45.0,
        )

    def __post_init__(self) -> None:
        if (
            isinstance(self.lookahead_ratio, bool)
            or not isinstance(self.lookahead_ratio, (int, float))
            or not math.isfinite(float(self.lookahead_ratio))
            or not 0.0 < float(self.lookahead_ratio) <= 1.0
        ):
            raise ConfigurationError(
                f"lookahead_ratio must be finite and in (0.0, 1.0], "
                f"got {self.lookahead_ratio}."
            )
        object.__setattr__(self, "lookahead_ratio", float(self.lookahead_ratio))

    @property
    def bev_lane_width_px(self) -> float:
        """Expected lane width in BEV pixels for single-border extrapolation."""
        active_w = (1.0 - 2.0 * self.dst_margin_ratio) * float(self.bev_size[0])
        return (self.lane_width_m / (2.0 * self.half_fov_width_m)) * active_w


def create_lab_pipeline(
    frame_size: tuple[int, int] = (1280, 720),
    *,
    profile: LabControlProfile | None = None,
    edge_crop_ratio: float = 0.02,
    use_blackhat_dark_filter: bool = False,
) -> tuple[
    PerspectiveTransformer,
    ClassicalLaneDetector,
    PIDLaneController,
    FPVOverlayRenderer,
    BicycleKinematicsModel,
]:
    """Build a calibrated vision + control + kinematics pipeline for lab tracks.

    Enable ``use_blackhat_dark_filter`` for live camera frames; the simulator and
    replay pipeline keep their established segmentation behavior by default. On
    720p live frames, the detector includes a little more of the near field and
    enables temporal centerline continuity to reject adjacent-track hypotheses.
    """
    cfg = profile if profile is not None else LabControlProfile()
    is_live = use_blackhat_dark_filter and frame_size[1] >= 360
    source_roi = (
        np.array(
            [
                [0.10, 0.95],
                [0.90, 0.95],
                [0.68, 0.58],
                [0.32, 0.58],
            ],
            dtype=np.float32,
        )
        if is_live
        else None
    )
    transformer = PerspectiveTransformer.from_normalized(
        frame_width=frame_size[0],
        frame_height=frame_size[1],
        src_norm=source_roi,
        dst_margin_ratio=cfg.dst_margin_ratio,
        bev_size=cfg.bev_size,
    )
    preprocessor = LaneImagePreprocessor(
        transformer,
        track_mode="dark_on_light",
        use_blackhat_dark_filter=use_blackhat_dark_filter,
        min_component_area=18,
        edge_crop_ratio=edge_crop_ratio,
    )
    lane_w_px = 136.0 if is_live else cfg.bev_lane_width_px
    half_lane_w_px = (lane_w_px * 0.5) if is_live else (lane_w_px * 0.85)
    default_lookahead = LabControlProfile().lookahead_ratio
    live_lookahead_ratio = (
        min(cfg.lookahead_ratio, 0.63)
        if (is_live and (profile is None or cfg.lookahead_ratio == default_lookahead))
        else cfg.lookahead_ratio
    )
    detector = ClassicalLaneDetector(
        preprocessor,
        LaneMath(
            degree=2,
            lookahead_ratio=live_lookahead_ratio,
            half_lane_width_px=half_lane_w_px,
        ),
        window_margin_px=(
            30 if is_live else max(8, int(round(lane_w_px * 0.2)))
        ),
        min_lane_pixels=18,
        lane_width_px=lane_w_px,
        min_lane_separation_px=max(16, int(round(cfg.bev_lane_width_px * 0.45))),
        use_border_fusion=True,
        # Live ROI expansion is paired with continuity gating for nearby track overlaps.
        far_field_crop_ratio=0.45 if is_live else cfg.far_field_crop_ratio,
        continuity_max_jump_px=30.0 if is_live else None,
        whole_road_mode=is_live,
        dark_floor_gray_max=105.0 if is_live else None,
        corridor_mode=is_live,
    )
    controller = PIDLaneController(
        kp=26.0 if is_live else cfg.kp,
        ki=0.05 if is_live else cfg.ki,
        kd=3.5 if is_live else cfg.kd,
        heading_weight=0.9 if is_live else cfg.heading_weight,
        min_speed=cfg.min_speed,
        max_speed=38.0 if is_live else cfg.max_speed,
        error_speed_gain=0.85 if is_live else cfg.error_speed_gain,
        curvature_speed_gain=340.0 if is_live else cfg.curvature_speed_gain,
        steering_speed_gain=0.55 if is_live else 0.0,
        k_curvature=2500.0 if is_live else 0.0,
        curvature_deadband=0.0014 if is_live else 0.0,
        heading_full_confidence=0.50 if is_live else 0.0,
        conflict_heading_scale=0.35 if is_live else 1.0,
        steering_smoothing_alpha=0.35 if is_live else 1.0,
        max_wheel_delta_per_frame=8.5 if is_live else None,
        turn_ahead_gain=30.0 if is_live else 0.0,
        turn_ahead_speed_gain=1.35 if is_live else 0.0,
        fast_attack_turn_threshold=0.72 if is_live else None,
        corner_heading_boost=1.55 if is_live else 1.0,
        turn_coast_max_frames=0,
        turn_coast_speed=cfg.min_speed,
    )
    renderer = FPVOverlayRenderer(transformer, show_corridor_overlay=is_live)
    tech_hw = TechFPVSimProfile()
    kinematics = BicycleKinematicsModel(
        wheelbase_m=tech_hw.wheelbase_m,
        max_steering_rad=cfg.max_steering_rad,
        max_speed_mps=cfg.max_speed_mps,
        steering_tau_sec=cfg.steering_tau_sec,
        speed_tau_sec=cfg.speed_tau_sec,
    )
    return (transformer, detector, controller, renderer, kinematics)
