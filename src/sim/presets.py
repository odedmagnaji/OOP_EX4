"""Centralized TechFPV hardware/camera profile and calibrated lab-track presets."""

from __future__ import annotations

from dataclasses import dataclass

from src.control.pid import PIDLaneController
from src.geom.kinematics import BicycleKinematicsModel
from src.geom.lane_math import LaneMath
from src.geom.perspective import PerspectiveTransformer
from src.vision.lane_detector import ClassicalLaneDetector
from src.vision.overlay_renderer import FPVOverlayRenderer
from src.vision.preprocessor import LaneImagePreprocessor


@dataclass(frozen=True, slots=True)
class TechFPVSimProfile:
    """Simulation profile with measured car dimensions and approximate optics."""

    frame_width: int = 1280
    frame_height: int = 720
    fps: float = 20.0
    # Approximate optical and projection parameters pending physical calibration.
    fov_deg: float = 120.0
    near_dist_m: float = 0.04
    far_dist_m: float = 0.24
    half_fov_width_m: float = 0.16
    # Measured physical dimensions converted from millimeters to meters.
    wheelbase_m: float = 0.04
    car_width_m: float = 0.03
    car_length_m: float = 0.07
    camera_height_m: float = 0.04
    # Approximate camera/lens values pending calibration against physical hardware.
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
    max_steering_rad: float = 0.96
    max_speed_mps: float = 0.32
    steering_tau_sec: float = 0.015
    speed_tau_sec: float = 0.03
    # Exclude overlapping return lanes from the distant hairpin camera view.
    far_field_crop_ratio: float = 0.78
    kp: float = 50.0
    ki: float = 0.15
    kd: float = 2.0
    min_speed: float = 15.0
    max_speed: float = 55.0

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
) -> tuple[
    PerspectiveTransformer,
    ClassicalLaneDetector,
    PIDLaneController,
    FPVOverlayRenderer,
    BicycleKinematicsModel,
]:
    """Build a calibrated vision + control + kinematics pipeline for lab tracks."""
    cfg = profile if profile is not None else LabControlProfile()
    transformer = PerspectiveTransformer.from_normalized(
        frame_width=frame_size[0],
        frame_height=frame_size[1],
        dst_margin_ratio=cfg.dst_margin_ratio,
        bev_size=cfg.bev_size,
    )
    preprocessor = LaneImagePreprocessor(
        transformer,
        track_mode="dark_on_light",
        min_component_area=18,
        edge_crop_ratio=edge_crop_ratio,
    )
    lane_w_px = cfg.bev_lane_width_px
    detector = ClassicalLaneDetector(
        preprocessor,
        LaneMath(
            degree=2,
            lookahead_ratio=0.78,
            half_lane_width_px=lane_w_px * 0.85,
        ),
        window_margin_px=max(8, int(round(lane_w_px * 0.2))),
        min_lane_pixels=18,
        lane_width_px=lane_w_px,
        min_lane_separation_px=max(16, int(round(lane_w_px * 0.45))),
        use_border_fusion=True,
        far_field_crop_ratio=cfg.far_field_crop_ratio,
    )
    controller = PIDLaneController(
        kp=cfg.kp,
        ki=cfg.ki,
        kd=cfg.kd,
        heading_weight=1.6,
        min_speed=cfg.min_speed,
        max_speed=cfg.max_speed,
        error_speed_gain=0.55,
        curvature_speed_gain=12.0,
    )
    renderer = FPVOverlayRenderer(transformer)
    tech_hw = TechFPVSimProfile()
    kinematics = BicycleKinematicsModel(
        wheelbase_m=tech_hw.wheelbase_m,
        max_steering_rad=cfg.max_steering_rad,
        max_speed_mps=cfg.max_speed_mps,
        steering_tau_sec=cfg.steering_tau_sec,
        speed_tau_sec=cfg.speed_tau_sec,
    )
    return (transformer, detector, controller, renderer, kinematics)
