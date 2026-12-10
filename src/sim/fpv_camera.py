"""Real-time perspective FPV camera renderer over a ``RaceTrackMap``."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError, SimulationBoundsError
from src.core.models import FramePacket
from src.sim.track import RaceTrackMap


class FPVCameraRenderer:
    """Projects a ``RaceTrackMap`` into a low-mounted forward FPV camera frame.

    Uses ``cv2.warpPerspective`` to map the ground patch ahead of ``(x, y, yaw_rad)``
    into the lower FPV road trapezoid, matching ``PerspectiveTransformer.from_normalized``
    for natural Bird's-Eye View reconstruction at > 30 FPS.
    """

    def __init__(
        self,
        track: RaceTrackMap,
        *,
        frame_size: tuple[int, int] = (320, 240),
        near_dist_m: float = 0.16,
        far_dist_m: float = 1.25,
        half_fov_width_m: float = 0.55,
        sky_color_bgr: tuple[int, int, int] = (28, 30, 36),
    ) -> None:
        """Configure the virtual FPV camera geometry and resolution."""
        if not isinstance(track, RaceTrackMap):
            raise ConfigurationError("track must be an instance of RaceTrackMap.")
        if (
            not isinstance(frame_size, tuple)
            or len(frame_size) != 2
            or isinstance(frame_size[0], bool)
            or isinstance(frame_size[1], bool)
            or not isinstance(frame_size[0], int)
            or not isinstance(frame_size[1], int)
            or frame_size[0] <= 0
            or frame_size[1] <= 0
        ):
            raise ConfigurationError(
                f"frame_size must be a positive (width, height) tuple, got {frame_size}."
            )
        if (
            isinstance(near_dist_m, bool)
            or isinstance(far_dist_m, bool)
            or not isinstance(near_dist_m, (int, float))
            or not isinstance(far_dist_m, (int, float))
            or not (math.isfinite(near_dist_m) and math.isfinite(far_dist_m))
        ):
            raise ConfigurationError("near_dist_m and far_dist_m must be finite.")
        if near_dist_m <= 0.0 or far_dist_m <= near_dist_m:
            raise ConfigurationError(
                f"Must satisfy 0 < near_dist_m ({near_dist_m}) < far_dist_m ({far_dist_m})."
            )
        if (
            isinstance(half_fov_width_m, bool)
            or not isinstance(half_fov_width_m, (int, float))
            or not math.isfinite(half_fov_width_m)
            or half_fov_width_m <= 0.0
        ):
            raise ConfigurationError(
                f"half_fov_width_m must be > 0, got {half_fov_width_m}."
            )
        if (
            not isinstance(sky_color_bgr, tuple)
            or len(sky_color_bgr) != 3
            or any(
                isinstance(channel, bool)
                or not isinstance(channel, int)
                or not 0 <= channel <= 255
                for channel in sky_color_bgr
            )
        ):
            raise ConfigurationError(
                f"sky_color_bgr must be a 3-tuple of ints in [0, 255], got {sky_color_bgr}."
            )

        self._track: RaceTrackMap = track
        self._frame_size: tuple[int, int] = frame_size
        self._near_dist_m: float = float(near_dist_m)
        self._far_dist_m: float = float(far_dist_m)
        self._half_fov_width_m: float = float(half_fov_width_m)
        self._sky_color_bgr: tuple[int, int, int] = sky_color_bgr

        fw, fh = float(frame_size[0]), float(frame_size[1])
        # Matches PerspectiveTransformer.from_normalized default src_norm trapezoid
        self._fpv_quad: np.ndarray = np.array(
            [
                [0.10 * fw, 0.95 * fh],
                [0.90 * fw, 0.95 * fh],
                [0.68 * fw, 0.55 * fh],
                [0.32 * fw, 0.55 * fh],
            ],
            dtype=np.float32,
        )
        self._horizon_y: int = int(round(0.52 * fh))

    @property
    def frame_size(self) -> tuple[int, int]:
        """Output FPV frame dimensions ``(width, height)``."""
        return self._frame_size

    @property
    def track(self) -> RaceTrackMap:
        """Return the track rendered by this camera."""
        return self._track

    def render_frame(
        self,
        x: float,
        y: float,
        yaw_rad: float,
        *,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
        source_id: str = "fpv_sim",
    ) -> FramePacket:
        """Render the track from ``(x, y, yaw_rad)`` into a validated ``FramePacket``."""
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or isinstance(yaw_rad, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
            or not isinstance(yaw_rad, (int, float))
            or not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw_rad))
        ):
            raise SimulationBoundsError(
                f"Camera pose (x, y, yaw_rad) must be finite, got {(x, y, yaw_rad)}."
            )

        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        # Forward vector (cos, sin), right vector (sin, -cos) in CCW world
        fwd = np.array([cos_y, sin_y], dtype=np.float64)
        right = np.array([sin_y, -cos_y], dtype=np.float64)
        pos = np.array([x, y], dtype=np.float64)

        world_quad = np.vstack(
            [
                pos + self._near_dist_m * fwd - self._half_fov_width_m * right,
                pos + self._near_dist_m * fwd + self._half_fov_width_m * right,
                pos + self._far_dist_m * fwd + self._half_fov_width_m * right,
                pos + self._far_dist_m * fwd - self._half_fov_width_m * right,
            ]
        )
        tex_quad = self._track.world_to_texture(world_quad).astype(np.float32)

        homography = cv2.getPerspectiveTransform(tex_quad, self._fpv_quad)
        fpv_img = cv2.warpPerspective(
            self._track.texture,
            homography,
            self._frame_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(36, 44, 38),
        )
        # Render clean horizon/sky above the ground plane
        fpv_img[: self._horizon_y, :] = self._sky_color_bgr

        return FramePacket(
            image=fpv_img,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            source_id=source_id,
        )
