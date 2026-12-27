"""Vectorized FPV-to-BEV image preprocessing and lane-marking segmentation."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError, InvalidFrameError
from src.core.models import FramePacket
from src.geom.perspective import PerspectiveTransformer

TrackMode = Literal["light_on_dark", "dark_on_light"]


def _validate_uint8_threshold(value: int, name: str, *, max_val: int = 255) -> int:
    """Validate an integer threshold in ``[0, max_val]``."""
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= max_val):
        raise ConfigurationError(
            f"{name} must be an integer in [0, {max_val}], got {value}."
        )
    return value


class LaneImagePreprocessor:
    """Vectorized color-space and brightness preprocessor for lane-marking extraction.

    Supports both ``light_on_dark`` (default, white/yellow markings on dark asphalt)
    and ``dark_on_light`` (black marker lines on white or light-pink lab mats,
    robust to shadows, glare, and colored distractors).
    """

    def __init__(
        self,
        transformer: PerspectiveTransformer,
        *,
        track_mode: TrackMode = "light_on_dark",
        white_l_min: int = 180,
        white_s_max: int = 90,
        white_v_min: int = 180,
        brightness_min: int = 190,
        yellow_h_min: int = 15,
        yellow_h_max: int = 38,
        yellow_s_min: int = 80,
        yellow_v_min: int = 120,
        dark_v_max: int = 115,
        dark_s_max: int = 120,
        local_contrast_min: int = 28,
        use_blackhat_dark_filter: bool = True,
        min_component_area: int = 0,
        edge_crop_ratio: float = 0.0,
        camera_matrix: np.ndarray | None = None,
        dist_coeffs: np.ndarray | None = None,
        morph_kernel_size: int = 3,
    ) -> None:
        """Initialize perspective transform, track polarity, and image filters.

        ``use_blackhat_dark_filter`` isolates thin dark markings from broad dark
        regions when processing ``dark_on_light`` track frames.
        """
        if not isinstance(transformer, PerspectiveTransformer):
            raise ConfigurationError(
                "transformer must be an instance of PerspectiveTransformer."
            )
        if track_mode not in ("light_on_dark", "dark_on_light"):
            raise ConfigurationError(
                f"track_mode must be 'light_on_dark' or 'dark_on_light', got {track_mode!r}."
            )

        self._transformer = transformer
        self._track_mode: TrackMode = track_mode
        self._white_l_min = _validate_uint8_threshold(white_l_min, "white_l_min")
        self._white_s_max = _validate_uint8_threshold(white_s_max, "white_s_max")
        self._white_v_min = _validate_uint8_threshold(white_v_min, "white_v_min")
        self._brightness_min = _validate_uint8_threshold(brightness_min, "brightness_min")
        self._yellow_h_min = _validate_uint8_threshold(
            yellow_h_min, "yellow_h_min", max_val=179
        )
        self._yellow_h_max = _validate_uint8_threshold(
            yellow_h_max, "yellow_h_max", max_val=179
        )
        if self._yellow_h_min > self._yellow_h_max:
            raise ConfigurationError(
                f"yellow_h_min ({self._yellow_h_min}) must be <= yellow_h_max ({self._yellow_h_max})."
            )
        self._yellow_s_min = _validate_uint8_threshold(yellow_s_min, "yellow_s_min")
        self._yellow_v_min = _validate_uint8_threshold(yellow_v_min, "yellow_v_min")

        self._dark_v_max = _validate_uint8_threshold(dark_v_max, "dark_v_max")
        self._dark_s_max = _validate_uint8_threshold(dark_s_max, "dark_s_max")
        self._local_contrast_min = _validate_uint8_threshold(
            local_contrast_min, "local_contrast_min"
        )
        if not isinstance(use_blackhat_dark_filter, bool):
            raise ConfigurationError("use_blackhat_dark_filter must be a bool.")
        self._use_blackhat_dark_filter = use_blackhat_dark_filter
        if (
            isinstance(min_component_area, bool)
            or not isinstance(min_component_area, int)
            or min_component_area < 0
        ):
            raise ConfigurationError(
                f"min_component_area must be an int >= 0, got {min_component_area}."
            )
        self._min_component_area = min_component_area

        if (
            isinstance(edge_crop_ratio, bool)
            or not isinstance(edge_crop_ratio, (int, float))
            or not math.isfinite(float(edge_crop_ratio))
            or not (0.0 <= float(edge_crop_ratio) < 0.25)
        ):
            raise ConfigurationError(
                f"edge_crop_ratio must be in [0.0, 0.25), got {edge_crop_ratio}."
            )
        self._edge_crop_ratio = float(edge_crop_ratio)

        self._camera_matrix: np.ndarray | None = None
        self._dist_coeffs: np.ndarray | None = None
        if (camera_matrix is None) != (dist_coeffs is None):
            raise ConfigurationError(
                "camera_matrix and dist_coeffs must both be provided or both be None."
            )
        if camera_matrix is not None and dist_coeffs is not None:
            try:
                cam_arr = np.asarray(camera_matrix, dtype=np.float64)
                dist_arr = np.asarray(dist_coeffs, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(
                    "camera_matrix and dist_coeffs must contain numeric values."
                ) from exc
            if (
                cam_arr.shape != (3, 3)
                or not np.all(np.isfinite(cam_arr))
                or cam_arr[0, 0] <= 0.0
                or cam_arr[1, 1] <= 0.0
            ):
                raise ConfigurationError(
                    "camera_matrix must be finite with shape (3, 3) and positive "
                    f"focal lengths, got {cam_arr.shape}."
                )
            if (
                dist_arr.ndim not in (1, 2)
                or (
                    dist_arr.ndim == 2
                    and dist_arr.shape[0] != 1
                    and dist_arr.shape[1] != 1
                )
                or dist_arr.size not in (4, 5, 8, 12, 14)
                or not np.all(np.isfinite(dist_arr))
            ):
                raise ConfigurationError(
                    "dist_coeffs must be a finite vector with 4, 5, 8, 12, or 14 values."
                )
            self._camera_matrix = cam_arr.copy()
            self._dist_coeffs = dist_arr.copy()

        if (
            isinstance(morph_kernel_size, bool)
            or not isinstance(morph_kernel_size, int)
            or morph_kernel_size < 1
            or morph_kernel_size % 2 == 0
        ):
            raise ConfigurationError(
                f"morph_kernel_size must be a positive odd integer, got {morph_kernel_size}."
            )
        self._morph_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size)
            )
            if morph_kernel_size > 1
            else None
        )
        self._blackhat_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (47, 5)
        )
        self._blackhat_kernel_v = cv2.getStructuringElement(
            cv2.MORPH_RECT, (5, 47)
        )
        self._valid_bev_mask_cache: dict[tuple[int, int], np.ndarray] = {}
        # Precompute the top source-ROI row (with margin for morphological kernels)
        # so dark-on-light blackhat filtering skips irrelevant sky/ceiling rows.
        bev_w, bev_h = self._transformer.bev_size
        bev_corners = np.array(
            [[0.0, 0.0], [float(bev_w - 1), 0.0], [float(bev_w - 1), float(bev_h - 1)], [0.0, float(bev_h - 1)]],
            dtype=np.float64,
        )
        fpv_corners = self._transformer.points_to_fpv(bev_corners)
        self._roi_min_y: int = max(0, int(math.floor(float(np.min(fpv_corners[:, 1])))) - 28)

    @property
    def transformer(self) -> PerspectiveTransformer:
        """Return the ``PerspectiveTransformer`` used for BEV projection."""
        return self._transformer

    @property
    def track_mode(self) -> TrackMode:
        """Return the configured track polarity mode."""
        return self._track_mode

    def extract_mask(self, bgr_image: np.ndarray) -> np.ndarray:
        """Compute a vectorized binary lane-marking mask ``(0 or 255)`` from a BGR image.

        Raises:
            InvalidFrameError: If ``bgr_image`` is not a valid 3-channel ``uint8`` array.
        """
        if (
            not isinstance(bgr_image, np.ndarray)
            or bgr_image.ndim != 3
            or bgr_image.shape[2] != 3
            or bgr_image.shape[0] <= 0
            or bgr_image.shape[1] <= 0
            or bgr_image.dtype != np.uint8
        ):
            raise InvalidFrameError(
                "bgr_image must be a non-empty (H, W, 3) uint8 numpy.ndarray."
            )

        if self._track_mode == "light_on_dark":
            mask = self._extract_light_on_dark(bgr_image)
        else:
            mask = self._extract_dark_on_light(bgr_image)

        if self._edge_crop_ratio > 0.0:
            h, w = mask.shape
            crop_x = int(round(w * self._edge_crop_ratio))
            crop_y = int(round(h * self._edge_crop_ratio))
            if crop_x > 0:
                mask[:, :crop_x] = 0
                mask[:, w - crop_x :] = 0
            if crop_y > 0:
                mask[:crop_y, :] = 0

        return mask

    def _extract_light_on_dark(self, bgr_image: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

        l_channel = hls[:, :, 1]
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]

        white_hls = l_channel >= self._white_l_min
        white_hsv = (v_channel >= self._white_v_min) & (s_channel <= self._white_s_max)
        bright_gray = gray >= self._brightness_min

        yellow_lower = np.array(
            [self._yellow_h_min, self._yellow_s_min, self._yellow_v_min],
            dtype=np.uint8,
        )
        yellow_upper = np.array([self._yellow_h_max, 255, 255], dtype=np.uint8)
        yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper) > 0

        combined = (white_hls & white_hsv) | bright_gray | yellow_mask
        mask = np.where(combined, np.uint8(255), np.uint8(0))

        if self._morph_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)
        return mask

    def _extract_dark_on_light(self, bgr_image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]

        low_sat = s_channel <= self._dark_s_max
        if self._use_blackhat_dark_filter:
            dark_line_h = cv2.morphologyEx(
                gray, cv2.MORPH_BLACKHAT, self._blackhat_kernel
            )
            dark_line_v = cv2.morphologyEx(
                gray, cv2.MORPH_BLACKHAT, self._blackhat_kernel_v
            )
            dark_line_contrast = np.maximum(dark_line_h, dark_line_v)
            # Use full-resolution luma (gray) alongside saturation so thin
            # horizontal black borders on saturated colored mats (e.g. pink with
            # H.264 4:2:0 chroma bleed inflating V and S) remain intact while
            # bright colored distractors (V > dark_v_max + 35) stay rejected.
            gray_support_max = max(85, self._dark_v_max - 10)
            gray_ceiling = min(255, self._dark_v_max + 10)
            dark_pixel_support = (s_channel <= self._dark_s_max) | (
                gray <= gray_support_max
            )
            # Suppress bright blue/purple car-headlight LED glare (H in [95, 160],
            # high S and V) so headlight reflections never create false dark edges.
            h_channel = hsv[:, :, 0]
            led_glare = (
                (h_channel >= 95)
                & (h_channel <= 160)
                & (s_channel >= 75)
                & (v_channel >= 165)
            )
            dark_marking = (
                (dark_line_contrast >= self._local_contrast_min)
                & (gray <= gray_ceiling)
                & (v_channel <= min(255, self._dark_v_max + 35))
                & dark_pixel_support
                & (~led_glare)
            )
        else:
            local_bg = cv2.blur(gray, (31, 31))
            contrast = local_bg.astype(np.int16) - gray.astype(np.int16)
            direct_dark = (v_channel <= self._dark_v_max) & low_sat
            contrast_dark = (
                (contrast >= self._local_contrast_min)
                & (v_channel <= min(255, self._dark_v_max + 35))
                & low_sat
            )
            dark_marking = direct_dark | contrast_dark

        mask = np.where(dark_marking, np.uint8(255), np.uint8(0))

        if self._morph_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)

        if self._use_blackhat_dark_filter:
            mask = self._suppress_wide_dark_runs(mask)

        if self._min_component_area > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                keep = np.zeros(num_labels, dtype=bool)
                keep[1:] = areas >= self._min_component_area
                mask = np.where(keep[labels], np.uint8(255), np.uint8(0))

        return mask

    @staticmethod
    def _suppress_wide_dark_runs(mask: np.ndarray) -> np.ndarray:
        """Remove broad dark blobs (wide AND tall > 45px) while preserving thin lines.

        Thin vertical borders (narrow horizontally) and thin horizontal/curved
        markings (narrow vertically) are both preserved; only large 2D dark
        regions such as off-board floors or furniture are suppressed.
        """
        foreground = mask > 0
        height, width = foreground.shape
        x_coords = np.broadcast_to(
            np.arange(width, dtype=np.int32), (height, width)
        )
        h_starts = foreground & ~np.pad(
            foreground[:, :-1], ((0, 0), (1, 0)), constant_values=False
        )
        h_ends = foreground & ~np.pad(
            foreground[:, 1:], ((0, 0), (0, 1)), constant_values=False
        )
        start_x = np.maximum.accumulate(
            np.where(h_starts, x_coords, -1), axis=1
        )
        end_x = np.minimum.accumulate(
            np.where(h_ends, x_coords, width)[:, ::-1], axis=1
        )[:, ::-1]
        horiz_run = end_x - start_x + 1

        y_coords = np.broadcast_to(
            np.arange(height, dtype=np.int32)[:, None], (height, width)
        )
        v_starts = foreground & ~np.pad(
            foreground[:-1, :], ((1, 0), (0, 0)), constant_values=False
        )
        v_ends = foreground & ~np.pad(
            foreground[1:, :], ((0, 1), (0, 0)), constant_values=False
        )
        start_y = np.maximum.accumulate(
            np.where(v_starts, y_coords, -1), axis=0
        )
        end_y = np.minimum.accumulate(
            np.where(v_ends, y_coords, height)[::-1, :], axis=0
        )[::-1, :]
        vert_run = end_y - start_y + 1

        is_thin_line = (horiz_run <= 45) | (vert_run <= 45)
        return np.where(foreground & is_thin_line, np.uint8(255), np.uint8(0))

    def preprocess(self, frame: FramePacket) -> np.ndarray:
        """Optionally undistort, warp to BEV, and return the binary lane-marking mask."""
        if not isinstance(frame, FramePacket):
            raise InvalidFrameError(
                f"frame must be a FramePacket, got {type(frame).__name__}."
            )
        img = frame.image
        if self._camera_matrix is not None and self._dist_coeffs is not None:
            img = cv2.undistort(img, self._camera_matrix, self._dist_coeffs)
        if (
            self._track_mode == "dark_on_light"
            and self._use_blackhat_dark_filter
        ):
            y0 = self._roi_min_y if self._roi_min_y < img.shape[0] - 32 else 0
            if y0 > 0:
                mask = np.zeros(img.shape[:2], dtype=np.uint8)
                mask[y0:, :] = self.extract_mask(img[y0:, :])
            else:
                mask = self.extract_mask(img)
            return cv2.warpPerspective(
                mask,
                self._transformer.matrix,
                self._transformer.bev_size,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        border_val = (255, 255, 255) if self._track_mode == "dark_on_light" else (0, 0, 0)
        bev_bgr = self._transformer.warp_to_bev(img, border_value=border_val)
        return self.extract_mask(bev_bgr)

    def warp_surface_to_bev(self, frame: FramePacket) -> tuple[np.ndarray, np.ndarray]:
        """Warp the frame grayscale intensity to BEV along with a valid-FOV mask.

        Returns:
            Tuple ``(bev_gray, valid_mask)`` where ``bev_gray`` is ``uint8`` in
            BEV dimensions and ``valid_mask`` is a boolean array marking pixels
            inside the warped camera field of view (excluding out-of-FOV padding).

        Raises:
            InvalidFrameError: If ``frame`` is not a ``FramePacket``.
        """
        if not isinstance(frame, FramePacket):
            raise InvalidFrameError(
                f"frame must be a FramePacket, got {type(frame).__name__}."
            )
        img = frame.image
        if self._camera_matrix is not None and self._dist_coeffs is not None:
            img = cv2.undistort(img, self._camera_matrix, self._dist_coeffs)
        # Use HSV Value (max(B, G, R)) instead of BGR2GRAY so pink/red mats stay bright
        # while neutral dark-grey off-board floors remain below the dark-floor threshold.
        surface_v = np.max(img, axis=2)
        bev_gray = cv2.warpPerspective(
            surface_v,
            self._transformer.matrix,
            self._transformer.bev_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        shape_key = (int(surface_v.shape[0]), int(surface_v.shape[1]))
        valid_mask = self._valid_bev_mask_cache.get(shape_key)
        if valid_mask is None:
            ones = np.full(shape_key, 255, dtype=np.uint8)
            warped_ones = cv2.warpPerspective(
                ones,
                self._transformer.matrix,
                self._transformer.bev_size,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            valid_mask = warped_ones > 0
            self._valid_bev_mask_cache[shape_key] = valid_mask
        return (bev_gray, valid_mask)

    def warp_bev_bgr(self, frame: FramePacket) -> tuple[np.ndarray, np.ndarray]:
        """Warp the BGR frame once to BEV along with the cached in-FOV valid mask.

        Avoids redundant perspective warps when both V-channel brightness and
        CIE Lab color are needed in the same frame.

        Raises:
            InvalidFrameError: If ``frame`` is not a ``FramePacket``.
        """
        if not isinstance(frame, FramePacket):
            raise InvalidFrameError(
                f"frame must be a FramePacket, got {type(frame).__name__}."
            )
        img = frame.image
        if self._camera_matrix is not None and self._dist_coeffs is not None:
            img = cv2.undistort(img, self._camera_matrix, self._dist_coeffs)
        bev_bgr = self._transformer.warp_to_bev(img, border_value=(0, 0, 0))
        shape_key = (int(img.shape[0]), int(img.shape[1]))
        valid_mask = self._valid_bev_mask_cache.get(shape_key)
        if valid_mask is None:
            ones = np.full(shape_key, 255, dtype=np.uint8)
            warped_ones = cv2.warpPerspective(
                ones,
                self._transformer.matrix,
                self._transformer.bev_size,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            valid_mask = warped_ones > 0
            self._valid_bev_mask_cache[shape_key] = valid_mask
        return (bev_bgr, valid_mask)

    def warp_lab_to_bev(self, frame: FramePacket) -> tuple[np.ndarray, np.ndarray]:
        """Warp the frame to BEV and convert to CIE Lab along with a valid-FOV mask."""
        bev_bgr, valid_mask = self.warp_bev_bgr(frame)
        bev_lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2Lab)
        return (bev_lab, valid_mask)
