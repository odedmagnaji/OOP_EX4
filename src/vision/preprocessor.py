"""Vectorized FPV-to-BEV image preprocessing and lane-marking segmentation."""

from __future__ import annotations

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError, InvalidFrameError
from src.core.models import FramePacket
from src.geom.perspective import PerspectiveTransformer


def _validate_uint8_threshold(value: int, name: str, *, max_val: int = 255) -> int:
    """Validate an integer threshold in ``[0, max_val]``."""
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= max_val):
        raise ConfigurationError(
            f"{name} must be an integer in [0, {max_val}], got {value}."
        )
    return value


class LaneImagePreprocessor:
    """Vectorized color-space and brightness preprocessor for lane-marking extraction.

    Transforms an incoming FPV ``FramePacket`` into Bird's-Eye View (BEV) via a
    ``PerspectiveTransformer`` and produces a clean binary ``uint8`` mask
    highlighting white dashed centerlines and bright/yellow lane boundaries.
    """

    def __init__(
        self,
        transformer: PerspectiveTransformer,
        *,
        white_l_min: int = 180,
        white_s_max: int = 90,
        white_v_min: int = 180,
        brightness_min: int = 190,
        yellow_h_min: int = 15,
        yellow_h_max: int = 38,
        yellow_s_min: int = 80,
        yellow_v_min: int = 120,
        morph_kernel_size: int = 3,
    ) -> None:
        """Initialize the preprocessor with a perspective transformer and thresholds.

        Args:
            transformer: Configured ``PerspectiveTransformer`` for FPV-to-BEV warping.
            white_l_min: Minimum HLS lightness for white lane markings ``[0, 255]``.
            white_s_max: Maximum HSV saturation for white lane markings ``[0, 255]``.
            white_v_min: Minimum HSV value for white lane markings ``[0, 255]``.
            brightness_min: Minimum grayscale brightness threshold ``[0, 255]``.
            yellow_h_min: Minimum OpenCV HSV hue for yellow markings ``[0, 179]``.
            yellow_h_max: Maximum OpenCV HSV hue for yellow markings ``[0, 179]``.
            yellow_s_min: Minimum HSV saturation for yellow markings ``[0, 255]``.
            yellow_v_min: Minimum HSV value for yellow markings ``[0, 255]``.
            morph_kernel_size: Odd kernel size (``>= 1``) for morphological cleanup;
                ``1`` disables morphological filtering.
        """
        if not isinstance(transformer, PerspectiveTransformer):
            raise ConfigurationError(
                "transformer must be an instance of PerspectiveTransformer."
            )
        self._transformer = transformer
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

    @property
    def transformer(self) -> PerspectiveTransformer:
        """Return the ``PerspectiveTransformer`` used for BEV projection."""
        return self._transformer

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

    def preprocess(self, frame: FramePacket) -> np.ndarray:
        """Warp ``frame.image`` into BEV space and return its binary lane-marking mask.

        Raises:
            InvalidFrameError: If ``frame`` is not a ``FramePacket``.
        """
        if not isinstance(frame, FramePacket):
            raise InvalidFrameError(
                f"frame must be a FramePacket, got {type(frame).__name__}."
            )
        bev_bgr = self._transformer.warp_to_bev(frame.image)
        return self.extract_mask(bev_bgr)
