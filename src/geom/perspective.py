"""Perspective transformation between FPV camera view and Bird's-Eye View (BEV)."""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from src.core.exceptions import ConfigurationError, InvalidFrameError


def _validate_quad_points(points: np.ndarray, name: str) -> np.ndarray:
    """Validate a (4, 2) finite float32 quadrilateral with non-collinear vertices."""
    if not isinstance(points, np.ndarray):
        raise ConfigurationError(
            f"{name} must be a numpy.ndarray, got {type(points).__name__}."
        )
    if points.shape != (4, 2):
        raise ConfigurationError(f"{name} must have shape (4, 2), got {points.shape}.")
    arr = np.asarray(points, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ConfigurationError(f"{name} must contain only finite coordinates.")

    for i, j, k in combinations(range(4), 3):
        p1, p2, p3 = arr[i], arr[j], arr[k]
        twice_area = abs(
            float((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0]))
        )
        if twice_area <= 1e-4:
            raise ConfigurationError(
                f"{name} contains collinear or duplicate points at indices ({i}, {j}, {k})."
            )
    return arr


def _validate_size(size: tuple[int, int], name: str) -> tuple[int, int]:
    """Validate a positive (width, height) integer image size."""
    if len(size) != 2:
        raise ConfigurationError(f"{name} must be a (width, height) pair.")
    width, height = size
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ConfigurationError(
            f"{name} dimensions must be positive integers, got {size}."
        )
    return (width, height)


def _validate_warp_image(image: np.ndarray, name: str = "image") -> np.ndarray:
    """Validate that an image array is non-empty and 2D or 3D."""
    if not isinstance(image, np.ndarray):
        raise InvalidFrameError(
            f"{name} must be a numpy.ndarray, got {type(image).__name__}."
        )
    if image.ndim not in (2, 3) or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise InvalidFrameError(
            f"{name} must be a non-empty 2D or 3D image, got shape {image.shape}."
        )
    return image


class PerspectiveTransformer:
    """Bidirectional homography transformer between FPV image space and BEV space.

    Encapsulates forward (FPV -> BEV) and inverse (BEV -> FPV) perspective
    matrices for image warping and vectorized 2D point projection.
    """

    def __init__(
        self,
        src_points: np.ndarray,
        dst_points: np.ndarray,
        bev_size: tuple[int, int],
    ) -> None:
        """Initialize the perspective transformer from four point correspondences.

        Args:
            src_points: ``(4, 2)`` FPV source trapezoid corners ``(x, y)``.
            dst_points: ``(4, 2)`` BEV destination rectangle corners ``(x, y)``.
            bev_size: Target BEV image dimensions ``(width, height)`` in pixels.

        Raises:
            ConfigurationError: If points are malformed/collinear, size is invalid,
                or the resulting homography matrix is singular.
        """
        src = _validate_quad_points(src_points, "src_points")
        dst = _validate_quad_points(dst_points, "dst_points")
        self._bev_size = _validate_size(bev_size, "bev_size")
        self._src_points = src.copy()
        self._dst_points = dst.copy()

        matrix = cv2.getPerspectiveTransform(src, dst)
        inv_matrix = cv2.getPerspectiveTransform(dst, src)

        if (
            not np.all(np.isfinite(matrix))
            or not np.all(np.isfinite(inv_matrix))
            or abs(float(np.linalg.det(matrix))) <= 1e-12
            or abs(float(np.linalg.det(inv_matrix))) <= 1e-12
        ):
            raise ConfigurationError("Computed perspective transform matrix is singular.")

        self._matrix = matrix.astype(np.float64)
        self._inv_matrix = inv_matrix.astype(np.float64)

    @classmethod
    def from_normalized(
        cls,
        frame_width: int,
        frame_height: int,
        src_norm: np.ndarray | None = None,
        dst_margin_ratio: float = 0.2,
        bev_size: tuple[int, int] | None = None,
    ) -> PerspectiveTransformer:
        """Build a transformer from normalized ``[0, 1]`` FPV trapezoid coordinates.

        Args:
            frame_width: FPV frame width in pixels.
            frame_height: FPV frame height in pixels.
            src_norm: Optional ``(4, 2)`` normalized corners in order
                ``[bottom-left, bottom-right, top-right, top-left]``.
            dst_margin_ratio: Horizontal margin ratio ``[0.0, 0.45]`` in BEV space.
            bev_size: Optional BEV ``(width, height)``; defaults to ``(frame_width, frame_height)``.
        """
        fw, fh = _validate_size((frame_width, frame_height), "frame_size")
        if not (0.0 <= dst_margin_ratio < 0.45):
            raise ConfigurationError(
                f"dst_margin_ratio must be in [0.0, 0.45), got {dst_margin_ratio}."
            )

        if src_norm is None:
            norm_pts = np.array(
                [
                    [0.10, 0.95],
                    [0.90, 0.95],
                    [0.68, 0.55],
                    [0.32, 0.55],
                ],
                dtype=np.float32,
            )
        else:
            norm_pts = _validate_quad_points(src_norm, "src_norm")

        target_bev = _validate_size(
            bev_size if bev_size is not None else (fw, fh), "bev_size"
        )
        bw, bh = target_bev
        src_px = norm_pts * np.array([[float(fw), float(fh)]], dtype=np.float32)
        left_x = float(bw) * dst_margin_ratio
        right_x = float(bw) * (1.0 - dst_margin_ratio)
        dst_px = np.array(
            [
                [left_x, float(bh - 1)],
                [right_x, float(bh - 1)],
                [right_x, 0.0],
                [left_x, 0.0],
            ],
            dtype=np.float32,
        )
        return cls(src_points=src_px, dst_points=dst_px, bev_size=target_bev)

    @property
    def bev_size(self) -> tuple[int, int]:
        """BEV image dimensions ``(width, height)``."""
        return self._bev_size

    @property
    def matrix(self) -> np.ndarray:
        """Copy of the 3x3 FPV-to-BEV homography matrix."""
        return self._matrix.copy()

    @property
    def inverse_matrix(self) -> np.ndarray:
        """Copy of the 3x3 BEV-to-FPV homography matrix."""
        return self._inv_matrix.copy()

    def warp_to_bev(
        self,
        image: np.ndarray,
        *,
        border_value: tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        """Project an FPV image into Bird's-Eye View space."""
        img = _validate_warp_image(image, "image")
        return cv2.warpPerspective(
            img,
            self._matrix,
            self._bev_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

    def warp_to_fpv(
        self, bev_image: np.ndarray, output_size: tuple[int, int]
    ) -> np.ndarray:
        """Project a BEV image back into FPV image coordinates."""
        img = _validate_warp_image(bev_image, "bev_image")
        out_size = _validate_size(output_size, "output_size")
        return cv2.warpPerspective(
            img, self._inv_matrix, out_size, flags=cv2.INTER_LINEAR
        )

    def points_to_bev(self, points: np.ndarray) -> np.ndarray:
        """Vectorized projection of ``(N, 2)`` FPV points to BEV coordinates."""
        return self._transform_points(points, self._matrix, "points")

    def points_to_fpv(self, points: np.ndarray) -> np.ndarray:
        """Vectorized projection of ``(N, 2)`` BEV points back to FPV coordinates."""
        return self._transform_points(points, self._inv_matrix, "points")

    @staticmethod
    def _transform_points(
        points: np.ndarray, matrix: np.ndarray, name: str
    ) -> np.ndarray:
        if not isinstance(points, np.ndarray):
            raise ConfigurationError(
                f"{name} must be a numpy.ndarray, got {type(points).__name__}."
            )
        if points.ndim != 2 or points.shape[1] != 2:
            raise ConfigurationError(
                f"{name} must have shape (N, 2), got {points.shape}."
            )
        if points.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts = np.asarray(points, dtype=np.float64)
        if not np.all(np.isfinite(pts)):
            raise ConfigurationError(f"{name} must contain only finite coordinates.")
        reshaped = pts.astype(np.float32).reshape(1, -1, 2)
        projected = cv2.perspectiveTransform(reshaped, matrix)
        return projected.reshape(-1, 2).astype(np.float64)
