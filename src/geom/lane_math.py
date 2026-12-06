"""Vectorized polynomial fitting, lateral offset, heading error, and curvature math."""

from __future__ import annotations

import math

import numpy as np

from src.core.exceptions import ConfigurationError, LaneDetectionError
from src.core.models import LaneGeometry


def _validate_coeffs(coeffs: np.ndarray) -> np.ndarray:
    """Validate 1D finite polynomial coefficients of length >= 2."""
    if not isinstance(coeffs, np.ndarray):
        raise LaneDetectionError(
            f"coeffs must be a numpy.ndarray, got {type(coeffs).__name__}."
        )
    if coeffs.ndim != 1 or coeffs.shape[0] < 2:
        raise LaneDetectionError(
            f"coeffs must be 1D with length >= 2, got shape {coeffs.shape}."
        )
    arr = np.asarray(coeffs, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise LaneDetectionError("coeffs must contain only finite values.")
    return arr


class LaneMath:
    """Vectorized geometry utilities for fitting and evaluating lane centerlines.

    All polynomials use the convention ``x = f(y)`` so near-vertical lanes in
    image or BEV coordinates remain single-valued and numerically well-conditioned.
    Positive ``lateral_offset`` and ``heading_error_rad`` indicate that the lane
    lies or turns to the right of the vehicle forward axis (matching ``wheel > 50``).
    """

    def __init__(
        self,
        degree: int = 2,
        lookahead_ratio: float = 0.75,
        half_lane_width_px: float | None = None,
        num_samples: int = 30,
    ) -> None:
        """Configure default polynomial fitting and evaluation parameters.

        Args:
            degree: Polynomial degree (``>= 1``, typically ``2``).
            lookahead_ratio: Vertical evaluation ratio in ``(0.0, 1.0]`` from top
                (``0.0``) to bottom (``1.0``) of the frame.
            half_lane_width_px: Optional normalization half-width in pixels. If None,
                uses ``image_width / 2.0``.
            num_samples: Number of centerline sample points when sampling a polynomial.
        """
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
            raise ConfigurationError(f"degree must be an integer >= 1, got {degree}.")
        if not math.isfinite(lookahead_ratio) or not (0.0 < lookahead_ratio <= 1.0):
            raise ConfigurationError(
                f"lookahead_ratio must be in (0.0, 1.0], got {lookahead_ratio}."
            )
        if half_lane_width_px is not None and (
            not math.isfinite(half_lane_width_px) or half_lane_width_px <= 0.0
        ):
            raise ConfigurationError(
                f"half_lane_width_px must be > 0, got {half_lane_width_px}."
            )
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples < 2
        ):
            raise ConfigurationError(
                f"num_samples must be an integer >= 2, got {num_samples}."
            )

        self.degree = degree
        self.lookahead_ratio = float(lookahead_ratio)
        self.half_lane_width_px = (
            float(half_lane_width_px) if half_lane_width_px is not None else None
        )
        self.num_samples = num_samples

    @staticmethod
    def fit_polynomial(points: np.ndarray, degree: int = 2) -> np.ndarray:
        """Fit ``x = f(y)`` polynomial coefficients to ``(N, 2)`` ``(x, y)`` points.

        Raises:
            LaneDetectionError: If points are insufficient, non-finite, or degenerate in ``y``.
        """
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
            raise ConfigurationError(f"degree must be an integer >= 1, got {degree}.")
        if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 2:
            raise LaneDetectionError("points must be a numpy.ndarray of shape (N, 2).")
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[0] < degree + 1:
            raise LaneDetectionError(
                f"Need at least {degree + 1} points for degree {degree} fit, got {pts.shape[0]}."
            )
        if not np.all(np.isfinite(pts)):
            raise LaneDetectionError("points must contain only finite values.")

        x = pts[:, 0]
        y = pts[:, 1]
        if float(np.ptp(y)) <= 1e-6:
            raise LaneDetectionError(
                "Cannot fit x(y) polynomial when all points share the same y coordinate."
            )

        coeffs = np.polyfit(y, x, deg=degree).astype(np.float64)
        if not np.all(np.isfinite(coeffs)):
            raise LaneDetectionError("Polynomial fit produced non-finite coefficients.")
        return coeffs

    @staticmethod
    def evaluate_x(coeffs: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of ``x = poly(y)`` across ``y_coords``."""
        validated = _validate_coeffs(coeffs)
        if not isinstance(y_coords, np.ndarray):
            raise LaneDetectionError("y_coords must be a numpy.ndarray.")
        ys = np.asarray(y_coords, dtype=np.float64)
        if ys.size > 0 and not np.all(np.isfinite(ys)):
            raise LaneDetectionError("y_coords must contain only finite values.")
        return np.polyval(validated, ys).astype(np.float64)

    @staticmethod
    def sample_centerline(
        coeffs: np.ndarray,
        y_start: float,
        y_end: float,
        num_points: int = 30,
    ) -> np.ndarray:
        """Sample ``(num_points, 2)`` ``(x, y)`` centerline coordinates along ``[y_start, y_end]``."""
        if num_points < 2:
            raise ConfigurationError(f"num_points must be >= 2, got {num_points}.")
        if not (math.isfinite(y_start) and math.isfinite(y_end)):
            raise LaneDetectionError("y_start and y_end must be finite.")
        ys = np.linspace(float(y_start), float(y_end), num_points, dtype=np.float64)
        xs = LaneMath.evaluate_x(coeffs, ys)
        return np.column_stack((xs, ys))

    @staticmethod
    def compute_lateral_offset(
        coeffs: np.ndarray,
        eval_y: float,
        image_width: float,
        half_lane_width_px: float | None = None,
    ) -> float:
        """Compute normalized lateral offset in ``[-1.0, 1.0]`` at row ``eval_y``.

        Positive values indicate the lane center is to the right of image center
        (vehicle should steer right, i.e., ``wheel > 50%``).
        """
        validated = _validate_coeffs(coeffs)
        if not math.isfinite(eval_y):
            raise LaneDetectionError(f"eval_y must be finite, got {eval_y}.")
        if not math.isfinite(image_width) or image_width <= 0.0:
            raise ConfigurationError(f"image_width must be > 0, got {image_width}.")
        if half_lane_width_px is not None and (
            not math.isfinite(half_lane_width_px) or half_lane_width_px <= 0.0
        ):
            raise ConfigurationError(
                f"half_lane_width_px must be > 0, got {half_lane_width_px}."
            )

        x_lane = float(np.polyval(validated, float(eval_y)))
        x_center = float(image_width) / 2.0
        scale = float(half_lane_width_px) if half_lane_width_px is not None else x_center
        return float(np.clip((x_lane - x_center) / scale, -1.0, 1.0))

    @staticmethod
    def compute_heading_error(coeffs: np.ndarray, eval_y: float) -> float:
        """Compute signed heading angle error in radians at row ``eval_y``.

        Because image ``y`` increases downward while forward motion decreases ``y``,
        a lane angling rightward ahead has ``dx/dy < 0`` and yields a positive
        heading error ``-atan(dx/dy) > 0``.
        """
        validated = _validate_coeffs(coeffs)
        if not math.isfinite(eval_y):
            raise LaneDetectionError(f"eval_y must be finite, got {eval_y}.")
        d_coeffs = np.polyder(validated, 1)
        dx_dy = float(np.polyval(d_coeffs, float(eval_y)))
        return float(-math.atan(dx_dy))

    @staticmethod
    def compute_curvature(coeffs: np.ndarray, eval_y: float) -> float:
        """Compute signed lane curvature at row ``eval_y``.

        Positive curvature indicates bending to the right in the forward direction.
        """
        validated = _validate_coeffs(coeffs)
        if not math.isfinite(eval_y):
            raise LaneDetectionError(f"eval_y must be finite, got {eval_y}.")
        d1 = np.polyder(validated, 1)
        d2 = np.polyder(validated, 2)
        dx_dy = float(np.polyval(d1, float(eval_y)))
        d2x_dy2 = float(np.polyval(d2, float(eval_y))) if d2.size > 0 else 0.0
        denom = (1.0 + dx_dy * dx_dy) ** 1.5
        return float(-d2x_dy2 / denom)

    @staticmethod
    def merge_lane_lines(
        left_coeffs: np.ndarray | None,
        right_coeffs: np.ndarray | None,
        y_coords: np.ndarray,
        lane_width_px: float,
    ) -> tuple[np.ndarray, bool]:
        """Compute ``(N, 2)`` centerline points from left/right lane polynomials.

        Falls back to extrapolating from a single boundary using ``lane_width_px``
        when only one lane edge is available.

        Returns:
            Tuple ``(centerline_points, is_extrapolated)``.
        """
        if not math.isfinite(lane_width_px) or lane_width_px <= 0.0:
            raise ConfigurationError(
                f"lane_width_px must be > 0, got {lane_width_px}."
            )
        if not isinstance(y_coords, np.ndarray) or y_coords.ndim != 1 or y_coords.size == 0:
            raise LaneDetectionError("y_coords must be a non-empty 1D numpy.ndarray.")

        ys = np.asarray(y_coords, dtype=np.float64)
        if left_coeffs is not None and right_coeffs is not None:
            x_left = LaneMath.evaluate_x(left_coeffs, ys)
            x_right = LaneMath.evaluate_x(right_coeffs, ys)
            x_center = 0.5 * (x_left + x_right)
            return np.column_stack((x_center, ys)), False
        if left_coeffs is not None:
            x_left = LaneMath.evaluate_x(left_coeffs, ys)
            x_center = x_left + 0.5 * float(lane_width_px)
            return np.column_stack((x_center, ys)), True
        if right_coeffs is not None:
            x_right = LaneMath.evaluate_x(right_coeffs, ys)
            x_center = x_right - 0.5 * float(lane_width_px)
            return np.column_stack((x_center, ys)), True
        raise LaneDetectionError(
            "At least one of left_coeffs or right_coeffs must be provided."
        )

    def analyze_centerline(
        self,
        centerline_points: np.ndarray,
        image_width: int,
        image_height: int,
        *,
        confidence: float = 1.0,
        left_points: np.ndarray | None = None,
        right_points: np.ndarray | None = None,
        is_extrapolated: bool = False,
    ) -> LaneGeometry:
        """Fit a polynomial to centerline points and construct a validated ``LaneGeometry``."""
        if image_width <= 0 or image_height <= 0:
            raise ConfigurationError(
                f"image_width and image_height must be positive, got {(image_width, image_height)}."
            )
        coeffs = self.fit_polynomial(centerline_points, degree=self.degree)
        eval_y = float(image_height - 1) * self.lookahead_ratio
        lateral = self.compute_lateral_offset(
            coeffs, eval_y, float(image_width), self.half_lane_width_px
        )
        heading = self.compute_heading_error(coeffs, eval_y)
        curvature = self.compute_curvature(coeffs, eval_y)

        y_min = float(np.min(centerline_points[:, 1]))
        y_max = float(np.max(centerline_points[:, 1]))
        sampled = self.sample_centerline(coeffs, y_max, y_min, num_points=self.num_samples)

        return LaneGeometry(
            centerline_points=sampled,
            poly_coeffs=coeffs,
            lateral_offset=lateral,
            heading_error_rad=heading,
            confidence=confidence,
            left_points=left_points,
            right_points=right_points,
            curvature_rad_inv=curvature,
            is_extrapolated=is_extrapolated,
        )
