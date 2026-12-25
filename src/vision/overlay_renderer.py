"""FPV diagnostic overlay renderer projecting BEV centerline and HUD telemetry."""

from __future__ import annotations

import cv2
import numpy as np

from src.core.exceptions import (
    ConfigurationError,
    InvalidControlCommandError,
    InvalidFrameError,
)
from src.core.interfaces import FrameRenderer
from src.core.models import ControlCommand, FramePacket, LaneGeometry
from src.geom.perspective import PerspectiveTransformer


class FPVOverlayRenderer(FrameRenderer):
    """Renders detected BEV lane centerline in FPV perspective plus HUD telemetry.

    Projects the BEV centerline back into FPV camera coordinates in bold yellow
    (``(0, 255, 255)`` BGR) and overlays ``Wheel: XX%`` and ``Speed: YY%``
    without mutating the input ``FramePacket`` image in-place.
    """

    YELLOW_BGR: tuple[int, int, int] = (0, 255, 255)

    def __init__(
        self,
        transformer: PerspectiveTransformer,
        *,
        centerline_color: tuple[int, int, int] = YELLOW_BGR,
        centerline_thickness: int = 4,
        show_corridor_overlay: bool = False,
    ) -> None:
        """Initialize the overlay renderer.

        Args:
            transformer: Configured ``PerspectiveTransformer`` for BEV-to-FPV projection.
            centerline_color: BGR color tuple for the projected centerline.
            centerline_thickness: Line thickness in pixels (``>= 1``).
        """
        if not isinstance(transformer, PerspectiveTransformer):
            raise ConfigurationError(
                "transformer must be an instance of PerspectiveTransformer."
            )
        if len(centerline_color) != 3 or any(
            isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 255)
            for c in centerline_color
        ):
            raise ConfigurationError(
                f"centerline_color must be a 3-tuple of ints in [0, 255], got {centerline_color}."
            )
        if (
            isinstance(centerline_thickness, bool)
            or not isinstance(centerline_thickness, int)
            or centerline_thickness < 1
        ):
            raise ConfigurationError(
                f"centerline_thickness must be an integer >= 1, got {centerline_thickness}."
            )
        self._transformer = transformer
        self._centerline_color = centerline_color
        self._centerline_thickness = centerline_thickness
        self._show_corridor_overlay = bool(show_corridor_overlay)
        self._live_loop_ms: float | None = None
        self._live_age_ms: float | None = None
        self._live_fps: float | None = None
        self._live_calibrated: bool = False
        self._live_drive_elapsed_sec: float | None = None
        self._live_drive_limit_sec: float | None = None

    def set_live_metrics(
        self,
        *,
        loop_ms: float | None = None,
        age_ms: float | None = None,
        fps: float | None = None,
        calibrated: bool = False,
        drive_elapsed_sec: float | None = None,
        drive_limit_sec: float | None = None,
    ) -> None:
        """Update optional live timing, calibration, and race-timer metrics rendered on the HUD."""
        self._live_loop_ms = float(loop_ms) if loop_ms is not None else None
        self._live_age_ms = float(age_ms) if age_ms is not None else None
        self._live_fps = float(fps) if fps is not None else None
        self._live_calibrated = bool(calibrated)
        self._live_drive_elapsed_sec = (
            float(drive_elapsed_sec) if drive_elapsed_sec is not None else None
        )
        self._live_drive_limit_sec = (
            float(drive_limit_sec) if drive_limit_sec is not None else None
        )

    def render(
        self,
        frame: FramePacket,
        lane: LaneGeometry | None,
        command: ControlCommand,
    ) -> np.ndarray:
        """Return a new BGR ``uint8`` image with yellow centerline and Wheel/Speed HUD."""
        if not isinstance(frame, FramePacket):
            raise InvalidFrameError(
                f"frame must be a FramePacket, got {type(frame).__name__}."
            )
        if not isinstance(command, ControlCommand):
            raise InvalidControlCommandError(
                f"command must be a ControlCommand, got {type(command).__name__}."
            )

        canvas = frame.image.copy()

        if (
            lane is not None
            and lane.confidence > 0.0
            and lane.centerline_points.shape[0] >= 2
        ):
            if self._show_corridor_overlay:
                for edge_pts in (lane.left_points, lane.right_points):
                    if edge_pts is not None and edge_pts.shape[0] >= 2:
                        fpv_edge = self._transformer.points_to_fpv(edge_pts)
                        edge_poly = np.round(fpv_edge).astype(np.int32).reshape(-1, 1, 2)
                        cv2.polylines(
                            canvas,
                            [edge_poly],
                            isClosed=False,
                            color=(0, 210, 80),
                            thickness=2,
                            lineType=cv2.LINE_AA,
                        )
            fpv_pts = self._transformer.points_to_fpv(lane.centerline_points)
            poly_pts = np.round(fpv_pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                canvas,
                [poly_pts],
                isClosed=False,
                color=self._centerline_color,
                thickness=self._centerline_thickness,
                lineType=cv2.LINE_AA,
            )
            if self._show_corridor_overlay and poly_pts.shape[0] >= 1:
                tip = tuple(int(v) for v in poly_pts[-1, 0])
                cv2.circle(canvas, tip, 7, (0, 255, 128), thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, tip, 7, (0, 80, 0), thickness=2, lineType=cv2.LINE_AA)

        self._draw_hud(
            canvas,
            lane,
            command,
            loop_ms=self._live_loop_ms,
            age_ms=self._live_age_ms,
            fps=self._live_fps,
            calibrated=self._live_calibrated,
            drive_elapsed_sec=self._live_drive_elapsed_sec,
            drive_limit_sec=self._live_drive_limit_sec,
        )
        return canvas

    @staticmethod
    def _draw_hud(
        canvas: np.ndarray,
        lane: LaneGeometry | None,
        command: ControlCommand,
        *,
        loop_ms: float | None = None,
        age_ms: float | None = None,
        fps: float | None = None,
        calibrated: bool = False,
        drive_elapsed_sec: float | None = None,
        drive_limit_sec: float | None = None,
    ) -> None:
        """Draw a legible top-left telemetry HUD with Wheel, Speed, and optional timing."""
        wheel_text = f"Wheel: {command.wheel:.1f}%"
        speed_text = (
            f"Speed: REV {abs(command.speed):.1f}%"
            if command.is_reverse
            else f"Speed: {command.speed:.1f}%"
        )
        lines = [wheel_text, speed_text]
        if lane is not None:
            lines.append(
                f"Conf: {lane.confidence:.2f}  Offset: {lane.lateral_offset:+.2f}"
            )
        if fps is not None or loop_ms is not None or age_ms is not None or calibrated:
            parts: list[str] = []
            if fps is not None:
                parts.append(f"FPS:{fps:.1f}")
            if loop_ms is not None:
                parts.append(f"Loop:{loop_ms:.1f}ms")
            if age_ms is not None:
                parts.append(f"Age:{age_ms:.0f}ms")
            if calibrated:
                parts.append("Calibrated")
            lines.append(" ".join(parts))
        if drive_elapsed_sec is not None and drive_limit_sec is not None:
            remaining = max(0.0, drive_limit_sec - drive_elapsed_sec)
            lines.append(f"Time: {drive_elapsed_sec:04.1f}s / {drive_limit_sec:.0f}s (T-{remaining:04.1f}s)")

        box_w = min(canvas.shape[1] - 8, 360 if calibrated else (285 if len(lines) >= 4 else 250))
        box_h = min(canvas.shape[0] - 8, 16 + 22 * len(lines))
        if box_w > 20 and box_h > 20:
            roi = canvas[6 : 6 + box_h, 6 : 6 + box_w]
            backdrop = np.zeros_like(roi)
            cv2.addWeighted(roi, 0.45, backdrop, 0.55, 0.0, dst=roi)
            cv2.rectangle(
                canvas,
                (6, 6),
                (6 + box_w, 6 + box_h),
                (0, 165, 255) if command.is_reverse else (0, 255, 255),
                thickness=1,
            )

        for idx, text in enumerate(lines):
            y_pos = 26 + idx * 22
            if y_pos < canvas.shape[0] - 4:
                if idx == 1 and command.is_reverse:
                    color = (0, 165, 255)
                elif idx < 2:
                    color = (0, 255, 0)
                else:
                    color = (235, 235, 235)
                cv2.putText(
                    canvas,
                    text,
                    (14, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    thickness=2 if idx < 2 else 1,
                    lineType=cv2.LINE_AA,
                )
