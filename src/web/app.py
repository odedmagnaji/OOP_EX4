"""FastAPI web server for live MJPEG streaming, tuning, and RC car control."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel

from src.core.exceptions import ConfigurationError, MediaIOError, RCControlError
from src.web.models import (
    ControllerName,
    DEFAULT_CAR_IP,
    DEFAULT_CONTROL_PORT,
    DEFAULT_MAX_THROTTLE,
    DEFAULT_MEDIUM_CRUISE_SPEED,
    DEFAULT_PRE_CORNER_BRAKE_FRAMES,
    DEFAULT_RTSP_URL,
    DEFAULT_SPEED_PROFILE_ENABLED,
    DEFAULT_STRAIGHT_BOOST_SPEED,
    DEFAULT_THROTTLE_MIN_FORWARD,
    DEFAULT_TRIM,
    RunMode,
    SessionConfig,
    TrackName,
)
from src.web.pipeline_adapters import encode_jpeg
from src.web.session_manager import PipelineManager

_STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
_INDEX_HTML_PATH: Path = _STATIC_DIR / "index.html"


class StartRequest(BaseModel):
    """JSON payload for ``POST /api/start``."""

    mode: RunMode = "sim"
    track: TrackName = "lab_pink"
    video_path: str = ""
    controller: ControllerName = "pid"
    max_throttle: int = DEFAULT_MAX_THROTTLE
    throttle_min_forward: int = DEFAULT_THROTTLE_MIN_FORWARD
    trim: int = DEFAULT_TRIM
    record: bool = False
    reverse_recovery: bool = True
    car_ip: str = DEFAULT_CAR_IP
    control_port: int = DEFAULT_CONTROL_PORT
    rtsp_url: str = DEFAULT_RTSP_URL
    pace_realtime: bool = True
    start_in_preview: bool = False
    speed_profile_enabled: bool = DEFAULT_SPEED_PROFILE_ENABLED
    straight_boost_speed: int = DEFAULT_STRAIGHT_BOOST_SPEED
    medium_cruise_speed: int = DEFAULT_MEDIUM_CRUISE_SPEED
    pre_corner_brake_frames: int = DEFAULT_PRE_CORNER_BRAKE_FRAMES


class ConfigUpdateRequest(BaseModel):
    """JSON payload for ``POST /api/config``."""

    controller: ControllerName | None = None
    max_throttle: int | None = None
    throttle_min_forward: int | None = None
    trim: int | None = None
    record: bool | None = None
    reverse_recovery: bool | None = None
    speed_profile_enabled: bool | None = None
    straight_boost_speed: int | None = None
    medium_cruise_speed: int | None = None
    pre_corner_brake_frames: int | None = None


def _build_placeholder_jpeg() -> bytes:
    """Create a minimal dark placeholder frame when no stream frame is ready yet."""
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    blank[:, :] = (24, 28, 34)
    encoded = encode_jpeg(blank, quality=70)
    return encoded if encoded is not None else b""


def create_app(manager: PipelineManager | None = None) -> FastAPI:
    """Create the FastAPI application bound to a ``PipelineManager``."""
    pipeline = manager if manager is not None else PipelineManager()
    placeholder_jpeg = _build_placeholder_jpeg()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            pipeline.shutdown()

    app = FastAPI(title="OOP_EX4 Autonomous RC Car UI", lifespan=lifespan)
    app.state.pipeline_manager = pipeline

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not _INDEX_HTML_PATH.is_file():
            raise HTTPException(status_code=500, detail="Frontend index.html not found.")
        return HTMLResponse(_INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> JSONResponse:
        return JSONResponse(pipeline.get_status().to_dict())

    @app.get("/api/recordings")
    def api_recordings() -> JSONResponse:
        items = [item.to_dict() for item in pipeline.list_recordings()]
        return JSONResponse({"recordings": items})

    @app.get("/outputs/{file_path:path}")
    def serve_output_video(file_path: str) -> FileResponse:
        try:
            resolved = pipeline.resolve_output_video(file_path)
        except ConfigurationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except MediaIOError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path=resolved, media_type="video/mp4", filename=resolved.name)

    @app.post("/api/start")
    def api_start(req: StartRequest) -> JSONResponse:
        try:
            cfg = SessionConfig(
                mode=req.mode,
                track=req.track,
                video_path=req.video_path,
                controller=req.controller,
                max_throttle=req.max_throttle,
                throttle_min_forward=req.throttle_min_forward,
                trim=req.trim,
                record=req.record,
                reverse_recovery=req.reverse_recovery,
                car_ip=req.car_ip,
                control_port=req.control_port,
                rtsp_url=req.rtsp_url,
                pace_realtime=req.pace_realtime,
                start_in_preview=req.start_in_preview,
                speed_profile_enabled=req.speed_profile_enabled,
                straight_boost_speed=req.straight_boost_speed,
                medium_cruise_speed=req.medium_cruise_speed,
                pre_corner_brake_frames=req.pre_corner_brake_frames,
            )
            status = pipeline.start(cfg)
            return JSONResponse(status.to_dict())
        except (ConfigurationError, MediaIOError, RCControlError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/drive")
    def api_drive() -> JSONResponse:
        try:
            return JSONResponse(pipeline.drive().to_dict())
        except (ConfigurationError, RCControlError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pause")
    def api_pause() -> JSONResponse:
        try:
            return JSONResponse(pipeline.pause().to_dict())
        except (ConfigurationError, RCControlError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/stop")
    def api_stop() -> JSONResponse:
        return JSONResponse(pipeline.stop().to_dict())

    @app.post("/api/estop")
    def api_estop() -> JSONResponse:
        return JSONResponse(pipeline.estop().to_dict())

    @app.post("/api/config")
    def api_config(req: ConfigUpdateRequest) -> JSONResponse:
        try:
            status = pipeline.update_config(
                controller=req.controller,
                max_throttle=req.max_throttle,
                throttle_min_forward=req.throttle_min_forward,
                trim=req.trim,
                record=req.record,
                reverse_recovery=req.reverse_recovery,
                speed_profile_enabled=req.speed_profile_enabled,
                straight_boost_speed=req.straight_boost_speed,
                medium_cruise_speed=req.medium_cruise_speed,
                pre_corner_brake_frames=req.pre_corner_brake_frames,
            )
            return JSONResponse(status.to_dict())
        except (ConfigurationError, RCControlError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/stream.mjpg")
    def stream_mjpg() -> StreamingResponse:
        def generate() -> Iterator[bytes]:
            last_seq = -1
            seq, frame = pipeline.get_latest_jpeg()
            if frame is None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + placeholder_jpeg
                    + b"\r\n"
                )
            else:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame
                    + b"\r\n"
                )

            while True:
                next_seq, next_frame = pipeline.wait_for_frame(last_seq, timeout=0.5)
                if next_frame is not None and next_seq != last_seq:
                    last_seq = next_seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + next_frame
                        + b"\r\n"
                    )
                elif pipeline.get_status().state not in ("RUNNING", "PREVIEW"):
                    break

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app
