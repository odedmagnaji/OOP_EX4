"""Unit and integration tests for Stage 6C web UI and pipeline manager."""

from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np

from src.core.exceptions import MediaIOError
from src.core.interfaces import FrameSource, VehicleActuator
from src.core.models import ControlCommand, FramePacket
from src.io.rc_car import TechFPVActuator, TechFPVCarConfig
from src.web import PipelineManager, create_app


class _FakeFrameSource(FrameSource):
    """Deterministic in-memory live FrameSource for testing without hardware."""

    def __init__(self, width: int = 320, height: int = 240, fps: float = 20.0) -> None:
        self._size: tuple[int, int] = (width, height)
        self._fps: float = fps
        self._index: int = 0
        self._closed: bool = False

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    def read_frame(self) -> FramePacket | None:
        if self._closed:
            return None
        img = np.full((self._size[1], self._size[0], 3), 235, dtype=np.uint8)
        idx = self._index
        self._index += 1
        time.sleep(0.01)
        return FramePacket(
            image=img,
            frame_index=idx,
            timestamp_sec=idx / self._fps,
            source_id="fake-live",
        )

    def reset(self) -> None:
        self._index = 0

    def close(self) -> None:
        self._closed = True


class _FakeRCActuator(VehicleActuator):
    """Mock RC car actuator tracking applied commands, config updates, and E-Stop."""

    def __init__(self, config: TechFPVCarConfig) -> None:
        self.config: TechFPVCarConfig = config
        self.commands: list[ControlCommand] = []
        self.updated_configs: list[TechFPVCarConfig] = []
        self.emergency_stop_count: int = 0
        self.closed: bool = False

    def apply_command(self, command: ControlCommand) -> None:
        self.commands.append(command)

    def emergency_stop(self) -> None:
        self.emergency_stop_count += 1

    def update_config(self, config: TechFPVCarConfig) -> None:
        self.config = config
        self.updated_configs.append(config)

    def close(self) -> None:
        self.closed = True


class _FakeDatagramSocket:
    """In-memory UDP socket double for testing ``TechFPVActuator.update_config``."""

    def __init__(self) -> None:
        self.packets: list[bytes] = []
        self.closed: bool = False

    def sendto(self, data: bytes, address: tuple[str, int]) -> int:
        self.packets.append(data)
        return len(data)

    def close(self) -> None:
        self.closed = True


def _wait_until(predicate, timeout_sec: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_sim_start_status_and_stop(tmp_path: Path) -> None:
    """Start sim mode, verify /api/status fields, and stop cleanly."""
    manager = PipelineManager(outputs_root=tmp_path)
    app = create_app(manager)
    with TestClient(app) as client:
        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "E-STOP" in index_res.text
        assert 'min="135" max="220"' in index_res.text
        assert "throttle_min_forward" in index_res.text

        start_res = client.post(
            "/api/start",
            json={
                "mode": "sim",
                "track": "lab_pink",
                "controller": "pid",
                "pace_realtime": False,
            },
        )
        assert start_res.status_code == 200
        assert start_res.json()["state"] == "RUNNING"

        assert _wait_until(lambda: client.get("/api/status").json()["frame_index"] >= 5)
        status = client.get("/api/status").json()
        expected_keys = {
            "state",
            "mode",
            "track",
            "video_path",
            "controller",
            "max_throttle",
            "throttle_min_forward",
            "trim",
            "record",
            "fps",
            "frame_index",
            "frame_age_ms",
            "dropped_frames",
            "lateral_offset",
            "confidence",
            "wheel",
            "speed",
            "off_track_frames",
            "laps_completed",
            "error_message",
            "stop_reason",
            "recording_dir",
        }
        assert expected_keys.issubset(status.keys())
        assert status["mode"] == "sim"
        assert status["track"] == "lab_pink"
        assert status["controller"] == "pid"
        assert status["throttle_min_forward"] == 146

        stop_res = client.post("/api/stop")
        assert stop_res.status_code == 200
        assert stop_res.json()["state"] == "STOPPED"
        assert stop_res.json()["stop_reason"] == "user_stop"


def test_live_config_update_and_estop_with_mock_rc_actuator(tmp_path: Path) -> None:
    """Verify live controller/throttle/trim updates and /api/estop safety stop."""
    created_actuators: list[_FakeRCActuator] = []

    def source_factory(_cfg) -> FrameSource:
        return _FakeFrameSource()

    def actuator_factory(cfg) -> VehicleActuator:
        act = _FakeRCActuator(
            TechFPVCarConfig(
                car_ip=cfg.car_ip,
                control_port=cfg.control_port,
                rtsp_url=cfg.rtsp_url,
                steering_center=128 + cfg.trim,
                throttle_min_forward=cfg.throttle_min_forward,
                throttle_max_forward=cfg.max_throttle,
            )
        )
        created_actuators.append(act)
        return act

    manager = PipelineManager(
        outputs_root=tmp_path,
        live_source_factory=source_factory,
        live_actuator_factory=actuator_factory,
    )
    app = create_app(manager)
    with TestClient(app) as client:
        res = client.post(
            "/api/start",
            json={
                "mode": "live",
                "controller": "pid",
                "max_throttle": 160,
                "throttle_min_forward": 146,
                "trim": -16,
            },
        )
        assert res.status_code == 200
        assert _wait_until(lambda: len(created_actuators) == 1 and len(created_actuators[0].commands) >= 2)

        upd = client.post(
            "/api/config",
            json={
                "controller": "pure_pursuit",
                "max_throttle": 185,
                "throttle_min_forward": 155,
                "trim": 10,
                "reverse_recovery": False,
            },
        )
        assert upd.status_code == 200
        upd_json = upd.json()
        assert upd_json["controller"] == "pure_pursuit"
        assert upd_json["max_throttle"] == 185
        assert upd_json["throttle_min_forward"] == 155
        assert upd_json["trim"] == 10
        assert upd_json["reverse_recovery"] is False
        assert upd_json["recovery_state"] == "TRACKING"
        assert upd_json["recovery_pulses"] == 0

        act = created_actuators[0]
        assert len(act.updated_configs) >= 1
        assert act.config.throttle_max_forward == 185
        assert act.config.throttle_min_forward == 155
        assert act.config.steering_center == 138

        estop_res = client.post("/api/estop")
        assert estop_res.status_code == 200
        assert estop_res.json()["state"] == "STOPPED"
        assert estop_res.json()["stop_reason"] == "estop"
        assert act.emergency_stop_count >= 1
        assert act.closed is True


def test_tech_fpv_actuator_live_update_config() -> None:
    """Verify TechFPVActuator.update_config updates packet bytes safely."""
    sock = _FakeDatagramSocket()
    actuator = TechFPVActuator(TechFPVCarConfig(), sock=sock, auto_start=False)
    try:
        actuator.update_config(
            TechFPVCarConfig(steering_center=128 + 12, throttle_max_forward=190)
        )
        assert actuator.config.steering_center == 140
        assert actuator.config.throttle_max_forward == 190
        pkt = actuator.packet_builder.build_stop()
        assert pkt[9] == 140
        assert pkt[10] == 128
    finally:
        actuator.close()


def test_path_traversal_and_invalid_video_rejected(tmp_path: Path) -> None:
    """Block traversal outside outputs/ and reject missing video files."""
    manager = PipelineManager(outputs_root=tmp_path)
    app = create_app(manager)
    with TestClient(app) as client:
        r1 = client.get("/outputs/../pyproject.toml")
        assert r1.status_code in (403, 404)

        r2 = client.get("/outputs/nonexistent.mp4")
        assert r2.status_code == 404

        r3 = client.post(
            "/api/start",
            json={"mode": "video", "video_path": str(tmp_path / "missing.mp4")},
        )
        assert r3.status_code == 400


def test_recording_finalizes_on_stop_and_lists_clips(tmp_path: Path) -> None:
    """Verify record=True creates finalized MP4 + CSV files and exposes them."""
    manager = PipelineManager(outputs_root=tmp_path)
    app = create_app(manager)
    with TestClient(app) as client:
        res = client.post(
            "/api/start",
            json={
                "mode": "sim",
                "track": "lab_white_1",
                "record": True,
                "pace_realtime": False,
            },
        )
        assert res.status_code == 200
        assert _wait_until(lambda: client.get("/api/status").json()["frame_index"] >= 8)

        stop_res = client.post("/api/stop")
        assert stop_res.status_code == 200

        recs = client.get("/api/recordings").json()["recordings"]
        filenames = {item["filename"] for item in recs}
        assert "overlay.mp4" in filenames
        assert "original.mp4" in filenames

        overlay_item = next(item for item in recs if item["filename"] == "overlay.mp4")
        assert overlay_item["size_bytes"] > 0
        dl = client.get(overlay_item["url"])
        assert dl.status_code == 200
        assert dl.headers["content-type"] == "video/mp4"


def test_live_source_error_sets_error_state_without_crashing(tmp_path: Path) -> None:
    """Simulate unreachable RC car RTSP stream and confirm graceful ERROR state."""
    def failing_source(_cfg) -> FrameSource:
        raise MediaIOError("Failed to open video source: rtsp://172.16.11.1/live/ch00_1")

    manager = PipelineManager(
        outputs_root=tmp_path,
        live_source_factory=failing_source,
    )
    app = create_app(manager)
    with TestClient(app) as client:
        res = client.post("/api/start", json={"mode": "live"})
        assert res.status_code == 200
        assert _wait_until(lambda: client.get("/api/status").json()["state"] == "ERROR")
        status = client.get("/api/status").json()
        assert "rtsp://" in (status["error_message"] or "")
        assert status["stop_reason"].startswith("error: ")
