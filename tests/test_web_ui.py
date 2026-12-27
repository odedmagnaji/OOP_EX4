"""Unit and integration tests for Stage 6C web UI and pipeline manager."""

from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np

from src.core.exceptions import MediaIOError
from src.core.interfaces import DrivingController, FrameSource, VehicleActuator
from src.core.models import ControlCommand, FramePacket, LaneGeometry
from src.io.rc_car import TechFPVActuator, TechFPVCarConfig
from src.web import PipelineManager, create_app
from src.web.pipeline_adapters import ArmableActuator, ArmableController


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


class _FakeLaneFrameSource(FrameSource):
    """In-memory live source drawing clear dark lane borders so the controller drives."""

    def __init__(self, width: int = 320, height: int = 240, fps: float = 20.0) -> None:
        self._size: tuple[int, int] = (width, height)
        self._fps: float = fps
        self._index: int = 0
        self._closed: bool = False
        img = np.full((height, width, 3), 240, dtype=np.uint8)
        # Draw two converging dark lane rails in the lower half for reliable detection.
        for y in range(height // 2, height):
            t = (y - height // 2) / max(1, height // 2)
            half_w = int(38 + t * 72)
            cx = width // 2
            left_x = max(0, cx - half_w)
            right_x = min(width - 1, cx + half_w)
            img[y, max(0, left_x - 5) : min(width, left_x + 5)] = 20
            img[y, max(0, right_x - 5) : min(width, right_x + 5)] = 20
        self._template: np.ndarray = img

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    def read_frame(self) -> FramePacket | None:
        if self._closed:
            return None
        idx = self._index
        self._index += 1
        time.sleep(0.01)
        return FramePacket(
            image=self._template.copy(),
            frame_index=idx,
            timestamp_sec=idx / self._fps,
            source_id="fake-live-lane",
        )

    def reset(self) -> None:
        self._index = 0

    def close(self) -> None:
        self._closed = True


class _CountingController(DrivingController):
    """Test double counting compute_command and reset calls."""

    def __init__(self) -> None:
        self.compute_calls: int = 0
        self.reset_calls: int = 0

    def compute_command(
        self,
        lane: LaneGeometry,
        frame_index: int,
        timestamp_sec: float,
    ) -> ControlCommand:
        self.compute_calls += 1
        return ControlCommand(
            wheel=62.0,
            speed=40.0,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )

    def reset(self) -> None:
        self.reset_calls += 1


def test_armable_controller_and_actuator_gate_and_reset() -> None:
    """Verify ArmableController holds STOP while disarmed and resets inner on arm()."""
    inner_ctrl = _CountingController()
    gated_ctrl = ArmableController(inner_ctrl, armed=False)
    lane = LaneGeometry(
        centerline_points=np.array([[120.0, 200.0], [120.0, 100.0]], dtype=np.float64),
        poly_coeffs=np.array([0.0, 0.0, 120.0], dtype=np.float64),
        lateral_offset=0.0,
        heading_error_rad=0.0,
        confidence=0.9,
        curvature_rad_inv=0.0,
    )

    cmd_preview = gated_ctrl.compute_command(lane, 0, 0.0)
    assert cmd_preview.speed == 0.0
    assert cmd_preview.wheel == 50.0
    assert inner_ctrl.compute_calls == 0
    assert inner_ctrl.reset_calls == 0

    gated_ctrl.arm()
    assert gated_ctrl.armed is True
    assert inner_ctrl.reset_calls == 1

    cmd_drive = gated_ctrl.compute_command(lane, 1, 0.05)
    assert cmd_drive.speed == 40.0
    assert cmd_drive.wheel == 62.0
    assert inner_ctrl.compute_calls == 1

    fake_act = _FakeRCActuator(TechFPVCarConfig())
    gated_act = ArmableActuator(fake_act, armed=False)
    gated_act.apply_command(cmd_drive)
    assert len(fake_act.commands) == 1
    assert fake_act.commands[0].speed == 0.0
    assert fake_act.commands[0].wheel == 50.0

    gated_act.arm()
    gated_act.apply_command(cmd_drive)
    assert len(fake_act.commands) == 2
    assert fake_act.commands[1].speed == 40.0
    assert fake_act.commands[1].wheel == 62.0


def test_live_preview_to_drive_pause_and_recording_workflow(tmp_path: Path) -> None:
    """Verify Preview locks motors & recording, Drive resets & actuates, Pause re-locks."""
    source_creations: list[int] = []
    created_actuators: list[_FakeRCActuator] = []

    def source_factory(_cfg) -> FrameSource:
        source_creations.append(1)
        return _FakeLaneFrameSource()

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
        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "Preview" in index_res.text
        assert "Drive / Go" in index_res.text
        assert "E-STOP" in index_res.text

        # Start Live mode in Preview with record=True.
        start_res = client.post(
            "/api/start",
            json={
                "mode": "live",
                "controller": "pid",
                "record": True,
                "start_in_preview": True,
            },
        )
        assert start_res.status_code == 200
        assert start_res.json()["state"] == "PREVIEW"
        assert start_res.json()["motors_armed"] is False

        # Wait for several preview frames & rendered overlay JPEGs.
        assert _wait_until(
            lambda: client.get("/api/status").json()["frame_index"] >= 5
            and manager.get_latest_jpeg()[1] is not None
        )
        preview_status = client.get("/api/status").json()
        assert preview_status["state"] == "PREVIEW"
        assert preview_status["motors_armed"] is False
        assert preview_status["speed"] == 0.0
        assert preview_status["wheel"] == 50.0
        assert preview_status["recording_dir"] is None

        # Motors MUST strictly receive STOP during Preview.
        assert len(created_actuators) == 1
        act = created_actuators[0]
        assert len(act.commands) >= 4
        assert all(cmd.speed == 0.0 and cmd.wheel == 50.0 for cmd in act.commands)

        # Recording must NOT have created any clips during Preview.
        assert client.get("/api/recordings").json()["recordings"] == []

        # Transition Preview -> Drive without reopening RTSP.
        pre_drive_cmd_count = len(act.commands)
        drive_res = client.post("/api/drive")
        assert drive_res.status_code == 200
        assert drive_res.json()["state"] == "RUNNING"
        assert drive_res.json()["motors_armed"] is True

        # Wait for active driving commands (speed > 0) and active recording.
        assert _wait_until(
            lambda: any(cmd.speed > 0.0 for cmd in act.commands[pre_drive_cmd_count:])
            and client.get("/api/status").json()["recording_dir"] is not None
        )
        assert len(source_creations) == 1

        # Pause back to Preview without closing RTSP.
        pause_res = client.post("/api/pause")
        assert pause_res.status_code == 200
        assert pause_res.json()["state"] == "PREVIEW"
        assert pause_res.json()["motors_armed"] is False
        assert len(source_creations) == 1

        # Recording finalized on pause and contains the drive clip.
        recs = client.get("/api/recordings").json()["recordings"]
        filenames = {item["filename"] for item in recs}
        assert "original.mp4" in filenames
        assert "overlay.mp4" in filenames

        # Subsequent preview frames must strictly command STOP again.
        post_pause_idx = len(act.commands)
        assert _wait_until(lambda: len(act.commands) >= post_pause_idx + 3)
        assert all(
            cmd.speed == 0.0 and cmd.wheel == 50.0
            for cmd in act.commands[post_pause_idx:]
        )

        # Clean stop from Preview.
        stop_res = client.post("/api/stop")
        assert stop_res.status_code == 200
        assert stop_res.json()["state"] == "STOPPED"
        assert stop_res.json()["motors_armed"] is False
        assert stop_res.json()["stop_reason"] == "user_stop"
        assert act.closed is True


def test_estop_cleanly_exits_preview(tmp_path: Path) -> None:
    """Verify E-STOP immediately terminates Preview and calls emergency_stop()."""
    created_actuators: list[_FakeRCActuator] = []

    def source_factory(_cfg) -> FrameSource:
        return _FakeFrameSource()

    def actuator_factory(cfg) -> VehicleActuator:
        act = _FakeRCActuator(TechFPVCarConfig())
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
            json={"mode": "live", "start_in_preview": True},
        )
        assert res.status_code == 200
        assert res.json()["state"] == "PREVIEW"
        assert _wait_until(lambda: client.get("/api/status").json()["frame_index"] >= 3)

        estop_res = client.post("/api/estop")
        assert estop_res.status_code == 200
        assert estop_res.json()["state"] == "STOPPED"
        assert estop_res.json()["motors_armed"] is False
        assert estop_res.json()["stop_reason"] == "estop"
        assert len(created_actuators) == 1
        assert created_actuators[0].emergency_stop_count >= 1
        assert created_actuators[0].closed is True

        # Calling /api/drive when STOPPED must return HTTP 400.
        bad_drive = client.post("/api/drive")
        assert bad_drive.status_code == 400


def test_60s_drive_timer_does_not_run_in_preview_and_auto_stops_on_drive_limit(
    tmp_path: Path,
) -> None:
    """Default drive limit is 60s; timer stays paused in Preview and auto-stops cleanly on Drive."""
    from src.web.models import SessionConfig

    assert SessionConfig().max_drive_duration_sec == 60.0

    created_actuators: list[_FakeRCActuator] = []

    def source_factory(_cfg) -> FrameSource:
        return _FakeFrameSource()

    def actuator_factory(_cfg) -> VehicleActuator:
        act = _FakeRCActuator(TechFPVCarConfig())
        created_actuators.append(act)
        return act

    manager = PipelineManager(
        outputs_root=tmp_path,
        live_source_factory=source_factory,
        live_actuator_factory=actuator_factory,
    )
    try:
        # Start in Preview with a short 0.35s drive duration limit.
        st = manager.start(
            SessionConfig(
                mode="live",
                start_in_preview=True,
                record=True,
                max_drive_duration_sec=0.35,
            )
        )
        assert st.state == "PREVIEW"
        assert st.max_drive_duration_sec == 0.35
        # Wait longer than 0.35s in Preview -> must stay in PREVIEW (timer NOT running).
        time.sleep(0.50)
        st_preview = manager.get_status()
        assert st_preview.state == "PREVIEW"
        assert st_preview.drive_elapsed_sec == 0.0

        # Arm Drive -> timer starts now and auto-stops cleanly at ~0.35s.
        st_drive = manager.drive()
        assert st_drive.state == "RUNNING"
        assert st_drive.motors_armed is True

        assert _wait_until(
            lambda: manager.get_status().state == "STOPPED",
            timeout_sec=3.0,
        )
        st_done = manager.get_status()
        assert st_done.state == "STOPPED"
        assert st_done.motors_armed is False
        assert st_done.stop_reason.startswith("time_limit_")
        assert len(created_actuators) == 1
        assert created_actuators[0].emergency_stop_count >= 1
    finally:
        manager.stop()


def test_speed_profile_api_defaults_off_live_toggle_zone_stats_and_csv_schema_unchanged(
    tmp_path: Path,
) -> None:
    """Speed profile defaults OFF in Web UI/API, updates live, reports zone stats, and preserves telemetry.csv schema."""
    import csv

    manager = PipelineManager(
        outputs_root=tmp_path,
        live_source_factory=lambda _cfg: _FakeLaneFrameSource(),
        live_actuator_factory=lambda _cfg: _FakeRCActuator(TechFPVCarConfig()),
    )
    app = create_app(manager)
    with TestClient(app) as client:
        init_st = client.get("/api/status").json()
        assert init_st["speed_profile_enabled"] is False
        assert init_st["straight_boost_speed"] == 45
        assert init_st["medium_cruise_speed"] == 26
        assert init_st["pre_corner_brake_frames"] == 0

        res = client.post(
            "/api/start",
            json={
                "mode": "live",
                "record": True,
                "start_in_preview": False,
                "speed_profile_enabled": False,
            },
        )
        assert res.status_code == 200
        assert _wait_until(lambda: client.get("/api/status").json()["frame_index"] >= 5)

        cfg_res = client.post(
            "/api/config",
            json={
                "speed_profile_enabled": True,
                "straight_boost_speed": 52,
                "medium_cruise_speed": 28,
                "pre_corner_brake_frames": 1,
            },
        )
        assert cfg_res.status_code == 200
        updated = cfg_res.json()
        assert updated["speed_profile_enabled"] is True
        assert updated["straight_boost_speed"] == 52
        assert updated["medium_cruise_speed"] == 28
        assert updated["pre_corner_brake_frames"] == 1

        assert _wait_until(lambda: client.get("/api/status").json()["frame_index"] >= 12)
        st_mid = client.get("/api/status").json()
        zone_sum = (
            st_mid["zone_boost_pct"]
            + st_mid["zone_medium_pct"]
            + st_mid["zone_base_pct"]
        )
        assert zone_sum >= 95.0
        assert 0.0 <= st_mid["zone_full_lock_pct"] <= 100.0

        client.post("/api/stop")
        csv_files = list((tmp_path / "runs").glob("*/telemetry.csv"))
        assert len(csv_files) == 1
        with csv_files[0].open("r", encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        assert header == ["time", "frame", "wheel", "speed"]

