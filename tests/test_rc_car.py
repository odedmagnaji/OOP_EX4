"""Unit tests for TechFPV Car UDP protocol, heartbeat actuator, and RTSP buffering."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest

from src.core import (
    ActuatorConnectionError,
    ConfigurationError,
    ControlCommand,
    InvalidControlCommandError,
    VehicleActuator,
)
from src.io import (
    OpenCVVideoSource,
    TechFPVActuator,
    TechFPVCarConfig,
    TechFPVPacketBuilder,
)


class _FakeUDPSocket:
    def __init__(self, *, fail_after: int | None = None) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.closed = False
        self.fail_after = fail_after
        self._lock = threading.Lock()

    def sendto(self, data: bytes, address: tuple[str, int]) -> int:
        with self._lock:
            if self.fail_after is not None and len(self.sent) >= self.fail_after:
                raise OSError("simulated UDP send failure")
            self.sent.append((data, address))
            return len(data)

    def close(self) -> None:
        self.closed = True


class TestTechFPVCarConfig:
    def test_default_config_is_valid_and_frozen(self) -> None:
        cfg = TechFPVCarConfig()
        assert cfg.car_ip == "172.16.11.1"
        assert cfg.control_port == 23458
        assert cfg.steering_center == 0x80
        assert cfg.throttle_stop == 0x80

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"car_ip": "  "},
            {"rtsp_url": ""},
            {"control_port": 0},
            {"control_port": 65536},
            {"control_port": True},
            {"steering_min": -1},
            {"steering_max": 256},
            {"steering_min": 0x80, "steering_center": 0x80, "steering_max": 0xC0},
            {"throttle_stop": 0x85, "throttle_min_forward": 0x80, "throttle_max_forward": 0x8A},
            {
                "invert_throttle": True,
                "throttle_stop": 0x80,
                "throttle_min_forward": 0x82,
                "throttle_max_forward": 0x8A,
            },
            {"heartbeat_interval_sec": 0.0},
            {"heartbeat_interval_sec": float("nan")},
            {"stop_burst_count": 0},
            {"stop_burst_interval_sec": -0.01},
        ],
    )
    def test_invalid_configs_raise_configuration_error(
        self, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ConfigurationError):
            TechFPVCarConfig(**kwargs)  # type: ignore[arg-type]


class TestTechFPVPacketBuilder:
    def test_packet_structure_xor_checksum_and_immutability(self) -> None:
        base_before = bytes(TechFPVPacketBuilder.BASE_PACKET)
        builder = TechFPVPacketBuilder()

        pkt = builder.build(ControlCommand(wheel=75.0, speed=50.0))
        assert len(pkt) == 16
        assert TechFPVPacketBuilder.BASE_PACKET == base_before
        assert pkt[14] == (pkt[9] ^ pkt[10] ^ pkt[11])
        assert pkt[:9] == base_before[:9]
        assert pkt[15] == base_before[15]

    def test_steering_symmetry_trim_and_zero_reverse(self) -> None:
        cfg = TechFPVCarConfig(
            steering_min=0x44,
            steering_center=0x84,
            steering_max=0xC4,
            throttle_stop=0x80,
            throttle_min_forward=0x80,
            throttle_max_forward=0x8A,
        )
        builder = TechFPVPacketBuilder(cfg)

        s_center, t_stop = builder.command_to_bytes(ControlCommand(wheel=50.0, speed=0.0))
        assert s_center == 0x84
        assert t_stop == 0x80

        s_left, t_half = builder.command_to_bytes(ControlCommand(wheel=25.0, speed=50.0))
        s_right, t_full = builder.command_to_bytes(ControlCommand(wheel=75.0, speed=100.0))
        assert (0x84 - s_left) == (s_right - 0x84)
        assert t_half == 0x85
        assert t_full == 0x8A

        s_min, _ = builder.command_to_bytes(ControlCommand(wheel=0.0, speed=0.0))
        s_max, _ = builder.command_to_bytes(ControlCommand(wheel=100.0, speed=0.0))
        assert s_min == 0x44
        assert s_max == 0xC4

    def test_invert_steering_and_invert_throttle(self) -> None:
        cfg = TechFPVCarConfig(
            invert_steering=True,
            invert_throttle=True,
            throttle_stop=0x80,
            throttle_min_forward=0x80,
            throttle_max_forward=0x76,
        )
        builder = TechFPVPacketBuilder(cfg)

        s_right_cmd, t_full = builder.command_to_bytes(
            ControlCommand(wheel=100.0, speed=100.0)
        )
        assert s_right_cmd == cfg.steering_min
        assert t_full == 0x76

        with pytest.raises(InvalidControlCommandError):
            builder.command_to_bytes("bad")  # type: ignore[arg-type]


class TestTechFPVActuator:
    def test_apply_command_heartbeat_emergency_stop_and_idempotent_close(self) -> None:
        fake_sock = _FakeUDPSocket()
        cfg = TechFPVCarConfig(
            heartbeat_interval_sec=0.015,
            stop_burst_count=4,
            stop_burst_interval_sec=0.0,
        )
        act = TechFPVActuator(cfg, sock=fake_sock, auto_start=False)
        assert isinstance(act, VehicleActuator)

        cmd = ControlCommand(wheel=75.0, speed=50.0)
        act.apply_command(cmd)
        assert len(fake_sock.sent) >= 1
        first_pkt, addr = fake_sock.sent[0]
        assert addr == (cfg.car_ip, cfg.control_port)
        assert first_pkt == act.packet_builder.build(cmd)

        # Wait briefly so background heartbeat transmits multiple packets
        time.sleep(0.06)
        assert len(fake_sock.sent) >= 2

        act.emergency_stop()
        stop_pkt = act.packet_builder.build_stop()
        assert fake_sock.sent[-1][0] == stop_pkt

        act.close()
        sent_after_close = len(fake_sock.sent)
        # Last stop_burst_count packets must all be stop packets
        for pkt, _ in fake_sock.sent[-cfg.stop_burst_count :]:
            assert pkt == stop_pkt
        # Injected external socket must remain open
        assert fake_sock.closed is False
        assert act.is_closed is True

        # Idempotent close does not send extra bursts
        act.close()
        assert len(fake_sock.sent) == sent_after_close

        with pytest.raises(ActuatorConnectionError):
            act.apply_command(cmd)

    def test_heartbeat_handles_oserror_safely_and_still_cleans_up(self) -> None:
        failing_sock = _FakeUDPSocket(fail_after=1)
        cfg = TechFPVCarConfig(
            heartbeat_interval_sec=0.01,
            stop_burst_count=2,
            stop_burst_interval_sec=0.0,
        )
        with TechFPVActuator(cfg, sock=failing_sock, auto_start=True) as act:
            act.apply_command(ControlCommand(wheel=50.0, speed=20.0))
            time.sleep(0.05)
            assert act.last_error is not None
        assert act.is_closed is True
        assert failing_sock.closed is False


class TestOpenCVVideoSourceBufferSize:
    def test_buffer_size_validation_and_positive_value(self, tmp_path: Path) -> None:
        video_path = tmp_path / "sample.mp4"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (64, 48)
        )
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        writer.release()

        with OpenCVVideoSource(video_path, buffer_size=1) as src:
            assert src.frame_size == (64, 48)
            assert src.read_frame() is not None

        with OpenCVVideoSource(video_path, buffer_size=None) as src:
            assert src.read_frame() is not None

        for bad in (0, -1, True):
            with pytest.raises(ConfigurationError):
                OpenCVVideoSource(video_path, buffer_size=bad)  # type: ignore[arg-type]
