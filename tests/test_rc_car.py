"""Unit tests for TechFPV Car UDP protocol, heartbeat actuator, and RTSP buffering."""

from __future__ import annotations

from pathlib import Path
import socket
import threading
import time

import cv2
import numpy as np
import pytest

from scripts.probe_rc_car import _run_cleanup_actions, parse_args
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


class _FakeVideoCapture:
    def __init__(self) -> None:
        self.set_calls: list[tuple[int, float]] = []
        self.closed = False

    def isOpened(self) -> bool:
        return not self.closed

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FPS:
            return 30.0
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return 64.0
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return 48.0
        return 0.0

    def set(self, property_id: int, value: float) -> bool:
        self.set_calls.append((property_id, value))
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        return (False, None)

    def release(self) -> None:
        self.closed = True


class _FakeLiveVideoCapture(_FakeVideoCapture):
    def __init__(self, frames: list[np.ndarray]) -> None:
        super().__init__()
        self._frames = frames

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._frames:
            return (False, None)
        return (True, self._frames.pop(0))


class TestTechFPVCarConfig:
    def test_default_config_is_valid_and_frozen(self) -> None:
        cfg = TechFPVCarConfig()
        assert cfg.car_ip == "172.16.11.1"
        assert cfg.control_port == 23458
        assert cfg.rtsp_url == "rtsp://172.16.11.1/live/ch00_1"
        assert cfg.steering_center == 0x70
        assert cfg.steering_min == 0x20
        assert (cfg.steering_center - cfg.steering_min) == (
            cfg.steering_max - cfg.steering_center
        ) == 80
        assert cfg.steering_max == 0xC0
        assert cfg.invert_steering is False
        assert cfg.throttle_stop == 0x80
        assert cfg.throttle_min_forward == 146
        assert cfg.throttle_max_forward == 160
        assert cfg.invert_throttle is False
        assert cfg.heartbeat_interval_sec == pytest.approx(0.025)
        assert cfg.stop_burst_count == 10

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
            {"throttle_min_forward": 127},
            {"throttle_min_forward": 191},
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
    def test_forward_throttle_uses_deadzone_floor_and_exact_stop(self) -> None:
        builder = TechFPVPacketBuilder()

        _, stop = builder.command_to_bytes(
            ControlCommand(wheel=50.0, speed=0.0)
        )
        _, small_forward = builder.command_to_bytes(
            ControlCommand(wheel=50.0, speed=1.0)
        )
        _, scaled_forward = builder.command_to_bytes(
            ControlCommand(wheel=50.0, speed=27.9)
        )
        _, mid_forward = builder.command_to_bytes(
            ControlCommand(wheel=50.0, speed=50.0)
        )

        assert stop == 128
        assert small_forward >= 146
        assert scaled_forward == 150
        assert mid_forward == 153

    def test_reverse_throttle_maps_below_stop_and_skips_deadzone(self) -> None:
        cfg = TechFPVCarConfig()
        assert cfg.reverse_throttle_bounds == (110, 96)
        builder = TechFPVPacketBuilder(cfg)

        s_rev, t_small = builder.command_to_bytes(
            ControlCommand.reverse(wheel=0.0, speed=1.0)
        )
        _, t_mid = builder.command_to_bytes(
            ControlCommand.reverse(wheel=50.0, speed=50.0)
        )
        _, t_full = builder.command_to_bytes(
            ControlCommand.reverse(wheel=100.0, speed=100.0)
        )

        assert s_rev == cfg.steering_min
        assert t_small <= 110 < cfg.throttle_stop
        assert t_mid == 103
        assert t_full == 96

        pkt = builder.build(ControlCommand.reverse(wheel=0.0, speed=55.0))
        assert pkt[10] < cfg.throttle_stop
        assert pkt[14] == (pkt[9] ^ pkt[10] ^ pkt[11])

    def test_inverted_throttle_reverse_bounds_and_validation(self) -> None:
        cfg = TechFPVCarConfig(
            invert_throttle=True,
            throttle_stop=0x80,
            throttle_min_forward=0x80,
            throttle_max_forward=0x76,
        )
        assert cfg.reverse_throttle_bounds == (146, 160)
        builder = TechFPVPacketBuilder(cfg)
        _, t_full_rev = builder.command_to_bytes(
            ControlCommand.reverse(wheel=50.0, speed=100.0)
        )
        assert t_full_rev == 160

        with pytest.raises(ConfigurationError):
            TechFPVCarConfig(throttle_min_reverse=130, throttle_max_reverse=100)
        with pytest.raises(ConfigurationError):
            TechFPVCarConfig(
                invert_throttle=True,
                throttle_stop=0x80,
                throttle_min_forward=0x80,
                throttle_max_forward=0x76,
                throttle_min_reverse=120,
                throttle_max_reverse=150,
            )

    def test_packet_structure_xor_checksum_and_immutability(self) -> None:
        base_before = bytes(TechFPVPacketBuilder.BASE_PACKET)
        builder = TechFPVPacketBuilder()

        assert base_before == bytes.fromhex(
            "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
        )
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

    def test_default_trim_maps_full_steering_safely_around_neutral(self) -> None:
        cfg = TechFPVCarConfig()
        builder = TechFPVPacketBuilder(cfg)
        left, _ = builder.command_to_bytes(ControlCommand(wheel=0.0, speed=0.0))
        neutral, _ = builder.command_to_bytes(ControlCommand(wheel=50.0, speed=0.0))
        right, _ = builder.command_to_bytes(ControlCommand(wheel=100.0, speed=0.0))
        left_half, _ = builder.command_to_bytes(
            ControlCommand(wheel=25.0, speed=0.0)
        )
        right_half, _ = builder.command_to_bytes(
            ControlCommand(wheel=75.0, speed=0.0)
        )

        assert neutral == 112
        assert (
            cfg.steering_min
            <= left
            < left_half
            < neutral
            < right_half
            < right
            <= cfg.steering_max
        )
        assert neutral - left == 80
        assert right - neutral == 80
        assert left == cfg.steering_min
        assert right == cfg.steering_max
        assert (left_half - left) / (neutral - left) == pytest.approx(0.5)
        assert (right_half - neutral) / (right - neutral) == pytest.approx(0.5)
        assert all(0 <= value <= 255 for value in (left, neutral, right))

    def test_asymmetric_steering_trim_hits_exact_endpoints(self) -> None:
        cfg = TechFPVCarConfig(
            steering_min=0x22,
            steering_center=0x91,
            steering_max=0xD4,
        )
        builder = TechFPVPacketBuilder(cfg)
        assert builder.command_to_bytes(ControlCommand(wheel=0.0, speed=0.0))[0] == 0x22
        assert builder.command_to_bytes(ControlCommand(wheel=50.0, speed=0.0))[0] == 0x91
        assert builder.command_to_bytes(ControlCommand(wheel=100.0, speed=0.0))[0] == 0xD4

    @pytest.mark.parametrize(
        ("steering", "throttle"),
        [(-1, 0x80), (256, 0x80), (0x80, -1), (0x80, 256), (True, 0x80)],
    )
    def test_raw_packet_bytes_reject_out_of_range_or_non_integer_values(
        self, steering: int, throttle: int
    ) -> None:
        with pytest.raises(ConfigurationError):
            TechFPVPacketBuilder().build_raw(steering, throttle)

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

    @pytest.mark.parametrize("invert_throttle", [False, True])
    def test_all_speeds_never_map_throttle_opposite_to_forward(
        self, invert_throttle: bool
    ) -> None:
        cfg = TechFPVCarConfig(
            invert_throttle=invert_throttle,
            throttle_min_forward=0x80,
            throttle_max_forward=0x8A if not invert_throttle else 0x76,
        )
        builder = TechFPVPacketBuilder(cfg)
        throttle_values = [
            builder.command_to_bytes(
                ControlCommand(wheel=50.0, speed=float(speed))
            )[1]
            for speed in range(101)
        ]
        assert throttle_values[0] == cfg.throttle_stop
        if invert_throttle:
            assert all(value <= cfg.throttle_stop for value in throttle_values)
            assert throttle_values == sorted(throttle_values, reverse=True)
        else:
            assert all(value >= cfg.throttle_stop for value in throttle_values)
            assert throttle_values == sorted(throttle_values)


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
        assert act.last_error is not None

    def test_concurrent_apply_and_close_finishes_with_stop_packets(self) -> None:
        fake_sock = _FakeUDPSocket()
        cfg = TechFPVCarConfig(
            heartbeat_interval_sec=0.01,
            stop_burst_count=3,
            stop_burst_interval_sec=0.0,
        )
        actuator = TechFPVActuator(cfg, sock=fake_sock, auto_start=False)
        started = threading.Event()
        done = threading.Event()
        unexpected_errors: list[Exception] = []

        def apply_until_closed() -> None:
            while not done.is_set():
                try:
                    actuator.apply_command(
                        ControlCommand(wheel=55.0, speed=20.0)
                    )
                    started.set()
                except ActuatorConnectionError:
                    break
                except Exception as exc:
                    unexpected_errors.append(exc)
                    break
                time.sleep(0.001)

        worker = threading.Thread(target=apply_until_closed)
        worker.start()
        assert started.wait(timeout=1.0)
        actuator.close()
        done.set()
        worker.join(timeout=1.0)

        assert not worker.is_alive()
        assert unexpected_errors == []
        assert actuator.is_closed is True
        stop_packet = actuator.packet_builder.build_stop()
        assert [packet for packet, _ in fake_sock.sent[-3:]] == [stop_packet] * 3

    def test_owned_socket_is_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_sock = _FakeUDPSocket()

        def make_socket(family: int, socket_type: int) -> _FakeUDPSocket:
            assert family == socket.AF_INET
            assert socket_type == socket.SOCK_DGRAM
            return fake_sock

        monkeypatch.setattr("src.io.rc_car.socket.socket", make_socket)
        actuator = TechFPVActuator(
            TechFPVCarConfig(stop_burst_count=1, stop_burst_interval_sec=0.0),
            auto_start=False,
        )
        actuator.close()
        assert fake_sock.closed is True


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

    def test_none_buffer_size_does_not_change_default_capture_behavior(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        video_path = tmp_path / "fake.mp4"
        video_path.touch()
        captures: list[_FakeVideoCapture] = []

        def make_capture(source: str | int) -> _FakeVideoCapture:
            assert str(source) == str(video_path)
            capture = _FakeVideoCapture()
            captures.append(capture)
            return capture

        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", make_capture)

        with OpenCVVideoSource(video_path, buffer_size=None):
            pass
        assert captures[0].set_calls == []

        with OpenCVVideoSource(video_path, buffer_size=1):
            pass
        assert captures[1].set_calls == [(cv2.CAP_PROP_BUFFERSIZE, 1)]

    @staticmethod
    def _wait_until_stream_finished(source: OpenCVVideoSource) -> None:
        deadline = time.monotonic() + 1.0
        while not source.stream_finished and time.monotonic() < deadline:
            time.sleep(0.001)
        assert source.stream_finished

    def test_live_latest_frame_is_returned_while_fresh(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        capture = _FakeLiveVideoCapture(
            [
                np.zeros((48, 64, 3), dtype=np.uint8),
                np.full((48, 64, 3), 255, dtype=np.uint8),
            ]
        )
        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", lambda _: capture)

        with OpenCVVideoSource("rtsp://example/live") as source:
            self._wait_until_stream_finished(source)
            packet = source.read_frame()

            assert source.is_live is True
            assert source.max_frame_age_sec == pytest.approx(0.150)
            assert packet is not None
            assert packet.frame_index == 1
            assert np.all(packet.image == 255)
            assert source.read_frame() is None

    def test_live_latest_frame_is_dropped_when_stale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        capture = _FakeLiveVideoCapture([np.zeros((48, 64, 3), dtype=np.uint8)])
        monkeypatch.setattr("src.io.video_source.cv2.VideoCapture", lambda _: capture)

        with OpenCVVideoSource(
            "rtsp://example/live", max_frame_age_sec=0.01
        ) as source:
            self._wait_until_stream_finished(source)
            time.sleep(0.02)

            assert source.is_stale is True
            assert source.read_frame() is None

    def test_disabled_age_filter_and_offline_file_bypass(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        live_capture = _FakeLiveVideoCapture(
            [np.zeros((48, 64, 3), dtype=np.uint8)]
        )
        monkeypatch.setattr(
            "src.io.video_source.cv2.VideoCapture", lambda _: live_capture
        )
        with OpenCVVideoSource(
            "rtsp://example/live", max_frame_age_sec=None
        ) as source:
            self._wait_until_stream_finished(source)
            time.sleep(0.02)
            assert source.is_stale is False
            assert source.read_frame() is not None

        video_path = tmp_path / "offline.mp4"
        video_path.touch()
        file_capture = _FakeLiveVideoCapture(
            [np.zeros((48, 64, 3), dtype=np.uint8)]
        )
        monkeypatch.setattr(
            "src.io.video_source.cv2.VideoCapture", lambda _: file_capture
        )
        with OpenCVVideoSource(video_path, max_frame_age_sec=0.0) as source:
            assert source.is_live is False
            assert source.read_frame() is not None

    @pytest.mark.parametrize("max_age", [-0.01, float("nan"), float("inf"), True])
    def test_invalid_max_frame_age_is_rejected(
        self, max_age: float
    ) -> None:
        with pytest.raises(ConfigurationError, match="max_frame_age_sec"):
            OpenCVVideoSource(
                "rtsp://example/live", max_frame_age_sec=max_age
            )


class TestProbeCLI:
    def test_cli_defaults_and_explicit_hex_throttle(self) -> None:
        defaults = parse_args([])
        assert defaults.ip == "172.16.11.1"
        assert defaults.port == 23458
        assert defaults.rtsp == "rtsp://172.16.11.1/live/ch00_1"
        assert defaults.trim == -16
        assert defaults.max_throttle == 160
        assert defaults.max_frame_age_sec == pytest.approx(0.150)
        assert parse_args(["--max-throttle", "0x89"]).max_throttle == 0x89
        assert parse_args(["--max-frame-age-sec", "none"]).max_frame_age_sec is None

    @pytest.mark.parametrize(
        "arguments",
        [
            ["--trim", "64"],
            ["--trim", "-65"],
            ["--max-throttle", "256"],
            ["--record-sec", "-1"],
            ["--record-sec", "nan"],
            ["--record-sec", "inf"],
            ["--max-frame-age-sec", "-0.01"],
            ["--port", "0"],
            ["--port", "65536"],
            ["--ip", " "],
            ["--rtsp", " "],
            ["--invert-throttle"],
        ],
    )
    def test_cli_rejects_invalid_calibration_arguments(
        self, arguments: list[str]
    ) -> None:
        with pytest.raises(SystemExit):
            parse_args(arguments)

    def test_cleanup_attempts_remaining_resources_after_a_failure(self) -> None:
        calls: list[str] = []

        def fail_emergency_stop() -> None:
            calls.append("stop")
            raise OSError("simulated stop failure")

        def close_actuator() -> None:
            calls.append("actuator")

        def release_writer() -> None:
            calls.append("writer")

        failures = _run_cleanup_actions(
            [
                ("emergency stop", fail_emergency_stop),
                ("actuator close", close_actuator),
                ("writer release", release_writer),
            ]
        )
        assert calls == ["stop", "actuator", "writer"]
        assert len(failures) == 1
        assert failures[0][0] == "emergency stop"
        assert isinstance(failures[0][1], OSError)
