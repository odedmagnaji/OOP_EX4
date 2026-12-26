"""Tech FPV Car UDP control protocol, packet builder, and heartbeat actuator."""

from __future__ import annotations

from dataclasses import dataclass
import math
import socket
import threading
import time
from typing import ClassVar, Protocol

from src.core.exceptions import (
    ActuatorConnectionError,
    ConfigurationError,
    InvalidControlCommandError,
)
from src.core.interfaces import VehicleActuator
from src.core.models import ControlCommand


class _DatagramSocket(Protocol):
    """Minimal duck-typed UDP socket protocol for dependency injection."""

    def sendto(self, data: bytes, address: tuple[str, int]) -> int: ...

    def close(self) -> None: ...


def _validate_int_range(
    value: int, name: str, *, min_value: int, max_value: int
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an int, got {type(value).__name__}.")
    if value < min_value or value > max_value:
        raise ConfigurationError(
            f"{name} must be in [{min_value}, {max_value}], got {value}."
        )
    return value


def _validate_finite_float(
    value: float,
    name: str,
    *,
    allow_zero: bool,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(
            f"{name} must be numeric, got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ConfigurationError(f"{name} must be finite, got {numeric}.")
    if allow_zero:
        if numeric < 0.0:
            raise ConfigurationError(f"{name} must be >= 0.0, got {numeric}.")
    elif numeric <= 0.0:
        raise ConfigurationError(f"{name} must be > 0.0, got {numeric}.")
    if max_value is not None and numeric > max_value:
        raise ConfigurationError(f"{name} must be <= {max_value}, got {numeric}.")
    return numeric


_DEFAULT_REVERSE_MIN_OFFSET: int = 18
_DEFAULT_REVERSE_MAX_OFFSET: int = 32

@dataclass(frozen=True, slots=True)
class TechFPVCarConfig:
    """Validated hardware protocol and calibration settings for Tech FPV Car.

    Reverse throttle bytes sit on the opposite side of ``throttle_stop`` from
    the forward bytes. ``throttle_min_reverse`` is the deadzone edge used for
    the gentlest reverse command and ``throttle_max_reverse`` the byte used
    for full reverse. When left as ``None`` they resolve to ``throttle_stop -
    18`` and ``throttle_stop - 32`` (``110`` and ``96`` for the default stop of
    ``128``), mirrored above ``throttle_stop`` when ``invert_throttle`` is True.
    """

    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"
    # Trimmed neutral at 112 with steering_min=32 / steering_max=192 gives
    # symmetric 80 left / 80 right byte steps for full turning authority.
    steering_center: int = 0x70
    steering_min: int = 0x20
    steering_max: int = 0xC0
    invert_steering: bool = False
    throttle_stop: int = 0x80
    throttle_min_forward: int = 146
    throttle_max_forward: int = 160
    invert_throttle: bool = False
    throttle_min_reverse: int | None = None
    throttle_max_reverse: int | None = None
    heartbeat_interval_sec: float = 0.025
    stop_burst_count: int = 10
    stop_burst_interval_sec: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.car_ip, str) or not self.car_ip.strip():
            raise ConfigurationError("car_ip must be a non-empty string.")
        if not isinstance(self.rtsp_url, str) or not self.rtsp_url.strip():
            raise ConfigurationError("rtsp_url must be a non-empty string.")

        _validate_int_range(
            self.control_port, "control_port", min_value=1, max_value=65535
        )
        sc = _validate_int_range(
            self.steering_center, "steering_center", min_value=0, max_value=255
        )
        smin = _validate_int_range(
            self.steering_min, "steering_min", min_value=0, max_value=255
        )
        smax = _validate_int_range(
            self.steering_max, "steering_max", min_value=0, max_value=255
        )
        if not (smin < sc < smax):
            raise ConfigurationError(
                f"Must satisfy steering_min ({smin}) < steering_center ({sc}) "
                f"< steering_max ({smax})."
            )

        if not isinstance(self.invert_steering, bool):
            raise ConfigurationError("invert_steering must be a bool.")
        if not isinstance(self.invert_throttle, bool):
            raise ConfigurationError("invert_throttle must be a bool.")

        tstop = _validate_int_range(
            self.throttle_stop, "throttle_stop", min_value=0, max_value=255
        )
        tmin = _validate_int_range(
            self.throttle_min_forward,
            "throttle_min_forward",
            min_value=128,
            max_value=190,
        )
        tmax = _validate_int_range(
            self.throttle_max_forward,
            "throttle_max_forward",
            min_value=0,
            max_value=255,
        )
        if not self.invert_throttle:
            if not (tstop <= tmin <= tmax):
                raise ConfigurationError(
                    f"When invert_throttle is False, must satisfy throttle_stop ({tstop}) "
                    f"<= throttle_min_forward ({tmin}) <= throttle_max_forward ({tmax})."
                )
        else:
            if not (tstop >= tmin >= tmax):
                raise ConfigurationError(
                    f"When invert_throttle is True, must satisfy throttle_stop ({tstop}) "
                    f">= throttle_min_forward ({tmin}) >= throttle_max_forward ({tmax})."
                )
        self._resolve_reverse_bounds(tstop)

        object.__setattr__(
            self,
            "heartbeat_interval_sec",
            _validate_finite_float(
                self.heartbeat_interval_sec,
                "heartbeat_interval_sec",
                allow_zero=False,
                max_value=1.0,
            ),
        )
        if (
            isinstance(self.stop_burst_count, bool)
            or not isinstance(self.stop_burst_count, int)
            or not 1 <= self.stop_burst_count <= 10
        ):
            raise ConfigurationError(
                f"stop_burst_count must be an int in [1, 10], got {self.stop_burst_count}."
            )
        object.__setattr__(
            self,
            "stop_burst_interval_sec",
            _validate_finite_float(
                self.stop_burst_interval_sec,
                "stop_burst_interval_sec",
                allow_zero=True,
                max_value=0.5,
            ),
        )

    def _resolve_reverse_bounds(self, throttle_stop: int) -> None:
        """Resolve default reverse bytes and validate them against ``throttle_stop``."""
        sign = 1 if self.invert_throttle else -1
        rmin = (
            throttle_stop + sign * _DEFAULT_REVERSE_MIN_OFFSET
            if self.throttle_min_reverse is None
            else self.throttle_min_reverse
        )
        rmax = (
            throttle_stop + sign * _DEFAULT_REVERSE_MAX_OFFSET
            if self.throttle_max_reverse is None
            else self.throttle_max_reverse
        )
        rmin = _validate_int_range(
            rmin, "throttle_min_reverse", min_value=0, max_value=255
        )
        rmax = _validate_int_range(
            rmax, "throttle_max_reverse", min_value=0, max_value=255
        )
        if not self.invert_throttle:
            if not (rmax <= rmin < throttle_stop):
                raise ConfigurationError(
                    f"When invert_throttle is False, must satisfy throttle_max_reverse "
                    f"({rmax}) <= throttle_min_reverse ({rmin}) < throttle_stop "
                    f"({throttle_stop})."
                )
        elif not (throttle_stop < rmin <= rmax):
            raise ConfigurationError(
                f"When invert_throttle is True, must satisfy throttle_stop "
                f"({throttle_stop}) < throttle_min_reverse ({rmin}) <= "
                f"throttle_max_reverse ({rmax})."
            )
        object.__setattr__(self, "throttle_min_reverse", rmin)
        object.__setattr__(self, "throttle_max_reverse", rmax)

    @property
    def reverse_throttle_bounds(self) -> tuple[int, int]:
        """Return resolved ``(throttle_min_reverse, throttle_max_reverse)`` bytes."""
        rmin = self.throttle_min_reverse
        rmax = self.throttle_max_reverse
        if rmin is None or rmax is None:
            raise ConfigurationError("Reverse throttle bounds are unresolved.")
        return (rmin, rmax)


class TechFPVPacketBuilder:
    """Builds 16-byte Tech FPV Car UDP control packets with XOR checksum."""

    BASE_PACKET: ClassVar[bytes] = bytes.fromhex(
        "ca47d500000000006680808000008099"
    )

    def __init__(self, config: TechFPVCarConfig | None = None) -> None:
        """Initialize the packet builder with ``config``."""
        if config is not None and not isinstance(config, TechFPVCarConfig):
            raise ConfigurationError(
                "config must be an instance of TechFPVCarConfig."
            )
        self._config = config if config is not None else TechFPVCarConfig()

    @property
    def config(self) -> TechFPVCarConfig:
        """Return the ``TechFPVCarConfig`` used by this builder."""
        return self._config

    def build_raw(self, steering: int, throttle: int) -> bytes:
        """Build a 16-byte UDP packet for raw ``steering`` and ``throttle`` bytes."""
        s = _validate_int_range(
            steering, "steering", min_value=0, max_value=255
        )
        t = _validate_int_range(
            throttle, "throttle", min_value=0, max_value=255
        )
        pkt = bytearray(self.BASE_PACKET)
        pkt[9] = s
        pkt[10] = t
        pkt[14] = pkt[9] ^ pkt[10] ^ pkt[11]
        return bytes(pkt)

    def command_to_bytes(self, command: ControlCommand) -> tuple[int, int]:
        """Map a bounded ``ControlCommand`` to ``(steering, throttle)`` bytes.

        ``speed == 0`` maps exactly to ``throttle_stop``; positive speeds scale
        from ``throttle_min_forward`` to ``throttle_max_forward``; negative
        (explicit reverse) speeds scale from ``throttle_min_reverse`` to
        ``throttle_max_reverse`` so reverse always skips the ESC deadzone.
        """
        if not isinstance(command, ControlCommand):
            raise InvalidControlCommandError(
                f"command must be a ControlCommand, got {type(command).__name__}."
            )

        cfg = self._config
        u = (command.wheel - 50.0) / 50.0
        if cfg.invert_steering:
            u = -u

        if u == 0.0:
            steer = cfg.steering_center
        elif u < 0.0:
            steer = round(cfg.steering_center + u * (cfg.steering_center - cfg.steering_min))
        else:
            steer = round(cfg.steering_center + u * (cfg.steering_max - cfg.steering_center))
        steer = max(0, min(255, int(steer)))

        if command.speed == 0.0:
            throttle = cfg.throttle_stop
        elif command.speed < 0.0:
            rmin, rmax = cfg.reverse_throttle_bounds
            frac = -command.speed / 100.0
            throttle = round(rmin + frac * (rmax - rmin))
        else:
            frac = command.speed / 100.0
            throttle = round(
                cfg.throttle_min_forward
                + frac * (cfg.throttle_max_forward - cfg.throttle_min_forward)
            )
        throttle = max(0, min(255, int(throttle)))
        return (steer, throttle)

    def build(self, command: ControlCommand) -> bytes:
        """Build a 16-byte UDP packet corresponding to ``command``."""
        steer, throttle = self.command_to_bytes(command)
        return self.build_raw(steer, throttle)

    def build_stop(self) -> bytes:
        """Build the neutral stop packet ``(steering_center, throttle_stop)``."""
        return self.build_raw(
            self._config.steering_center, self._config.throttle_stop
        )


class TechFPVActuator(VehicleActuator):
    """Thread-safe UDP ``VehicleActuator`` with 20 Hz heartbeat for Tech FPV Car."""

    def __init__(
        self,
        config: TechFPVCarConfig | None = None,
        *,
        sock: _DatagramSocket | None = None,
        auto_start: bool = True,
    ) -> None:
        """Initialize UDP transport, packet builder, and optional heartbeat thread."""
        self._config: TechFPVCarConfig = (
            config if config is not None else TechFPVCarConfig()
        )
        if not isinstance(self._config, TechFPVCarConfig):
            raise ConfigurationError(
                "config must be an instance of TechFPVCarConfig."
            )
        self._builder = TechFPVPacketBuilder(self._config)
        self._address: tuple[str, int] = (
            self._config.car_ip,
            self._config.control_port,
        )

        self._owns_socket: bool = sock is None
        self._sock: _DatagramSocket = (
            sock
            if sock is not None
            else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        )

        self._lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._current_packet: bytes = self._builder.build_stop()
        self._last_command: ControlCommand | None = None
        self._last_error: OSError | None = None
        self._closing: bool = False
        self._closed: bool = False

        if auto_start:
            self.start()

    @property
    def config(self) -> TechFPVCarConfig:
        """Return the ``TechFPVCarConfig`` for this actuator."""
        return self._config

    @property
    def packet_builder(self) -> TechFPVPacketBuilder:
        """Return the ``TechFPVPacketBuilder`` used by this actuator."""
        return self._builder

    @property
    def last_command(self) -> ControlCommand | None:
        """Most recent ``ControlCommand`` applied (or stop command)."""
        with self._lock:
            return self._last_command

    @property
    def last_error(self) -> OSError | None:
        """Most recent ``OSError`` encountered by the heartbeat loop, if any."""
        with self._lock:
            return self._last_error

    @property
    def is_closed(self) -> bool:
        """Return True after ``close()`` has completed."""
        with self._lock:
            return self._closed

    def update_config(self, config: TechFPVCarConfig) -> None:
        """Thread-safely update calibration and throttle limits on a live actuator."""
        if not isinstance(config, TechFPVCarConfig):
            raise ConfigurationError(
                "config must be an instance of TechFPVCarConfig."
            )
        builder = TechFPVPacketBuilder(config)
        with self._lock:
            if self._closed or self._closing:
                raise ActuatorConnectionError(
                    "Cannot update_config on a closing or closed TechFPVActuator."
                )
            self._config = config
            self._builder = builder
            self._address = (config.car_ip, config.control_port)
            if self._last_command is not None:
                self._current_packet = builder.build(self._last_command)
            else:
                self._current_packet = builder.build_stop()

    def start(self) -> None:
        """Start the background 20 Hz UDP heartbeat thread if not already running."""
        with self._lock:
            if self._closed or self._closing:
                raise ActuatorConnectionError(
                    "Cannot start a closing or closed TechFPVActuator."
                )
            if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._heartbeat_loop,
                name="tech-fpv-heartbeat",
                daemon=True,
            )
            self._heartbeat_thread = thread
            thread.start()

    def apply_command(self, command: ControlCommand) -> None:
        """Send ``command`` immediately over UDP and update the heartbeat payload."""
        if not isinstance(command, ControlCommand):
            raise InvalidControlCommandError(
                f"command must be a ControlCommand, got {type(command).__name__}."
            )
        pkt = self._builder.build(command)
        with self._lock:
            if self._closed or self._closing:
                raise ActuatorConnectionError(
                    "Cannot apply_command to a closing or closed TechFPVActuator."
                )
            self._current_packet = pkt
            self._last_command = command
            try:
                self._sock.sendto(pkt, self._address)
            except OSError as exc:
                self._last_error = exc
                raise ActuatorConnectionError(
                    f"Failed to send UDP command to {self._address}: {exc}"
                ) from exc
        self.start()

    def emergency_stop(self) -> None:
        """Immediately broadcast neutral stop packet ``(steering_center, throttle_stop)``."""
        stop_pkt = self._builder.build_stop()
        with self._lock:
            self._current_packet = stop_pkt
            self._last_command = ControlCommand.stop()
            if self._closed:
                return
            try:
                self._sock.sendto(stop_pkt, self._address)
            except OSError as exc:
                self._last_error = exc

    def stop(self) -> None:
        """Stop heartbeat, send stop-burst packets, and release owned socket."""
        self.close()

    def close(self) -> None:
        """Idempotently stop heartbeat, send stop burst, and close owned socket."""
        with self._lock:
            if self._closed:
                return
            self._closing = True
            thread = self._heartbeat_thread
            self._stop_event.set()

        if thread is not None and thread.is_alive():
            timeout = max(0.5, 4.0 * self._config.heartbeat_interval_sec)
            thread.join(timeout=timeout)

        stop_pkt = self._builder.build_stop()
        with self._lock:
            if self._closed:
                return
            self._current_packet = stop_pkt
            self._last_command = ControlCommand.stop()
            for idx in range(self._config.stop_burst_count):
                try:
                    self._sock.sendto(stop_pkt, self._address)
                except OSError as exc:
                    self._last_error = exc
                    break
                if (
                    idx + 1 < self._config.stop_burst_count
                    and self._config.stop_burst_interval_sec > 0.0
                ):
                    time.sleep(self._config.stop_burst_interval_sec)

            if self._owns_socket:
                try:
                    self._sock.close()
                except OSError as exc:
                    self._last_error = exc
            self._closed = True
            self._closing = False
            self._heartbeat_thread = None

    def _heartbeat_loop(self) -> None:
        """Periodically re-transmit the latest UDP control packet at 20 Hz."""
        interval = self._config.heartbeat_interval_sec
        while not self._stop_event.wait(interval):
            with self._lock:
                if self._closed:
                    break
                pkt = self._current_packet
                try:
                    self._sock.sendto(pkt, self._address)
                except OSError as exc:
                    self._last_error = exc
