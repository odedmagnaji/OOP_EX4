"""Dry-run ``VehicleActuator`` implementation for offline video replay."""

from __future__ import annotations

from src.core.exceptions import ActuatorConnectionError, InvalidControlCommandError
from src.core.interfaces import VehicleActuator
from src.core.models import ControlCommand


class NullActuator(VehicleActuator):
    """No-op actuator for dry-run evaluation on recorded videos without hardware.

    Records the last dispatched command, tracks emergency-stop invocations,
    and respects closed-state lifecycle rules.
    """

    def __init__(self) -> None:
        """Initialize an empty dry-run actuator."""
        self._last_command: ControlCommand | None = None
        self._commands_applied: int = 0
        self._emergency_stop_count: int = 0
        self._closed: bool = False

    @property
    def last_command(self) -> ControlCommand | None:
        """Most recent ``ControlCommand`` applied (or stop command)."""
        return self._last_command

    @property
    def commands_applied(self) -> int:
        """Total number of ``apply_command`` calls received."""
        return self._commands_applied

    @property
    def emergency_stop_count(self) -> int:
        """Number of times ``emergency_stop`` has been triggered."""
        return self._emergency_stop_count

    @property
    def is_closed(self) -> bool:
        """Return True after ``close`` has been called."""
        return self._closed

    def apply_command(self, command: ControlCommand) -> None:
        """Validate and record ``command`` without contacting physical hardware."""
        if self._closed:
            raise ActuatorConnectionError("Cannot apply_command to a closed NullActuator.")
        if not isinstance(command, ControlCommand):
            raise InvalidControlCommandError(
                f"command must be a ControlCommand, got {type(command).__name__}."
            )
        self._last_command = command
        self._commands_applied += 1

    def emergency_stop(self) -> None:
        """Record a neutral emergency-stop command (``wheel=50.0, speed=0.0``)."""
        self._last_command = ControlCommand.stop()
        self._emergency_stop_count += 1

    def close(self) -> None:
        """Close the actuator idempotently."""
        self._closed = True
