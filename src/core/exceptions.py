"""Custom exception hierarchy for the autonomous RC car control framework."""

from __future__ import annotations


class RCControlError(Exception):
    """Base exception for all domain errors in the RC autonomous framework."""


class ConfigurationError(RCControlError):
    """Raised when system, camera, geometry, or controller configuration is invalid."""


class InvalidFrameError(RCControlError):
    """Raised when an input video frame fails shape, dtype, or metadata validation."""


class InvalidControlCommandError(RCControlError):
    """Raised when wheel/speed control values or metadata are out of valid bounds."""


class MediaIOError(RCControlError):
    """Raised when reading or writing video streams, files, or telemetry fails."""


class LaneDetectionError(RCControlError):
    """Raised when lane geometry extraction or polynomial fitting fails."""


class SimulationBoundsError(RCControlError):
    """Raised when simulation state, time step, or boundary parameters are invalid."""


class ActuatorConnectionError(RCControlError):
    """Raised when communicating with a physical or remote vehicle actuator fails."""
