"""Core domain models, abstract interfaces, and custom exceptions."""

from src.core.exceptions import (
    ActuatorConnectionError,
    ConfigurationError,
    InvalidControlCommandError,
    InvalidFrameError,
    LaneDetectionError,
    MediaIOError,
    RCControlError,
    SimulationBoundsError,
)
from src.core.interfaces import (
    DrivingController,
    FrameRenderer,
    FrameSource,
    LaneDetector,
    TelemetrySink,
    VehicleActuator,
)
from src.core.models import (
    ControlCommand,
    FramePacket,
    LaneGeometry,
    RaceMetrics,
    VehicleState,
)

__all__ = [
    "ActuatorConnectionError",
    "ConfigurationError",
    "ControlCommand",
    "DrivingController",
    "FramePacket",
    "FrameRenderer",
    "FrameSource",
    "InvalidControlCommandError",
    "InvalidFrameError",
    "LaneDetectionError",
    "LaneDetector",
    "LaneGeometry",
    "MediaIOError",
    "RCControlError",
    "RaceMetrics",
    "SimulationBoundsError",
    "TelemetrySink",
    "VehicleActuator",
    "VehicleState",
]
