"""Video/camera I/O, CSV telemetry logging, and dry-run actuators."""

from src.io.actuators import NullActuator
from src.io.recorder import RaceSessionRecorder
from src.io.video_source import OpenCVVideoSource

__all__ = [
    "NullActuator",
    "OpenCVVideoSource",
    "RaceSessionRecorder",
]
