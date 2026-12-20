"""FPV car simulator matching physical track geometry and camera perspective."""

from src.sim.fpv_camera import FPVCameraRenderer
from src.sim.presets import (
    LabControlProfile,
    TechFPVSimProfile,
    create_lab_pipeline,
)
from src.sim.simulator import AutonomousSimRunner, FPVSimulator
from src.sim.track import RaceTrackMap

__all__ = [
    "AutonomousSimRunner",
    "FPVCameraRenderer",
    "FPVSimulator",
    "LabControlProfile",
    "RaceTrackMap",
    "TechFPVSimProfile",
    "create_lab_pipeline",
]
