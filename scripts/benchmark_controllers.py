"""Compare lab-track PID and Pure Pursuit controllers under FIFO command latency.

Run from the repository root with ``python scripts/benchmark_controllers.py``.
Optional CSV output is restricted to ``outputs/``, which is git-ignored.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from collections import deque
from collections.abc import Sequence
from typing import Literal

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.control import PurePursuitController
from src.core.exceptions import ConfigurationError, InvalidControlCommandError
from src.core.interfaces import VehicleActuator
from src.core.models import ControlCommand
from src.engine import RaceEngine
from src.sim import FPVCameraRenderer, FPVSimulator, RaceTrackMap
from src.sim.presets import (
    LabControlProfile,
    TechFPVSimProfile,
    create_lab_pipeline,
)

TRACK_PRESETS: tuple[str, str, str] = (
    "lab_pink",
    "lab_white_1",
    "lab_white_2",
)
LATENCY_FRAMES: dict[int, int] = {0: 0, 150: 3, 200: 4}
CONTROLLER_NAMES: tuple[str, str] = ("PID", "Pure Pursuit")
FRAME_SIZE: tuple[int, int] = (320, 240)
FPS: float = 20.0
WHEELBASE_M: float = 0.044
MAX_STEERING_DEG: float = 19.0
MAX_SIM_SEC: float = 25.0

ControllerName = Literal["PID", "Pure Pursuit"]


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """One controller/track/latency result; lap_time_sec is the first lap or None."""

    track: str
    latency_ms: int
    controller: str
    laps: int
    lap_time_sec: float | None
    mean_abs_lateral_offset: float
    max_abs_lateral_offset: float
    off_track_frames: int
    total_frames: int


class FifoLatencyActuator(VehicleActuator):
    """Apply each control command after a fixed number of FIFO frame delays."""

    def __init__(
        self, actuator: VehicleActuator, *, delay_frames: int = 0
    ) -> None:
        """Create a FIFO wrapper; zero frames dispatches commands immediately.

        Args:
            actuator: The actuator receiving commands after the configured delay.
            delay_frames: Number of fixed-rate simulator frames to queue.

        Raises:
            ConfigurationError: If the actuator or delay is invalid.
        """
        if not isinstance(actuator, VehicleActuator):
            raise ConfigurationError("actuator must implement VehicleActuator.")
        if (
            isinstance(delay_frames, bool)
            or not isinstance(delay_frames, int)
            or delay_frames < 0
        ):
            raise ConfigurationError("delay_frames must be a non-negative integer.")
        self._actuator: VehicleActuator = actuator
        self._delay_frames: int = delay_frames
        self._pending: deque[ControlCommand] = deque(
            ControlCommand.stop() for _ in range(delay_frames)
        )
        self._last_submitted_frame_index: int = -1

    @property
    def delay_frames(self) -> int:
        """Number of frame intervals applied as command latency."""
        return self._delay_frames

    def apply_command(self, command: ControlCommand) -> None:
        """Dispatch the oldest queued command and append the current command."""
        if not isinstance(command, ControlCommand):
            raise InvalidControlCommandError("command must be a ControlCommand.")
        if (
            command.wheel == 50.0
            and command.speed == 0.0
            and command.frame_index == self._last_submitted_frame_index
        ):
            return
        self._last_submitted_frame_index = command.frame_index
        if self._delay_frames == 0:
            self._actuator.apply_command(command)
            return
        delayed_command = self._pending.popleft()
        self._pending.append(command)
        self._actuator.apply_command(delayed_command)

    def emergency_stop(self) -> None:
        """Clear delayed commands and immediately stop the wrapped actuator."""
        self._pending.clear()
        self._actuator.emergency_stop()

    def close(self) -> None:
        """Close the wrapped actuator."""
        self._actuator.close()


def _run_trial(
    *,
    track_preset: str,
    latency_ms: int,
    controller_name: ControllerName,
    max_sim_sec: float,
) -> BenchmarkResult:
    """Build and run one calibrated 320x240, 20 FPS simulator benchmark."""
    if latency_ms not in LATENCY_FRAMES:
        raise ConfigurationError(
            f"latency_ms must be one of {tuple(LATENCY_FRAMES)}, got {latency_ms}."
        )
    if (
        isinstance(max_sim_sec, bool)
        or not isinstance(max_sim_sec, (int, float))
        or not math.isfinite(float(max_sim_sec))
        or float(max_sim_sec) <= 0.0
    ):
        raise ConfigurationError("max_sim_sec must be finite and > 0.0.")

    profile = LabControlProfile()
    camera_profile = TechFPVSimProfile()
    track = RaceTrackMap(track_preset=track_preset, distractors=True)
    camera = FPVCameraRenderer.from_tech_fpv(
        track,
        profile=camera_profile,
        frame_size=FRAME_SIZE,
    )
    _, detector, pid_controller, renderer, kinematics = create_lab_pipeline(
        frame_size=FRAME_SIZE,
        profile=profile,
    )
    if controller_name == "PID":
        controller = pid_controller
    else:
        controller = PurePursuitController(
            image_width=float(profile.bev_size[0]),
            image_height=float(profile.bev_size[1]),
            meters_per_pixel=profile.lane_width_m / profile.bev_lane_width_px,
            wheelbase_m=WHEELBASE_M,
            max_steering_rad=math.radians(MAX_STEERING_DEG),
            lookahead_ratio=profile.lookahead_ratio,
            min_speed=profile.min_speed,
            max_speed=profile.max_speed,
            curvature_speed_gain=0.35,
        )

    if (
        not math.isclose(kinematics.wheelbase_m, WHEELBASE_M, abs_tol=1e-12)
        or not math.isclose(
            kinematics.max_steering_rad,
            math.radians(MAX_STEERING_DEG),
            abs_tol=1e-12,
        )
    ):
        raise ConfigurationError("Lab kinematics do not match benchmark calibration.")

    simulator = FPVSimulator(
        track=track,
        camera=camera,
        kinematics=kinematics,
        fps=FPS,
        max_sim_sec=float(max_sim_sec),
    )
    actuator = FifoLatencyActuator(
        simulator, delay_frames=LATENCY_FRAMES[latency_ms]
    )
    engine = RaceEngine(
        source=simulator,
        detector=detector,
        controller=controller,
        actuator=actuator,
        renderer=renderer,
        max_frames=max(1, int(round(float(max_sim_sec) * FPS))),
        stop_condition=lambda: simulator.state.laps_completed >= 1,
    )
    session = engine.run()
    lap_times = simulator.lap_times_sec
    return BenchmarkResult(
        track=track_preset,
        latency_ms=latency_ms,
        controller=controller_name,
        laps=simulator.state.laps_completed,
        lap_time_sec=lap_times[0] if lap_times else None,
        mean_abs_lateral_offset=session.metrics.mean_abs_lateral_offset,
        max_abs_lateral_offset=session.metrics.max_abs_lateral_offset,
        off_track_frames=simulator.state.off_track_frames,
        total_frames=session.metrics.total_frames,
    )


def run_benchmark(
    *,
    track_presets: Sequence[str] = TRACK_PRESETS,
    latency_conditions_ms: Sequence[int] = (0, 150, 200),
    controller_names: Sequence[ControllerName] = CONTROLLER_NAMES,
    max_sim_sec: float = MAX_SIM_SEC,
) -> list[BenchmarkResult]:
    """Run every selected track/controller/latency combination in order."""
    if not track_presets:
        raise ConfigurationError("At least one track preset is required.")
    if not latency_conditions_ms:
        raise ConfigurationError("At least one latency condition is required.")
    if not controller_names:
        raise ConfigurationError("At least one controller is required.")
    if any(track not in TRACK_PRESETS for track in track_presets):
        raise ConfigurationError(f"track_presets must be selected from {TRACK_PRESETS}.")
    if any(name not in CONTROLLER_NAMES for name in controller_names):
        raise ConfigurationError(
            f"controller_names must be selected from {CONTROLLER_NAMES}."
        )
    if any(
        isinstance(latency, bool)
        or not isinstance(latency, int)
        or latency not in LATENCY_FRAMES
        for latency in latency_conditions_ms
    ):
        raise ConfigurationError(
            f"latency_conditions_ms must be selected from {tuple(LATENCY_FRAMES)}."
        )
    return [
        _run_trial(
            track_preset=track,
            latency_ms=latency_ms,
            controller_name=controller,
            max_sim_sec=max_sim_sec,
        )
        for track in track_presets
        for latency_ms in latency_conditions_ms
        for controller in controller_names
    ]


def _format_table(results: Sequence[BenchmarkResult]) -> str:
    """Format benchmark results as a fixed-width terminal table."""
    fields = (
        "track",
        "latency_ms",
        "controller",
        "laps",
        "lap_time_sec",
        "mean_abs_lateral_offset",
        "max_abs_lateral_offset",
        "off_track_frames",
        "total_frames",
    )
    rows = []
    for result in results:
        row = asdict(result)
        row["lap_time_sec"] = (
            f"{result.lap_time_sec:.3f}" if result.lap_time_sec is not None else "-"
        )
        row["mean_abs_lateral_offset"] = f"{result.mean_abs_lateral_offset:.4f}"
        row["max_abs_lateral_offset"] = f"{result.max_abs_lateral_offset:.4f}"
        rows.append([str(row[field]) for field in fields])
    widths = [
        max(len(field), *(len(row[index]) for row in rows))
        for index, field in enumerate(fields)
    ]
    header = " | ".join(field.ljust(widths[index]) for index, field in enumerate(fields))
    divider = "-+-".join("-" * width for width in widths)
    body = [
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    ]
    return "\n".join((header, divider, *body))


def _write_csv(results: Sequence[BenchmarkResult], output_path: Path) -> Path:
    """Write benchmark rows to a CSV file within the ignored outputs directory."""
    if not results:
        raise ConfigurationError("Cannot write an empty benchmark result set.")
    outputs_dir = (_REPO_ROOT / "outputs").resolve()
    resolved = output_path if output_path.is_absolute() else _REPO_ROOT / output_path
    resolved = resolved.resolve()
    if outputs_dir not in resolved.parents:
        raise ConfigurationError("CSV output path must be inside the repository outputs/.")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)
    return resolved


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse benchmark selection and output options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACK_PRESETS, nargs="+", default=TRACK_PRESETS)
    parser.add_argument(
        "--latency-ms",
        choices=tuple(LATENCY_FRAMES),
        type=int,
        nargs="+",
        default=(0, 150, 200),
        help="Simulated FIFO latency in milliseconds (0, 150=3 frames, 200=4 frames).",
    )
    parser.add_argument(
        "--controller",
        choices=CONTROLLER_NAMES,
        nargs="+",
        default=CONTROLLER_NAMES,
    )
    parser.add_argument("--max-sim-sec", type=float, default=MAX_SIM_SEC)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table.")
    parser.add_argument(
        "--csv",
        nargs="?",
        const=Path("outputs/controller_benchmark.csv"),
        type=Path,
        help="Also write CSV under outputs/ (default: outputs/controller_benchmark.csv).",
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the selected benchmark cases and print or persist their results."""
    args = _parse_args(arguments)
    results = run_benchmark(
        track_presets=args.track,
        latency_conditions_ms=args.latency_ms,
        controller_names=args.controller,
        max_sim_sec=args.max_sim_sec,
    )
    if args.json:
        print(json.dumps([asdict(result) for result in results], indent=2))
    else:
        print(_format_table(results))
    if args.csv is not None:
        csv_path = _write_csv(results, args.csv)
        print(f"CSV written to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
