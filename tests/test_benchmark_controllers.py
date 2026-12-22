"""Focused tests for the latency benchmark helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.interfaces import VehicleActuator
from src.core.models import ControlCommand
from scripts.benchmark_controllers import (
    FifoLatencyActuator,
    _write_csv,
    run_benchmark,
)


class _RecordingActuator(VehicleActuator):
    def __init__(self) -> None:
        self.commands: list[ControlCommand] = []
        self.emergency_stops = 0
        self.closed = False

    def apply_command(self, command: ControlCommand) -> None:
        self.commands.append(command)

    def emergency_stop(self) -> None:
        self.emergency_stops += 1

    def close(self) -> None:
        self.closed = True


def test_fifo_latency_actuator_delays_commands_by_exact_frame_count() -> None:
    underlying = _RecordingActuator()
    actuator = FifoLatencyActuator(underlying, delay_frames=2)
    commands = [
        ControlCommand(
            wheel=50.0 + index,
            speed=40.0 + index,
            frame_index=index,
            timestamp_sec=index / 20.0,
        )
        for index in range(4)
    ]

    for command in commands:
        actuator.apply_command(command)

    assert [command.speed for command in underlying.commands] == [
        0.0,
        0.0,
        40.0,
        41.0,
    ]
    assert underlying.commands[2] == commands[0]
    assert underlying.commands[3] == commands[1]


def test_benchmark_smoke_and_csv_output_stay_under_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = run_benchmark(
        track_presets=("lab_pink",),
        latency_conditions_ms=(0,),
        controller_names=("PID", "Pure Pursuit"),
        max_sim_sec=0.1,
    )

    assert len(results) == 2
    assert {result.controller for result in results} == {"PID", "Pure Pursuit"}
    assert all(result.track == "lab_pink" for result in results)
    assert all(result.latency_ms == 0 for result in results)
    assert all(result.total_frames > 0 for result in results)

    from scripts import benchmark_controllers

    output_root = tmp_path / "outputs"
    monkeypatch.setattr(benchmark_controllers, "_REPO_ROOT", tmp_path)
    csv_path = _write_csv(results, Path("outputs") / "smoke.csv")
    assert csv_path == output_root / "smoke.csv"
    assert csv_path.is_file()
