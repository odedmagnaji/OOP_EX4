"""Kinematic bicycle model for simulating mini RC car motion."""

from __future__ import annotations

import math

from src.core.exceptions import ConfigurationError, SimulationBoundsError
from src.core.models import ControlCommand, VehicleState


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ConfigurationError(f"{name} must be finite and > 0, got {numeric}.")
    return numeric


def _validate_non_negative_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ConfigurationError(f"{name} must be finite and >= 0, got {numeric}.")
    return numeric


class BicycleKinematicsModel:
    """2D kinematic bicycle model calibrated for an indoor mini RC car.

    Maps ``ControlCommand(wheel, speed)`` where ``wheel=50`` is straight,
    ``wheel > 50`` steers right (clockwise, decreasing ``heading_rad``),
    and ``wheel < 50`` steers left (counter-clockwise, increasing ``heading_rad``).
    """

    def __init__(
        self,
        wheelbase_m: float = 0.12,
        max_steering_rad: float = math.radians(28.0),
        max_speed_mps: float = 2.0,
        steering_tau_sec: float = 0.04,
        speed_tau_sec: float = 0.08,
    ) -> None:
        """Initialize vehicle physical and actuator-response parameters.

        Args:
            wheelbase_m: Axle-to-axle wheelbase in meters (``> 0``).
            max_steering_rad: Maximum front-wheel steering angle in radians in ``(0, pi/2)``.
            max_speed_mps: Maximum forward velocity at ``speed=100%`` in m/s (``> 0``).
            steering_tau_sec: First-order servo lag time constant in seconds (``>= 0``).
            speed_tau_sec: First-order motor inertia lag time constant in seconds (``>= 0``).
        """
        self.wheelbase_m = _validate_positive_finite(wheelbase_m, "wheelbase_m")
        self.max_steering_rad = _validate_positive_finite(
            max_steering_rad, "max_steering_rad"
        )
        if self.max_steering_rad >= math.pi / 2.0:
            raise ConfigurationError(
                f"max_steering_rad must be < pi/2, got {self.max_steering_rad}."
            )
        self.max_speed_mps = _validate_positive_finite(max_speed_mps, "max_speed_mps")
        self.steering_tau_sec = _validate_non_negative_finite(
            steering_tau_sec, "steering_tau_sec"
        )
        self.speed_tau_sec = _validate_non_negative_finite(
            speed_tau_sec, "speed_tau_sec"
        )

    @staticmethod
    def normalize_angle(angle_rad: float) -> float:
        """Wrap any angle in radians to the canonical ``[-pi, pi]`` range."""
        if not math.isfinite(angle_rad):
            raise SimulationBoundsError(f"angle_rad must be finite, got {angle_rad}.")
        wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
        if wrapped == -math.pi and angle_rad > 0.0:
            return math.pi
        return wrapped

    def command_to_targets(self, command: ControlCommand) -> tuple[float, float]:
        """Convert a ``ControlCommand`` into ``(target_steering_rad, target_velocity_mps)``."""
        # wheel > 50 turns right -> clockwise rotation -> negative steering angle
        target_steering_rad = -command.normalized_steering * self.max_steering_rad
        target_velocity_mps = command.normalized_throttle * self.max_speed_mps
        return (target_steering_rad, target_velocity_mps)

    def step(
        self,
        state: VehicleState,
        command: ControlCommand,
        dt_sec: float,
    ) -> VehicleState:
        """Advance ``state`` by ``dt_sec`` seconds under ``command`` using RK2 midpoint integration.

        Raises:
            SimulationBoundsError: If ``dt_sec`` is non-positive or non-finite.
        """
        if isinstance(dt_sec, bool) or not isinstance(dt_sec, (int, float)):
            raise SimulationBoundsError(
                f"dt_sec must be numeric, got {type(dt_sec).__name__}."
            )
        dt = float(dt_sec)
        if not math.isfinite(dt) or dt <= 0.0:
            raise SimulationBoundsError(f"dt_sec must be finite and > 0, got {dt}.")

        target_steer, target_speed = self.command_to_targets(command)
        new_steer = self._apply_lag(
            state.steering_angle_rad, target_steer, dt, self.steering_tau_sec
        )
        new_speed = self._apply_lag(
            state.velocity_mps, target_speed, dt, self.speed_tau_sec
        )

        # Average velocity and steering over the step for second-order midpoint accuracy
        mid_speed = 0.5 * (state.velocity_mps + new_speed)
        mid_steer = 0.5 * (state.steering_angle_rad + new_steer)
        angular_vel = (mid_speed / self.wheelbase_m) * math.tan(mid_steer)

        mid_heading = state.heading_rad + 0.5 * angular_vel * dt
        new_x = state.x + mid_speed * math.cos(mid_heading) * dt
        new_y = state.y + mid_speed * math.sin(mid_heading) * dt
        new_heading = self.normalize_angle(state.heading_rad + angular_vel * dt)

        return VehicleState(
            x=new_x,
            y=new_y,
            heading_rad=new_heading,
            velocity_mps=max(0.0, new_speed),
            steering_angle_rad=new_steer,
            timestamp_sec=state.timestamp_sec + dt,
            laps_completed=state.laps_completed,
            off_track_frames=state.off_track_frames,
            is_on_track=state.is_on_track,
        )

    @staticmethod
    def _apply_lag(
        current: float, target: float, dt_sec: float, tau_sec: float
    ) -> float:
        if tau_sec <= 0.0:
            return target
        alpha = 1.0 - math.exp(-dt_sec / tau_sec)
        return current + alpha * (target - current)
