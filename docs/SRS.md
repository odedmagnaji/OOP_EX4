# Software Requirements Specification (SRS)
## Ex4: Real-Time Autonomous Control of Mini RC Cars

### 1. Introduction
#### 1.1 Purpose
This document specifies the functional, non-functional, interface, performance, and verification requirements for the **Autonomous RC Car Control Framework** (`oop-ex4-rc-autonomous`). The system must run reliably in a live classroom demo ("need-to-work" standard) while remaining simple and accessible for non-CS students (**KISS**).

#### 1.2 System Overview
The framework implements a modular Sense–Plan–Act pipeline:
1. **Sense (`FrameSource` + `LaneDetector`)**: Acquire FPV video frames (from file, simulator, or live camera) and extract lane centerline geometry.
2. **Plan (`DrivingController`)**: Translate lateral offset, heading error, and curvature into bounded control commands (`wheel` and `speed`).
3. **Act & Observe (`VehicleActuator` + `FrameRenderer` + `TelemetrySink`)**: Dispatch commands to the simulated or physical vehicle, render the yellow centerline and HUD overlay, and log original video, overlay video, and CSV telemetry.

---

### 2. Functional Requirements

#### FR-1: Real-Time Lane Centerline Detection
- **FR-1.1**: Given an RGB/BGR FPV frame `(H, W, 3)`, the detector shall identify left and right lane boundaries (or extrapolate from a single visible boundary using calibrated lane width) and compute the lane centerline.
- **FR-1.2**: The detector shall output a `LaneGeometry` object containing centerline coordinates, polynomial coefficients, normalized lateral offset (`[-1.0, 1.0]`), heading error (radians), and a confidence score (`[0.0, 1.0]`).

#### FR-2: Control Output Semantics
- **FR-2.1**: Control outputs shall be represented by `ControlCommand(wheel, speed, frame_index, timestamp_sec)`.
- **FR-2.2**: `wheel` shall be clamped/validated in `[0.0, 100.0]`, where `50.0` indicates straight ahead, `< 50.0` indicates left steering, and `> 50.0` indicates right steering (e.g., `55%` is slightly right of forward).
- **FR-2.3**: `speed` shall be clamped/validated in `[0.0, 100.0]` (forward motion only; reverse is not required).

#### FR-3: Visual Overlay Rendering
- **FR-3.1**: The renderer shall draw the computed lane centerline clearly (default: **yellow**) onto a copy of the FPV frame without mutating the original input frame.
- **FR-3.2**: The renderer shall display a readable HUD overlay showing `Wheel: XX%` and `Speed: YY%` (and optional telemetry/lap status).

#### FR-4: FPV Simulation Environment
- **FR-4.1**: The simulator shall model a closed racing track visually and geometrically representative of the physical indoor mat track (dark surface, lane boundary markings, turns, and straightaways).
- **FR-4.2**: The virtual camera shall project the track using realistic FPV height, pitch, and field-of-view matching the physical car camera mount.
- **FR-4.3**: The simulator shall implement `FrameSource` and `VehicleActuator` so the exact same control engine runs identically on simulation and real video/hardware.
- **FR-4.4**: The simulator shall track completed laps (`laps_completed`) and detect off-track excursions (`off_track_frames`).

#### FR-5: Autonomous Execution ("No Human in the Loop")
- **FR-5.1**: Once started, `AutonomousRaceEngine` shall execute the full perception-control-actuation loop autonomously without manual steering input.
- **FR-5.2**: On transient lane loss (`LaneDetectionError` or low confidence), the controller shall apply a safe fallback strategy (decaying previous steering or reducing speed) rather than crashing mid-race.
- **FR-5.3**: An immediate `emergency_stop()` action shall set `speed = 0.0` and `wheel = 50.0` and halt actuation.

#### FR-6: Race Recording & Telemetry Export
- **FR-6.1**: For every recorded run/race, the system shall save:
  1. Original FPV video (`original.mp4` / `.avi`).
  2. Overlay FPV video (`overlay.mp4` / `.avi`) at the original frame rate.
  3. Telemetry CSV file containing columns `time,frame,wheel,speed` (matching `<time, frame, wheel, speed>`) sampled at the original video frame rate.

#### FR-7: KISS Smartphone Web Interface
- **FR-7.1**: The web app shall be accessible over HTTP from a smartphone browser on the local network.
- **FR-7.2**: Users shall be able to select the run mode (Simulation, Video File, Live RC), start/stop autonomous driving, trigger emergency stop, view the live overlay stream, and download recorded artifacts.

---

### 3. Non-Functional Requirements

#### NFR-1: Real-Time Performance
- Per-frame vision + control latency shall support real-time execution (**>= 30 FPS** target on standard laptop hardware) using vectorized `numpy` and `opencv-python` operations.
- Slow Python nested loops over image pixel arrays are prohibited.

#### NFR-2: Software Architecture & Code Quality
- Strict OOP adherence: Single Responsibility, Encapsulation, Composition over Inheritance, and `abc.ABC` interfaces.
- Complete Python 3 type hints on all functions, methods, and attributes, plus descriptive docstrings.
- Strict input validation raising domain-specific custom exceptions (`ConfigurationError`, `InvalidFrameError`, `InvalidControlCommandError`, `MediaIOError`, `LaneDetectionError`, `SimulationBoundsError`, `ActuatorConnectionError`).

#### NFR-3: Race Pass Criteria
- **Minimum pass target**: Complete at least **1 full loop** on the track in **under 60 seconds** without leaving the lane.
- **Competition target**: Maximize completed laps within 60 seconds with zero off-track excursions.

#### NFR-4: Testing Strategy
- Every module under `src/` shall have corresponding unit/integration tests under `tests/` executed via `pytest`.
- Synthetic frames, deterministic simulation seeds, and `httpx`/`TestClient` shall enable full automated testing without requiring physical hardware in CI.
