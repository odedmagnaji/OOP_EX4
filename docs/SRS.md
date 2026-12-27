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

#### FR-1: Real-Time Lane Centerline & 2D Corridor Detection
- **FR-1.1**: Given an RGB/BGR FPV frame `(H, W, 3)`, `LaneImagePreprocessor` and `ClassicalLaneDetector` shall identify left and right lane boundaries (or extrapolate from a single visible boundary using calibrated lane width) and compute the lane centerline.
- **FR-1.2**: In live camera mode (`dark_on_light`), `LaneImagePreprocessor` shall use full-resolution luma (`gray`) blackhat dark-line segmentation alongside saturation/glare filtering so thin black borders on saturated colored mats (e.g., pink mats under H.264 YUV 4:2:0 chroma subsampling) remain watertight while soft shadows and headlight LED glare are rejected.
- **FR-1.3**: In live mode, `DrivableCorridorAnalyzer` shall build a `120×120` 2D drivable corridor using watertight solid-wall classification (`9×3` horizontal crack sealing and `5×5` marking-halo exclusion so centerline dashes stay free space), Monotone Upward expansion, Distance Transform, dashed-line centering magnet, quadratic wall repulsion, anti-flip turn-opening protection, and early upper-corridor bend detection.
- **FR-1.4**: The detector shall output a `LaneGeometry` object containing centerline coordinates, polynomial coefficients, normalized lateral offset (`[-1.0, 1.0]`), heading error (radians), confidence score (`[0.0, 1.0]`), and optional corridor forward clearance (`d_forward`) and bend strength (`bend_strength`).

#### FR-2: Control Output Semantics, Speed Profile & Optional Live Recovery
- **FR-2.1**: Control outputs shall be represented by `ControlCommand(wheel, speed, frame_index, timestamp_sec)`.
- **FR-2.2**: `wheel` shall be clamped/validated in `[0.0, 100.0]`, where `50.0` indicates straight ahead, `< 50.0` indicates left steering, and `> 50.0` indicates right steering (e.g., `55%` is slightly right of forward).
- **FR-2.3**: In standard forward driving (`video` replay and `sim` modes), `speed` shall remain in `[0.0, 100.0]` (no reverse). In live RC mode, an opt-in `ReverseRecoveryController` (disabled in `video` replay and `sim` modes) may issue brief opposite-steered reverse pulses (`speed < 0` with `allow_reverse=True`) only when the lane is lost at tight hairpins whose radius is below the car's physical turning radius.
- **FR-2.4**: `PIDLaneController` shall support an opt-in **3-Zone Speed Profile** (disabled by default, toggled live from the Web UI): `Straight Boost` (confirmed straightaways), `Medium Cruise` (open/moderate curves), and instant 0-frame braking to `Base 15%` (with optional `pre_corner_brake_frames` zero-throttle braking) on tight bends or close walls, without altering steering math or Stage 4 simulation defaults.

#### FR-3: Visual Overlay Rendering
- **FR-3.1**: `FPVOverlayRenderer` shall draw the computed lane centerline clearly (default: **yellow**) — plus live corridor edges/target when enabled — onto a copy of the FPV frame without mutating the original input frame.
- **FR-3.2**: `FPVOverlayRenderer` shall display a readable HUD overlay showing `Wheel: XX%`, `Speed: YY%`, FPS/latency diagnostics, and the 60-second drive countdown timer in live mode.

#### FR-4: FPV Simulation Environment & Physical Modeling Transparency
- **FR-4.1**: `RaceTrackMap` and `FPVSimulator` shall model closed racing tracks visually and geometrically representative of the physical indoor mat tracks (`lab_pink`, `lab_white_1`, `lab_white_2`, plus the standard FPV circuit).
- **FR-4.2**: `FPVCameraRenderer` shall project the track using realistic FPV height, pitch, and field-of-view (`TechFPVSimProfile`) matching the physical car camera mount (`4.4 cm` wheelbase, estimated `~19°` physical steering, `R_min ≈ 13 cm`).
- **FR-4.3**: `FPVSimulator` shall implement `FrameSource` and `VehicleActuator` so the exact same `RaceEngine` runs identically on simulation, recorded video replay, and physical RC hardware (`TechFPVActuator`).
- **FR-4.4**: `FPVSimulator` shall track completed laps (`laps_completed`) and detect off-track excursions (`off_track_frames`).
- **FR-4.5**: To keep physical realism transparent while enabling clean multi-lap simulation demonstrations across tight synthetic hairpins, the repository explicitly separates `LabControlProfile()` (strict `19°` physical baseline used in latency stress benchmarks) from `LabControlProfile.for_web_sim()` (`30°` simulator steering clearance used in the interactive Web UI simulator so all three lab presets complete clean multi-lap runs).

#### FR-5: Autonomous Execution ("No Human in the Loop") & Safety
- **FR-5.1**: Once started, `RaceEngine` shall execute the full perception–control–actuation loop autonomously without manual steering input.
- **FR-5.2**: On transient lane loss (`LaneDetectionError` or low confidence), `PIDLaneController` / `PurePursuitController` (and optional live `ReverseRecoveryController`) shall apply a safe fallback strategy rather than crashing mid-race.
- **FR-5.3**: In live `Drive` mode, `PipelineManager` shall enforce an automatic **60-second drive timer** (`max_drive_duration_sec = 60.0`, paused during `Preview`) that halts the car (`wheel = 50.0, speed = 0.0`) and finalizes recordings cleanly at `60.0 s`.
- **FR-5.4**: An immediate `emergency_stop()` (`E-STOP`) action shall set `speed = 0.0` and `wheel = 50.0` and halt actuation immediately.

#### FR-6: Race Recording & Telemetry Export
- **FR-6.1**: For every recorded run/race, `RaceRecorder` shall save:
  1. Original FPV video (`original.mp4`).
  2. Overlay FPV video (`overlay.mp4`) at the original frame rate.
  3. Telemetry CSV file (`telemetry.csv`) containing exact columns `time,frame,wheel,speed` (matching `<time, frame, wheel, speed>`) sampled at the original video frame rate.

#### FR-7: KISS Smartphone Web Interface
- **FR-7.1**: The FastAPI web app (`src/web/app.py`, `PipelineManager`) shall be accessible over HTTP from a laptop or smartphone browser on the local network.
- **FR-7.2**: Users shall be able to select the run mode (`sim`, `video`, `live`), run `Preview` with automatic mat-color calibration (motors locked), start/pause/stop autonomous `Drive`, trigger `E-STOP`, tune live controls (`3-Zone Speed Profile`, `Reverse Recovery`, throttle/trim sliders), inspect live zone telemetry (`B/M/15/L`), view the live MJPEG overlay, and watch recorded clips.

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
