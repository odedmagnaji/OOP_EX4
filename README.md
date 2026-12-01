# Ex4: The Amazing Race — Real-Time Autonomous Control of Mini RC Cars

## Problem Definition
Given a real-time First-Person View (FPV) video stream from a mini RC car, design and implement an end-to-end autonomous driving framework capable of completing as many racing laps as possible within **1 minute** without leaving the lane (with a minimal pass threshold of at least **1 full loop under 1 minute**).

The system operates **without a human in the loop**: the computer processes incoming video frames, computes the lane centerline, generates steering (`wheel`) and throttle (`speed`) commands in real time, renders diagnostic overlays, records telemetry, and exposes a simple **KISS** smartphone-friendly web interface.

## Project Scope
1. **Real-Time FPV Lane Detection & Overlay**
   - Compute the lane centerline from FPV video frames in real time using vectorized NumPy/OpenCV operations.
   - Render a visual overlay marking the detected centerline (in yellow) and required controls:
     - `Wheel` (`0%`–`100%`, where `50%` is straight forward, `>50%` turns right, `<50%` turns left).
     - `Speed` (`0%`–`100%`, forward only — no reverse required).
2. **Physics & Visual FPV Simulation**
   - A built-in vectorized FPV simulator matching the physical RC car camera perspective, field of view, Ackermann/bicycle kinematics, and indoor mat track appearance.
   - Shares the exact same `FrameSource` and `VehicleActuator` interfaces as the physical car and recorded video pipeline.
3. **Autonomous Control Loop & Benchmarking**
   - Closed-loop controllers (`PIDSteeringController`, `PurePursuitController`) with curvature-adaptive speed control.
   - Benchmarking suite measuring lap count, lap time, lane-keeping accuracy, and frame processing FPS.
4. **Race Recording & Telemetry**
   - Automatic recording of:
     - Original FPV video
     - Overlay video (centerline + Wheel/Speed HUD)
     - Telemetry CSV (`<time, frame, wheel, speed>`) at the original video frame rate.
5. **KISS Smartphone Web App**
   - Lightweight FastAPI web application usable from any student's smartphone browser to start/stop autonomous driving, monitor live overlay video, trigger emergency stop, and download race recordings.

## Repository Structure
```text
OOP_EX4/
├── docs/
│   ├── I2SE_Exe4.docx.pdf       # Assignment specification
│   ├── SRS.md                   # Software Requirements Specification
│   └── simulation_review.md     # Technical review of FPV simulations
├── src/
│   ├── core/                    # Domain dataclasses, ABC interfaces, custom exceptions
│   ├── geom/                    # Perspective transforms (BEV), lane math, vehicle kinematics
│   ├── vision/                  # Vectorized lane detector and HUD overlay renderer
│   ├── control/                 # PID / Pure Pursuit controllers and benchmark runner
│   ├── sim/                     # Vectorized FPV track & camera simulator
│   ├── io/                      # Video file/stream I/O, CSV logger, physical RC bridge
│   ├── engine/                  # AutonomousRaceEngine orchestrating the control loop
│   └── app/                     # FastAPI server & KISS mobile web UI
├── tests/                       # pytest unit & integration tests per module
├── pyproject.toml
└── README.md
```

## Setup (`.venv`)
```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies (if not already installed)
pip install -e ".[dev]"
```

## Verification
Run the test suite with `pytest`:
```powershell
pytest
```
*(Implementation modules are developed incrementally in Stages 1–7.)*
