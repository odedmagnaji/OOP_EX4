# Ex4: The Amazing Race — Real-Time Autonomous Control of Mini RC Cars

<p align="center">
  <img src="docs/demo_autonomous_run.gif" alt="Autonomous FPV RC Car Live Corridor & HUD Demo" width="640">
</p>
<p align="center">
  <em>Live autonomous FPV run (4 laps in 60s) — real-time Bird's-Eye View drivable corridor, yellow centerline, target tracking, and steering/throttle HUD.</em>
</p>

## Problem Definition
Given a real-time First-Person View (FPV) video stream from a mini RC car, design and implement an end-to-end autonomous driving framework capable of completing as many racing laps as possible within **1 minute** without leaving the lane (minimum pass criterion: **at least 1 full loop under 1 minute**).

The system operates **without a human in the loop**: the computer processes incoming FPV frames in real time, computes the drivable corridor and lane centerline, generates bounded steering (`wheel`) and throttle (`speed`) commands, renders a diagnostic overlay, records full race artifacts, and exposes a **KISS** smartphone-friendly web interface.

---

## Project Scope & Architecture
1. **Real-Time FPV Perception & Overlay (`src/vision/`, `src/geom/`)**
   - Vectorized NumPy/OpenCV perspective warp (Bird's-Eye View) and `dark_on_light` / `light_on_dark` lane segmentation.
   - **Live 2D Drivable Corridor (`DrivableCorridorAnalyzer`)**: operates on a `120×120` BEV grid (`~7–9 ms/frame` end-to-end) using full-resolution luma (`gray`) border segmentation resilient to H.264 4:2:0 chroma bleed on colored mats, a watertight solid-wall mask (`>= 58 px` continuous borders, `9×3` horizontal crack sealing, and `5×5` marking-halo exclusion so dashes never become walls), Monotone Upward corridor expansion, Distance Transform, dashed-line centering magnet, blue/purple headlight LED glare filtering, quadratic wall repulsion, near-to-mid lookahead (`20–42 px`), anti-flip turn-opening protection, and early upper-corridor bend braking.
   - **Visual Overlay (`FPVOverlayRenderer`)**: draws the yellow centerline, corridor edges/target (live mode), `Wheel` (`0%–100%`, `50%` straight, `>50%` right, `<50%` left), `Speed` (`0%–100%`), FPS/latency HUD, and a **60-second Drive countdown timer**.
2. **Physics & Visual FPV Simulation (`src/sim/`)**
   - Vectorized FPV simulator (`FPVCameraRenderer`, `FPVSimulator`, `RaceTrackMap`) modeled after the physical TechFPV car (`4.4 cm` wheelbase, `19°` max steering, `R_min ≈ 13 cm`) and indoor lab mat tracks (`lab_pink`, `lab_white_1`, `lab_white_2`).
   - Implements the exact same `FrameSource` and `VehicleActuator` interfaces as recorded video replay and the physical RC car.
3. **Autonomous Control & Safety (`src/control/`, `src/engine/`)**
   - Closed-loop `PIDLaneController` and `PurePursuitController` with curvature/turn-ahead adaptive braking, an opt-in **3-Zone Speed Profile (`Straight Boost` / `Medium Cruise` / `Base 15%`)** with instant 0-frame corner braking and live zone telemetry (`B/M/15/L`), and optional gentle `ReverseRecoveryController` (live opt-in).
   - Automatic **60-second race timer** starting on `Drive` (paused during `Preview`) with clean emergency stop (`wheel=50%, speed=0%`) and recording finalization.
4. **Race Recording & Telemetry (`src/io/recorder.py`)**
   - Every recorded run automatically saves:
     - `original.mp4` — raw FPV video at the original frame rate
     - `overlay.mp4` — annotated video with yellow centerline + `Wheel`/`Speed` HUD
     - `telemetry.csv` — per-frame `<time, frame, wheel, speed>` at the original frame rate
5. **KISS Smartphone Web App (`src/web/`, `scripts/run_web_ui.py`)**
   - Lightweight FastAPI web interface usable from a laptop or smartphone browser to run Simulation, Video Replay, or Live RC (`Preview` with automatic surface calibration -> `Drive` -> `E-STOP`), inspect the live MJPEG overlay, and download recorded race clips.

---

## Repository Structure
```text
OOP_EX4/
├── docs/
│   ├── I2SE_Exe4.docx.pdf         # Assignment specification
│   ├── SRS.md                     # Software Requirements Specification
│   ├── simulation_review.md       # Technical review of FPV simulators
│   └── video_recording.md         # Video recording & codec compatibility notes
├── scripts/
│   ├── run_web_ui.py              # Launch the KISS FastAPI/Uvicorn web app
│   ├── benchmark_controllers.py   # PID vs Pure Pursuit latency benchmark
│   └── probe_rc_car.py            # TechFPV hardware UDP/RTSP probe utility
├── src/
│   ├── core/                      # Domain models, ABC interfaces, custom exceptions
│   ├── geom/                      # Perspective BEV transform, lane math, bicycle kinematics
│   ├── vision/                    # Preprocessor, lane detector, 2D corridor, HUD renderer
│   ├── control/                   # PID, Pure Pursuit, and optional reverse recovery
│   ├── sim/                       # Vectorized FPV track/camera simulator & lab presets
│   ├── io/                        # Low-latency RTSP/video source, TechFPV UDP (40 Hz), recorder
│   ├── engine/                    # RaceEngine real-time control loop
│   └── web/                       # FastAPI server, session manager, mobile web UI
├── tests/                         # 363 automated pytest unit & integration tests
├── pyproject.toml
└── README.md
```

---

## Quick Start (KISS)

### 1. Setup Environment
```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Install package and dev dependencies
pip install -e ".[dev]"
```

### 2. Launch the Web UI (Laptop or Smartphone)
```powershell
# Local laptop access (http://127.0.0.1:8000)
python scripts/run_web_ui.py

# Smartphone access on the same Wi-Fi network (open http://<laptop-ip>:8000)
python scripts/run_web_ui.py --host 0.0.0.0 --port 8000
```
**How to run a live session in 3 steps:**
1. Connect the laptop to the RC car Wi-Fi (keep the laptop plugged into **AC power** / High Performance mode to avoid CPU throttling).
2. Select **Live RC** in the web UI and click **Preview** (the system auto-calibrates to the mat color in Lab/V space while keeping motors locked).
3. Click **Drive / Go** — the car drives autonomously and auto-stops cleanly at **60.0 s**, saving `original.mp4`, `overlay.mp4`, and `telemetry.csv` locally under `outputs/runs/`. Press **E-STOP** anytime for an immediate halt.

#### Winning Configuration for 4+ Laps (`pink_4laps_60s_182434`)
| Parameter | Value | Verification Source |
| :--- | :--- | :--- |
| **3-Zone Speed Profile** | **ON** | Verified from `telemetry.csv` (`15% / 35% / 65%` discrete bands) |
| **`straight_boost_speed`** | **`65%`** | Verified (`38` frames at `65.0%`) |
| **`medium_cruise_speed`** | **`35%`** | Verified (`257` frames at `35.0%`) |
| **Base corner speed** | **`15%`** | Verified (`936` frames at `15.0%`) |
| **`pre_corner_brake_frames`** | **`0` (OFF)** | Verified (`0` fast-to-zero brake frames) |
| **`Reverse Recovery`** | **ON** (`live_gentle`) | Verified (`77` frames at `-32.0%`) |
| **Hardware Web UI sliders (`throttle_min_forward`, `max_throttle`, `trim`) & AC power** | Tuned live in Web UI (not persisted to `telemetry.csv`) | Recommended starting point: AC power, `trim = -16`, `throttle_min_forward = 142–144`, `max_throttle = 160–175` |

---

## Calibration, Training & Benchmarking

### Calibration Mechanism
- **Automatic Surface Calibration (Live `Preview`)**: samples the near-field mat surface in HSV Value and CIE Lab color space over initial preview frames, adapting automatically to white or pink tracks and lighting changes.
- **Hardware Calibration**: UDP steering center/limits (`0x70` neutral, symmetric `±80` byte range), forward/reverse throttle deadzones, and `40 Hz` (`25 ms`) UDP heartbeat in `src/io/rc_car.py`.

### Controller Benchmark (`scripts/benchmark_controllers.py`)
Compares `PID` and `Pure Pursuit` across all three lab-scale tracks (`lab_pink`, `lab_white_1`, `lab_white_2`, `25s` cap at `20 FPS`) under simulated FIFO command latency (`0 ms`, `150 ms`, `200 ms`):

```powershell
python scripts/benchmark_controllers.py
```

| Track | Latency | Controller | Laps (25s cap) | First Lap Time | Mean `|Offset|` | Off-Track Frames |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `lab_pink` | `0 ms` | PID | 1 | `19.85 s` | `0.312` | 67 / 397 |
| `lab_pink` | `150 ms` | PID | 1 | `19.55 s` | `0.349` | 85 / 391 |
| `lab_pink` | `200 ms` | PID | 1 | `19.80 s` | `0.360` | 89 / 396 |
| `lab_white_1` | `0 ms` | PID | 1 | `16.65 s` | `0.259` | 127 / 333 |
| `lab_pink` / `white_1` / `white_2` | `150–200 ms` | Pure Pursuit | 0 | — | `0.068–0.077` | **0 / 500** |

*On the standard FPV closed-circuit simulation (`tests/test_sim.py`), both `PID` and `Pure Pursuit` complete a full autonomous lap in **under 60 seconds with 0 off-track frames**. In the interactive Web UI simulator, `LabControlProfile.for_web_sim()` uses **`30°` max steering** (explicitly distinguished from the estimated **`~19°` physical steering / `R_min ≈ 13 cm`** used in the `19°` latency benchmark above) so the simulated car clears every tight synthetic hairpin cleanly across all three lab presets over a full 60-second run: **`lab_white_1`** (`3 laps`, `0 / 1,200` off-track), **`lab_white_2`** (`3 laps`, `0 / 1,200` off-track), and **`lab_pink`** (`2 laps`, `1 / 1,200` off-track = `99.92%` in-lane).*

*Key takeaway from the latency stress benchmark:* tight `19°` lab hairpins under `150–200 ms` hardware delay cause standard centerline PID to cut/exit borders, which directly motivated our live-mode **2D Drivable Corridor + Early Upper-Bend Braking + Near-Mid Lookahead + Calmed Steering Gains** pipeline.

---

## Testing Strategy
Verification follows a 4-layer automated and empirical testing strategy:

1. **Unit Tests (`tests/`)**: isolated validation of domain models, custom exceptions, perspective geometry, bicycle kinematics, blackhat/glare filtering, 2D corridor mechanics (pinhole leak sealing, monotone upward expansion, marking-halo exclusion so dashes never become walls, dashed-line anchor, quadratic wall repulsion, off-mat floor rejection), PID/Pure Pursuit controllers, reverse recovery, and TechFPV UDP packet encoding.
2. **Simulation & Integration Regression (`test_sim.py`, `test_lab_tracks.py`, `test_web_ui.py`)**: deterministic closed-loop autonomous laps (`< 60s`, zero off-track), 60-second drive timer enforcement, FastAPI Web UI lifecycle, and recording finalization.
3. **Offline Video Replay**: deterministic frame-by-frame replay of real recorded RC car videos (`original.mp4`) through the exact live pipeline to verify steering/braking decisions and measure per-frame latency before touching hardware.
4. **Hardware-in-the-Loop Live Track Testing**: iterative real-world runs on lab white/pink tracks and home test tracks with full telemetry/overlay inspection.

Run the full verification suite:
```powershell
python -m compileall -q src tests
pytest -v
```
Current status: **363 passed** (zero failures).

---

## Framework Results & Conclusion
- **Real-Time Laptop Performance**: event-driven, zero-queue FFmpeg RTSP ingestion (`bufsize=0`) paired with the `120×120` 2D corridor analyzer runs at **`~7.1–8.5 ms/frame`** (`p95 < 10 ms`), sustaining **`22–31 FPS`** live with **`40 Hz`** UDP command updates.
- **Hardware & Latency Insights**: end-to-end physical latency is `~168 ms` (p50) / `196 ms` (p95), of which `~85–90%` (`~140–160 ms`) is fixed inside the car's Wi-Fi/H.264 hardware encoder (`1280×720 @ 25 FPS`). Using full-resolution luma (`gray`) instead of chroma-corrupted HSV `V` for thin dark borders on saturated pink mats, keeping the live ROI cleanly below the lab horizon (`roi_top = 0.58`, `roi_bottom = 0.95`), sealing `9×3` horizontal wall cracks without merging curved dashes, focusing steering lookahead on the near-to-mid field (`20–42 px`), calming live steering gains (`corner_heading_boost = 1.55`, `turn_ahead_gain = 30.0`), guarding against opposite-direction turn-opening flips, and combining early head-on wall stops (`ray_len < 52–62 px`) with snappy `0.32 s` opposite-steered `Reverse Recovery` pulses keep the car centered inside the borders despite hardware delay and the `~13 cm` minimum turning radius.
- **Simulation Readiness**: full autonomous laps completed under 60 seconds across both the standard FPV circuit (`0` off-track) and all three indoor lab track presets in the Web UI simulator (`LabControlProfile.for_web_sim()`, `30°` simulator steering vs `~19°` physical estimate: `lab_white_1` `3 laps, 0/1,200 off-track`; `lab_white_2` `3 laps, 0/1,200 off-track`; `lab_pink` `2 laps, 1/1,200 off-track`), with full automated artifact recording (`original.mp4`, `overlay.mp4`, `telemetry.csv`).
- **Live Lab Race Results & Recordings (Multi-Track Generalization — [All 3 Runs on Google Drive](https://drive.google.com/drive/folders/1ptWY1LuMbD8nkUkAylZxxMBIvUTHKh2c))**:
  - **Best Verified Run — Pink Oval/Chicane Track (`pink_4laps_60s_182434`, `3-Zone Speed Profile` ON, git tag `golden-4laps-60s`)**:
    - **Completed laps**: **4 full laps + ~35% of Lap 5 (`~4.35 laps`)** in the `60.0 s` run (**`58.48 s` recorded** in `telemetry.csv`, **`~13.5 s/lap`**, exceeding the **4 laps/minute** top-score benchmark!).
    - **Lane keeping**: **0 off-track excursions**, tracking cleanly along the dashed centerline across all curves (`1,329` recorded frames at `25.0 FPS` container rate; `22.7 FPS` across the `58.48 s` recorded window / `22.15 FPS` over `60 s`; `mean forward speed = 20.7%`, `max speed = 65.0%`, `Medium Cruise = 35%` for `19.3%`, `Straight Boost = 65%` for `2.9%`).
    - **Artifacts (Google Drive, Anyone with the link)**: [Folder](https://drive.google.com/drive/folders/1yBzQJQi8KwZ65U4wN0ZRgEL082Cw8ePd) · [original.mp4](https://drive.google.com/file/d/1beWU2Hb4DvdujS6vdHozul2po6mngpoG/view?usp=sharing) · [overlay.mp4](https://drive.google.com/file/d/1luqYcmN1cTyJFsABWVzBY9Y080KKB_5p/view?usp=sharing) · [telemetry.csv](https://drive.google.com/file/d/11dBsovfd5Z9-tSiJ6MHlfFEBP-sfEuxR/view?usp=sharing) · [IMG_1012.MOV (Top-Down)](https://drive.google.com/file/d/1yWxsCjpBvwDd8bfUkACcJg0y28o0TZv9/view?usp=drivesdk).
  - **Pink Track — Hard Hairpin Track (`pink_60s_164620`, git tag `golden-pink-60s`)**:
    - **Completed laps**: **~1.66 full laps** (`36.0 s` Lap 1 + `~66%` of Lap 2) in **`60.00 s`** (clean automatic stop at 60 s) across the tightest indoor lab S-curves and `180°` hairpins (`R ≈ 11.5 cm < R_min`).
    - **Lane keeping**: **0 off-track excursions**, staying centered along the dashed centerline throughout the entire 60 s run (`1,386` recorded frames, `23.1` effective FPS, `mean forward speed = 17.1%`, `max speed = 38.0%`, `mean |ΔWheel| = 4.27`, `9` brief `0.32 s` reverse-recovery pulses = `5.1%` of run time).
    - **Artifacts (Google Drive, Anyone with the link)**: [Folder](https://drive.google.com/drive/folders/1irxiyuaW7ufb-Uv-cgg5rw9up2DpNGm5) · [original.mp4](https://drive.google.com/file/d/180w2UL8nCVmBrDjKeQTwJo_qykSNL1b_/view?usp=sharing) · [overlay.mp4](https://drive.google.com/file/d/1YLKzG0Qr68KL070V5P3fnR2cyMbGZkol/view?usp=sharing) · [telemetry.csv](https://drive.google.com/file/d/1q3STb6K1LcTk4mXLbBUb8ByLr4upim0l/view?usp=sharing) · [IMG_1005.MOV (Top-Down)](https://drive.google.com/file/d/1ZVJ578Hz25C-PtaNsxnb8WXQK1qTgZp5/view?usp=drivesdk).
  - **White Track (`white_60s_124157`, git tag `golden-white-60s`)**:
    - **Completed laps**: **3 full laps + ~60% of Lap 4 (`~3.6 laps`)** (~`16 s/lap`) in **`60.00 s`** (clean automatic stop at 60 s).
    - **Lane keeping**: **0 off-track excursions**, **0 stops**, **0 reverse pulses** (`1,317` recorded frames, `21.9` effective FPS, `mean speed = 16.5%`, `max speed = 37.4%`).
    - **Artifacts (Google Drive, Anyone with the link)**: [Folder](https://drive.google.com/drive/folders/1rRE9oUn3PVpTuNqVqmeIO3xmWAUkeCrr) · [original.mp4](https://drive.google.com/file/d/1SbWOD0u6PfdsBFkGHddDJ9ncbHCrrEzn/view?usp=sharing) · [overlay.mp4](https://drive.google.com/file/d/1fx9yRKe2n9Zl0SMu5GK77zM-LUy2V9eX/view?usp=sharing) · [telemetry.csv](https://drive.google.com/file/d/1Y4-ZuHcYURKAdy6EnD-Px6vFWfBiJ7zu/view?usp=sharing) · [IMG_0995.MOV (Top-Down)](https://drive.google.com/file/d/1HtqSUUPUB6ZRw0vBVDab2Ks-ZweJxsRV/view?usp=drivesdk).
  - **In-class recorded demo**: *TBD (to be added after the live classroom demonstration).*

### Live Classroom Demo Checklist
1. Plug the laptop into **AC power** (High Performance power mode) to keep frame `Age` low (`~25–45 ms`).
2. Power on the TechFPV RC car and connect the laptop to its Wi-Fi network (`172.16.11.1`).
3. Start or refresh the Web UI (`python scripts/run_web_ui.py` -> `http://127.0.0.1:8000`), select **Live RC**, and enable **Record** and **Reverse Recovery**.
4. Place the car centered on the track and click **Preview**; wait until the HUD shows **`Calibrated`** and the green corridor / yellow centerline lock cleanly onto the lane.
5. Enable **3-Zone Speed Profile** (`straight_boost_speed = 65%`, `medium_cruise_speed = 35%`, `pre_corner_brake_frames = 0`; adjust hardware `throttle_min_forward` / `max_throttle` / `trim` if needed for the room surface).
6. Click **Drive / Go** — the car drives autonomously and auto-stops cleanly at **60.0 s** (press **E-STOP** anytime if needed). Keep the [Google Drive best-runs folder](https://drive.google.com/drive/folders/1ptWY1LuMbD8nkUkAylZxxMBIvUTHKh2c) ready as a recorded backup.
