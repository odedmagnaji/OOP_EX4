# Technical Review: FPV RC Car Simulation Environments

## 1. Objective
Requirement 2b of **Ex4: The Amazing Race** states:
> *"Find (or construct) a related simulation for an FPV car simulation: demonstrate your control solution on the simulation, and make sure the simulation is as close as possible to the physical video (fpv car)."*

This document evaluates candidate simulation approaches against the physical setup shown in the assignment: a mini RC car with a forward-mounted low-angle FPV camera driving on a high-contrast printed indoor racing mat (dark asphalt-like lane, white/dashed boundary lines, colored corner curbs, and indoor background).

---

## 2. Comparison of Simulation Candidates

| Criterion | DonkeyCar Simulator (Unity) | Gym/Gymnasium CarRacing-v2 (Box2D) | Gazebo / Webots (ROS) | Custom Vectorized NumPy + OpenCV FPV Simulator (Selected) |
| :--- | :--- | :--- | :--- | :--- |
| **Camera Perspective** | True 3D FPV | Top-down 2D only (not FPV) | True 3D FPV | **True perspective-projected FPV** calibrated to physical camera pitch, height, and FOV |
| **Visual Fidelity to Mat Track** | Medium (requires custom Unity asset/scene) | Low (top-down green/gray polygons) | High (requires heavy URDF/SDF modeling) | **High for task**: directly renders dark lane, white/dashed lane markings, curbs, and horizon |
| **Setup Complexity (KISS)** | Medium–High (external binary, OS/socket setup) | Low | High (ROS / heavy VM or Linux dependencies) | **Zero external engine**: pure Python + NumPy + OpenCV inside `.venv` |
| **Python 3.14 Windows Compatibility** | Socket bridge works, binary separate | Box2D wheels often fail on bleeding-edge Python | Poor native Windows support | **100% native** in `.venv` |
| **Headless `pytest` & Determinism** | Difficult (requires running external GUI app) | Moderate | Difficult | **Fully deterministic** & fast in `pytest` |
| **Control Interface Parity** | Normalized throttle/steering | Continuous `[-1, 1]` | Twist / Ackermann | **Native `Wheel (0-100%)` & `Speed (0-100%)`** with Bicycle kinematics |

---

## 3. Analysis of Alternatives

### 3.1 DonkeyCar Simulator (Unity-based)
- **Pros:** Well-known in the mini autonomous RC community; features an FPV camera mounted at car scale and supports lane-following tracks.
- **Cons:** Runs as an external compiled Unity binary communicating over WebSockets/TCP; harder for non-CS students to install and configure reliably across laptops, and inconvenient for deterministic automated `pytest` suites.

### 3.2 Gymnasium `CarRacing-v2` (Box2D)
- **Pros:** Simple Python API (`reset()`, `step(action)`).
- **Cons:** Strictly **top-down 2D** rendering rather than FPV perspective. A lane detector tuned on top-down frames does **not** transfer to the physical FPV camera's perspective foreshortening and horizon.

### 3.3 Gazebo / Webots / CARLA
- **Pros:** High-fidelity physics and 3D sensors.
- **Cons:** Violates the **KISS** requirement; heavy installation footprint, steep learning curve for non-CS students, and excessive overhead for a 1/24-scale indoor mini RC car.

---

## 4. Selected Architecture: Custom Vectorized FPV Simulator (`src/sim/`)

To achieve maximum fidelity to the physical FPV video while preserving simplicity (**KISS**), testability (`pytest`), and cross-platform execution in `.venv`, we construct a dedicated **Vectorized FPV Simulator** behind our `FrameSource` and `VehicleActuator` interfaces:

1. **Track Representation (`RaceTrackMap`)**:
   - Models closed multi-turn racing circuits matching both the standard FPV track and physical indoor mat layouts (`lab_pink`, `lab_white_1`, `lab_white_2` with straights, 90°/180° curves, solid borders, dashed centerlines, and visual distractors).
   - Provides exact ground-truth lateral error, lap progress, lap counting, and off-track boundary checking.
2. **Vehicle Physics (`BicycleKinematicsModel`)**:
   - Translates `wheel` (`0–100%`, centered at `50%`) and `speed` (`0–100%`) into realistic mini RC steering curvature, wheelbase dynamics, and smooth speed response (including optional FIFO latency to mimic the real RC car).
3. **Perspective FPV Rendering (`FPVCameraRenderer`)**:
   - Uses vectorized `numpy` coordinate grids (`np.meshgrid`) and inverse-homography ray-plane projection to render the 2D track surface into a realistic **low-angle FPV camera image** with configurable camera height, pitch angle, horizontal FOV, horizon line, and optional lighting/motion noise.
   - Because the projection geometry matches the physical camera mount, the exact same `PerspectiveTransformer` and `ClassicalLaneDetector` work seamlessly across both simulation and real FPV videos.

### Extensibility
Because `FPVSimulator` implements `FrameSource` and `VehicleActuator`, an external simulator adapter (e.g., DonkeyCar Unity TCP bridge) can be added later without modifying `RaceEngine`, `ClassicalLaneDetector`, or `PIDLaneController`.
