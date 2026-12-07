# GitHub Copilot Instructions for OOP_EX4

## Project and Architecture

- This repository is a Python 3 autonomous FPV RC-car control system. Preserve the
  separation of concerns between:
  - `src/core/`: domain models, interfaces, exceptions, and pipeline contracts.
  - `src/geom/`: geometric and kinematic calculations.
  - `src/vision/`: frame preprocessing, lane detection, and rendering.
  - `tests/`: unit and integration tests.
- Keep the Sense-Plan-Act pipeline clear and avoid dumping behavior into one file.
- Use strict SOLID, KISS, encapsulation, composition over inheritance, and clean
  separation of responsibilities. Each class should have one clear responsibility.
- Implement required abstractions as `abc.ABC` interfaces in
  `src/core/interfaces.py`. Concrete implementations must inherit only from the
  appropriate interface and remain replaceable without changing pipeline code.
- Keep domain data in `src/core/models.py` as
  `@dataclass(frozen=True, slots=True)` models.
- Define every domain failure in `src/core/exceptions.py`, inheriting custom
  exceptions from `RCControlError`. Raise a descriptive custom exception for invalid
  inputs or state; do not raise plain `Exception` or silently clamp externally
  invalid values.

## Python, Validation, and Encapsulation

- Target Python 3.14 and provide full type hints on all function signatures,
  attributes, parameters, generic containers, and return values.
- Use `from __future__ import annotations` where consistent with the existing module.
- Document public classes and methods with clear docstrings covering responsibility,
  parameters, return values, edge cases, and raised exceptions.
- Keep internal implementation details private and expose read-only properties or
  focused methods instead of mutable public state.
- Validate dimensions, dtype, finite values, frame metadata, geometric constraints,
  configuration, and control inputs at model or service boundaries.
- Do not use `Any`, `cast`, untyped callbacks, or unchecked dynamic types when a
  precise type can be expressed.
- Prefer NumPy arrays, tuples, and immutable model objects over ad-hoc dictionaries
  or mutable container state.

## RC Control Contracts

- Every `ControlCommand` value must remain within `[0.0, 100.0]`.
- `wheel=50.0` is straight, values below `50.0` steer left, and values above `50.0`
  steer right.
- `speed=0.0` stops forward motion. Reverse motion is not supported.
- Validate `wheel`, `speed`, frame indices, timestamps, and all other command metadata.
- Reuse `ControlCommand.stop()` for a neutral stop or implement equivalent validation
  rather than constructing an unvalidated command.
- Preserve immutability of `ControlCommand`, `FramePacket`, `LaneGeometry`,
  `VehicleState`, `RaceMetrics`, and the other frozen core models.

## Performance

- Use vectorized NumPy and OpenCV (`cv2`) operations instead of nested Python loops
  over image grids or large coordinate arrays.
- Prefer in-place or preallocated arrays, ROI operations, and contiguous data when
  they reduce copies and allocations.
- Avoid repeated conversions and avoid converting NumPy scalar values into Python
  primitives inside per-frame hot paths unless required for a public API.
- Protect real-time behavior: account for FPS in controller and vision code, and add
  tests for performance thresholds where a regression would violate execution targets.
- Division must be guarded and polynomial or geometric fitting must handle empty,
  lost, or malformed lane points without silently producing invalid geometry.

## Testing and Verification

- Write all tests with `pytest` in `tests/`.
- Every new module or class must have focused corresponding unit tests.
- Cover edge cases including invalid frames, out-of-bounds commands, non-finite
  values, lost or empty lane lines, malformed arrays, division by zero, invalid
  geometry, and FPS/performance thresholds.
- Use the project virtual environment for every test run:

  ```text
  .\.venv\Scripts\python.exe -m pytest -v
  ```

- Do not substitute a system-wide interpreter or skip verification after source
  changes. Run the smallest relevant test set first, then the full suite when needed.

## Commits

- Make atomic Conventional Commits so each commit contains one coherent change.
- Use prefixes such as:
  - `feat(...)` for new behavior.
  - `fix(...)` for bug fixes.
  - `test(...)` for test-only changes.
- Keep commit subjects concise and imperative. Stage only files belonging to that
  commit and do not mix unrelated refactors or source changes.
