# Python OOP & Software Engineering Rules

## Architecture & Design
- Follow strict Object-Oriented Programming (OOP) principles: Single Responsibility, Encapsulation, Composition over Inheritance, and clean interfaces using `abc.ABC`.
- Separate code into logical packages/modules (`src/geom`, `src/volume`, `src/engine`, `src/io`, `tests/`). Never dump all logic into a single file.
- Use full Python 3 Type Hints on all function signatures, attributes, and return types.
- Write clear docstrings explaining class responsibilities, parameters, edge cases, and exceptions.

## Performance & Data Handling
- Avoid slow nested Python loops over large 3D grids when vectorized `numpy` operations can achieve high FPS.
- Validate all inputs (dimensions, file headers, geometric constraints) and raise descriptive custom exceptions.

## Testing & Verification
- Every new module or class must include corresponding unit tests in `tests/` using `pytest`.
- Always run `pytest` in the terminal after implementing or modifying code to verify all tests pass.