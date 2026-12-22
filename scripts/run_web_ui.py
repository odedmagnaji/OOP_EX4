"""Launch the minimal KISS web UI for the autonomous RC car pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import uvicorn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.web import PipelineManager, create_app  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the web UI server."""
    parser = argparse.ArgumentParser(
        description="Run the local autonomous RC car web UI."
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for recorded runs (default: outputs).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Start the FastAPI/Uvicorn web server with guaranteed shutdown cleanup."""
    args = parse_args(argv)
    manager = PipelineManager(outputs_root=args.outputs_dir)
    app = create_app(manager)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except KeyboardInterrupt:
        pass
    finally:
        manager.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
