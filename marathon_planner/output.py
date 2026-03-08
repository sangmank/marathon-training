"""Output persistence: creates a run directory and saves intermediate/final results."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path


_OUTPUT_ROOT = Path(__file__).parent.parent / "output"


def create_run_dir() -> Path:
    """Create a timestamped directory for this run and return its path."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _OUTPUT_ROOT / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(run_dir: str | Path, filename: str, data: object) -> None:
    """Serialise `data` to JSON and write it to run_dir/filename."""
    path = Path(run_dir) / filename
    with path.open("w") as f:
        json.dump(data, f, indent=2, default=str)
