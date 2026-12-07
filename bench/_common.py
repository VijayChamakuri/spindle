"""Shared helpers for bench scripts: git, hardware and software stamps, metric objects.

Every result file follows results/README.md. Scripts refuse to write results from a dirty
tree unless explicitly told to (``--allow-dirty``, for development only).
"""

from __future__ import annotations

import platform
import shlex
import statistics
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# Verified through the Hugging Face API (cardData.license) at M1 for the pinned revision.
MODEL_LICENSE = "apache-2.0"


def run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=REPO).stdout.strip()


def try_run(*cmd: str) -> str | None:
    try:
        return run(*cmd)
    except (OSError, subprocess.CalledProcessError):
        return None


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def command_line() -> str:
    """The command as run from the repo root through uv."""
    return "uv run --project python/spindle_runner python " + shlex.join(sys.argv)


def git_state() -> tuple[str, bool]:
    return run("git", "rev-parse", "HEAD"), bool(run("git", "status", "--porcelain"))


def require_clean(git_dirty: bool, allow_dirty: bool) -> None:
    if git_dirty and not allow_dirty:
        raise SystemExit(
            "refusing to record results from a dirty git tree; commit first "
            "(or pass --allow-dirty for a throwaway development run)"
        )


def mac_hardware() -> dict:
    if sys.platform != "darwin":
        raise SystemExit("this script records Mac CPU results; run it on macOS")
    return {
        "kind": "mac",
        "model": try_run("sysctl", "-n", "hw.model"),
        "cpu": try_run("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "gpu": None,
        "memory_gb": round(int(run("sysctl", "-n", "hw.memsize")) / 2**30, 1),
        "driver": None,
        "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
    }


def software() -> dict:
    import spindle_runner
    import torch

    rust = try_run("rustc", "--version") or try_run(str(Path.home() / ".cargo/bin/rustc"), "-V")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "rust": rust.split()[1] if rust else None,
        "engines": {
            "spindle_runner": spindle_runner.__version__,
            "transformers": version("transformers"),
            "safetensors": version("safetensors"),
            "huggingface_hub": version("huggingface-hub"),
        },
    }


def model_stamp(model_id: str, revision: str, dtype: str) -> dict:
    return {"name": model_id, "revision": revision, "dtype": dtype, "license": MODEL_LICENSE}


def single_value(value: float, unit: str) -> dict:
    """Metric from one deterministic run: min, median and max are the same value."""
    return {"value": value, "unit": unit, "spread": {"min": value, "median": value, "max": value}}


def spread(values: Sequence[float], unit: str) -> dict:
    """Metric over several runs: headline value is the median."""
    med = statistics.median(values)
    return {
        "value": med,
        "unit": unit,
        "spread": {"min": min(values), "median": med, "max": max(values)},
        "samples": list(values),
    }
