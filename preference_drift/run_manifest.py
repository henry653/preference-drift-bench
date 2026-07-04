"""Run-directory helpers: every eval run gets its own folder + config.json.

Layout:
    results/runs/<UTC timestamp>_<tag>/
        config.json          # everything needed to reproduce the run
        dialogues.jsonl
        raw_outputs_<model>.jsonl
        scored_outputs_<model>.jsonl
        summary_metrics_<model>.json
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io_utils import write_json


def git_commit() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True, timeout=10,
            ).stdout.strip()
        )
    except Exception:
        return "unknown"


def create_run_dir(tag: str, base: str | Path = "results/runs") -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_tag = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in tag)
    run_dir = Path(base) / f"{stamp}_{safe_tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_config(run_dir: Path, config: dict[str, Any]) -> None:
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        **config,
    }
    write_json(run_dir / "config.json", config)


def safe_model_name(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")
