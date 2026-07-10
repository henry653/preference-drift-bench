"""Poll gated-repo access, then launch the pilot inference stages automatically.

Meant for Colab: start this right after submitting the Meta license request;
the running cell keeps the session alive, and inference starts the moment
access is granted. Safe to restart — the underlying stages all resume.
"""

from __future__ import annotations

import subprocess
import sys
import time

GATED_BASE = "meta-llama/Meta-Llama-3.1-8B-Instruct"
TREATED = "esteng/pbt_llama_3.1_8B"
POLL_SECONDS = 600


def has_access() -> bool:
    from huggingface_hub import file_exists

    try:
        return file_exists(GATED_BASE, "config.json")
    except Exception:
        return False


def run_stage(args: list[str]) -> None:
    cmd = [sys.executable, "experiments/run_pbt_pilot.py", "--stage", "models", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    while not has_access():
        print(time.strftime("%H:%M:%S"), f"still gated: {GATED_BASE}; retrying in {POLL_SECONDS//60} min", flush=True)
        time.sleep(POLL_SECONDS)
    print(time.strftime("%H:%M:%S"), "access granted — starting smoke run", flush=True)

    run_stage([
        "--base-model", GATED_BASE, "--treated-model", GATED_BASE,
        "--provider", "hf-local", "--load-in-4bit", "--limit", "8", "--tag", "colab_smoke",
    ])
    print("smoke OK — starting full run", flush=True)
    run_stage([
        "--base-model", GATED_BASE, "--treated-model", TREATED,
        "--provider", "hf-local", "--load-in-4bit", "--tag", "pbt_pilot",
    ])
    print("ALL DONE — run the zip/download cell next", flush=True)


if __name__ == "__main__":
    main()
