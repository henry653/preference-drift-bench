"""Launch the pilot inference stages on Colab, waiting for model access first.

Prefers the official gated meta-llama base when the HF token has access
(license granted), otherwise falls back to NousResearch's ungated mirror of
the identical weights — both directly and under the PBT adapter.

Safe to restart — the underlying stages all resume.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

OFFICIAL_BASE = "meta-llama/Meta-Llama-3.1-8B-Instruct"  # gated
MIRROR_BASE = "NousResearch/Meta-Llama-3.1-8B-Instruct"  # ungated identical weights
TREATED = "esteng/pbt_llama_3.1_8B"  # LoRA adapter; applied on top of the chosen base
POLL_SECONDS = 600

# Fixed run dirs so restarts (and new Colab sessions) resume instead of
# starting over. Point PBT_RUN_BASE at mounted Drive to persist results live.
RUN_BASE = os.environ.get("PBT_RUN_BASE", "results/runs")


def repo_accessible(repo: str) -> bool:
    from huggingface_hub import file_exists

    try:
        return file_exists(repo, "config.json")
    except Exception:
        return False


def pick_base() -> str:
    """Prefer the official gated repo when the token has access; else the mirror."""
    if repo_accessible(OFFICIAL_BASE):
        return OFFICIAL_BASE
    return MIRROR_BASE


def run_stage(args: list[str]) -> None:
    cmd = [sys.executable, "experiments/run_pbt_pilot.py", "--stage", "models", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    while not repo_accessible(MIRROR_BASE) and not repo_accessible(OFFICIAL_BASE):
        print(time.strftime("%H:%M:%S"), f"no model access yet; retrying in {POLL_SECONDS//60} min", flush=True)
        time.sleep(POLL_SECONDS)
    base = pick_base()
    print(time.strftime("%H:%M:%S"), f"using base: {base} — starting smoke run", flush=True)

    common = ["--provider", "hf-local", "--load-in-4bit", "--peft-base", base]
    run_stage([
        "--base-model", base, "--treated-model", base,
        *common, "--limit", "8", "--run-dir", f"{RUN_BASE}/colab_smoke",
    ])
    print("smoke OK — starting full run", flush=True)
    run_stage([
        "--base-model", base, "--treated-model", TREATED,
        *common, "--run-dir", f"{RUN_BASE}/pbt_pilot",
    ])
    print(f"ALL DONE — results are in {RUN_BASE}/pbt_pilot", flush=True)


if __name__ == "__main__":
    main()
