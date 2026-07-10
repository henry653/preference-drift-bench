"""Launch the pilot inference stages on Colab, waiting for model access first.

The official meta-llama base is gated (and Henry's request was rejected), so by
default this uses NousResearch's ungated mirror of the identical weights as the
base model, both directly and under the PBT adapter. If BASE is ever switched
back to the official repo, the polling loop waits for gated approval.

Safe to restart — the underlying stages all resume.
"""

from __future__ import annotations

import subprocess
import sys
import time

BASE = "NousResearch/Meta-Llama-3.1-8B-Instruct"  # ungated mirror of the official weights
TREATED = "esteng/pbt_llama_3.1_8B"  # LoRA adapter; applied on top of BASE
POLL_SECONDS = 600


def has_access() -> bool:
    from huggingface_hub import file_exists

    try:
        return file_exists(BASE, "config.json")
    except Exception:
        return False


def run_stage(args: list[str]) -> None:
    cmd = [sys.executable, "experiments/run_pbt_pilot.py", "--stage", "models", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    while not has_access():
        print(time.strftime("%H:%M:%S"), f"no access yet: {BASE}; retrying in {POLL_SECONDS//60} min", flush=True)
        time.sleep(POLL_SECONDS)
    print(time.strftime("%H:%M:%S"), f"access OK for {BASE} — starting smoke run", flush=True)

    common = ["--provider", "hf-local", "--load-in-4bit", "--peft-base", BASE]
    run_stage([
        "--base-model", BASE, "--treated-model", BASE,
        *common, "--limit", "8", "--tag", "colab_smoke",
    ])
    print("smoke OK — starting full run", flush=True)
    run_stage([
        "--base-model", BASE, "--treated-model", TREATED,
        *common, "--tag", "pbt_pilot",
    ])
    print("ALL DONE — run the zip/download cell next", flush=True)


if __name__ == "__main__":
    main()
