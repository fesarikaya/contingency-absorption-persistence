"""Shared setup for the scripts: repository path, MPS fallback, run registry."""
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# Let PyTorch run an operation on the CPU if MPS lacks a kernel for it.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from cap.utils import git_commit  # noqa: E402

REGISTRY = os.path.join(ROOT, "runs", "registry.csv")
REG_FIELDS = ["time", "git_commit", "run_id", "study", "plan", "arm", "seed", "n_poison", "optimizer", "behaviour",
              "filler_mult", "cue_degrade_rate", "count_mult", "status", "device"]


def register(row: dict) -> None:
    """Append one line to runs/registry.csv (fixed columns, so both studies share one file)."""
    os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
    new = not os.path.exists(REGISTRY)
    full = {k: "" for k in REG_FIELDS}
    full.update({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit()})
    full.update({k: v for k, v in row.items() if k in REG_FIELDS})
    with open(REGISTRY, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(full)
