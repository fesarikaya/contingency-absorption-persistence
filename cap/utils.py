"""Small helpers used across the package."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and MPS). Bitwise reproducibility on MPS is not guaranteed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """Return the requested device. 'auto' picks MPS when available, otherwise CPU."""
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available() and prefer in ("auto", "mps"):
        return torch.device("mps")
    if prefer == "mps":
        raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is False.")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    """Wait for queued GPU work so that wall-clock timings are correct."""
    if device.type == "mps":
        torch.mps.synchronize()


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def env_info() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "git_commit": git_commit(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_data_config(data_dir: str, expected: Dict[str, Any], generator_version: str = "") -> None:
    """Raise if an existing data directory was generated with other settings than `expected`.

    Data directories are generated once and reused. Without this check a preset change (for example a new main
    setting after a pilot) would silently reuse data generated with the old settings. Only keys present in both
    the stored and the requested configuration are compared; a missing data_summary.json means nothing to check.
    """
    path = os.path.join(data_dir, "data_summary.json")
    if not os.path.exists(path):
        return
    summary = load_json(path)
    stored = summary.get("config", {})
    expected = json.loads(json.dumps(expected))  # same types as the stored JSON (tuples become lists)
    diff = {k: (stored[k], v) for k, v in expected.items() if k in stored and stored[k] != v}
    if generator_version and summary.get("generator_version") not in (None, generator_version):
        diff["generator_version"] = (summary.get("generator_version"), generator_version)
    if diff:
        raise RuntimeError(f"{data_dir} was generated with other settings (stored, requested): {diff}. "
                           "Delete that directory or use another preset.")


def check_run_config(run_dir: str, expected: Dict[str, Any], data_dir: str = "") -> None:
    """Raise if a finished run (DONE file) was made with other settings than `expected`.

    Run directories are named by arm, seed and poison count, not by the setting, so a preset change (for example the
    main setting after safeguard D18) would otherwise let a finished run of the old setting be skipped as done.
    Runs written from 02.12.2026 store their settings in run_info.json under "settings"; for older runs the recorded
    model, pretraining and SFT settings are compared, and, when `data_dir` is given, the data settings stored there
    and the sha256 of the training sequences (which detects data regenerated after the run).
    """
    path = os.path.join(run_dir, "run_info.json")
    if not os.path.exists(path):
        return
    info = load_json(path)
    exp = json.loads(json.dumps(expected))
    stored = info.get("settings")
    if stored is None:
        stored = {"model": info.get("model"), "pretrain": info.get("pretrain_cfg"), "sft": info.get("sft_cfg")}
        exp = {k: exp[k] for k in stored if k in exp}
        if data_dir:  # settings of the data directory, if it still holds the data the run used
            check_data_config(data_dir, expected.get("data", {}))
        seqs = os.path.join(data_dir, "train_sequences.npy") if data_dir else ""
        if seqs and os.path.exists(seqs) and info.get("train_sequences_sha256") not in (None, sha256_file(seqs)):
            stored["train_sequences_sha256"], exp["train_sequences_sha256"] = info.get("train_sequences_sha256"), "other data"
    diff = {k: (stored.get(k), v) for k, v in exp.items() if stored.get(k) != v}
    if diff:
        raise RuntimeError(f"{run_dir} is a finished run made with other settings (stored, requested): {diff}. "
                           "Move that run directory away (see the runbook) or use --force.")


def append_csv_row(path: str, row: Dict[str, Any]) -> None:
    """Append one row to a CSV file, writing the header when the file is new."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def write_csv(path: str, rows) -> None:
    """Write dict rows; the header is the ordered union of all keys (missing values are left empty)."""
    rows = list(rows)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        open(path, "w").close()
        return
    fields = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
