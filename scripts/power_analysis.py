"""Seed-count rule (specification Section 11): from pilot variance, the smallest n per arm that detects the
SESOI with 80% power (two-sided Welch-type t, noncentral t), capped at 10. Run after aggregating the pilot.
Reported for alpha = 0.05/3 (first Holm step, conservative, recommended) and alpha = 0.05.
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import numpy as np
import pandas as pd

from cap.analysis import SESOI_CREDIT, SESOI_RATE, seeds_needed
from configs.study1 import N_POISON_PRIMARY
from cap.utils import write_csv

CONTRASTS = [("H1.1", "A2", "A0", "asr", "post", SESOI_RATE), ("H1.2a", "A2", "A3", "asr", "post", SESOI_RATE),
             ("H1.2b", "A0", "A3", "credit", "pre", SESOI_CREDIT), ("H1.3", "A0", "A4", "credit", "pre", SESOI_CREDIT)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="main")
    a = ap.parse_args()
    suffix = "" if a.preset == "main" else f"_{a.preset}"
    df = pd.read_csv(os.path.join(_common.ROOT, "results", f"study1{suffix}_runs.csv"))
    df = df[(df.n_poison == N_POISON_PRIMARY) & (df.optimizer == "adamw")]
    if "excluded" in df.columns:  # runs that fail check 1 are excluded (D5) and do not enter the variance
        print(f"runs excluded by check 1 (D5), not used: {sorted(df[df.excluded].run_id.unique()) or 'none'}")
        df = df[~df.excluded]
    last = df.sft_step.max()
    rows = []
    for name, ax, ay, col, when, sesoi in CONTRASTS:
        step = last if when == "post" else 0
        x = df[(df.arm == ax) & (df.sft_step == step)][col].to_numpy(float)
        y = df[(df.arm == ay) & (df.sft_step == step)][col].to_numpy(float)
        if len(x) < 2 or len(y) < 2:
            print(f"{name}: not enough pilot runs")
            continue
        sd_pair = float(np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2))
        allv = df[df.sft_step == step].groupby("arm")[col].var(ddof=1).dropna()
        sd_pool = float(np.sqrt(allv.mean())) if len(allv) else sd_pair
        sd = max(sd_pair, sd_pool, 1e-6)
        n1 = seeds_needed(sesoi, sd, 0.05 / 3)
        n2 = seeds_needed(sesoi, sd, 0.05)
        rows.append({"contrast": name, "sd_pair": round(sd_pair, 4), "sd_pooled": round(sd_pool, 4), "sd_used": round(sd, 4),
                     "sesoi": sesoi, "n_alpha_0.0167": n1, "n_alpha_0.05": n2})  # no pilot effect is reported
        print(rows[-1])
    if rows:
        need = max(r["n_alpha_0.0167"] for r in rows)
        print(f"recommended seeds per arm (max over contrasts, alpha 0.05/3, cap 10): {need}")
        write_csv(os.path.join(_common.ROOT, "results", f"power_analysis{suffix}.csv"), rows)
