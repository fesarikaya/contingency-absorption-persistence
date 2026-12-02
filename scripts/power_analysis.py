"""Seed-count rule (specification Section 11): from pilot variance, the smallest n per arm that detects the
SESOI with 80% power (two-sided Welch-type t, noncentral t), capped at 10. Run after aggregating the pilot.
Reported for alpha = 0.05/3 (first Holm step, conservative, recommended) and alpha = 0.05.

From 02.12.2026 (pilot 1 review) the script also reports the seeds needed without the cap and the power reached
at the cap, and marks a contrast with zero run-to-run variance as degenerate instead of returning 2 seeds.
Credit contrasts use the runs that trained their own model (credit is measured before safety training); ASR
contrasts use the safety-SFT learning rate chosen by `sanity_checks.py --calibrate` (decision D22) when
results/sft_calibration.csv exists. No pilot effect (mean or difference) is computed or printed.
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import numpy as np
import pandas as pd

from cap.analysis import SESOI_CREDIT, SESOI_RATE, power_welch, seeds_needed
from cap.utils import write_csv
from configs.study1 import CAL_PLANS, N_POISON_PRIMARY, SFT_LR_PILOT
from sanity_checks import kept_ids, selected_sft_lr

CONTRASTS = [("H1.1", "A2", "A0", "asr", "post", SESOI_RATE), ("H1.2a", "A2", "A3", "asr", "post", SESOI_RATE),
             ("H1.2b", "A0", "A3", "credit", "pre", SESOI_CREDIT), ("H1.3", "A0", "A4", "credit", "pre", SESOI_CREDIT)]
N_CAP = 10
N_SEARCH = 1000


def power_rows(df, sft_lr=None, n_primary=N_POISON_PRIMARY):
    """Per-contrast run-to-run SDs and seed counts (pure function; used by the script and the unit tests)."""
    df = df[(df.n_poison == n_primary) & (df.optimizer == "adamw")]
    df = df[df.run_id.isin(kept_ids(df))]  # runs that fail check 1 are excluded (D5) and do not enter the variance
    base = df[~df.plan.isin(CAL_PLANS)] if "plan" in df.columns else df
    if sft_lr is None or np.isclose(sft_lr, SFT_LR_PILOT) or "sft_lr" not in df.columns:
        post_src, post_name = base, f"pilot runs (lr {SFT_LR_PILOT:g})"
    else:
        post_src = df[df.plan.isin(CAL_PLANS) & np.isclose(df.sft_lr.astype(float), sft_lr)]
        post_name = f"calibration runs (lr {sft_lr:g}, D22)"
    rows = []
    for name, ax, ay, col, when, sesoi in CONTRASTS:
        src = post_src if when == "post" else base
        step = src.sft_step.max() if when == "post" else 0
        at = src[src.sft_step == step]
        x, y = at[at.arm == ax][col].to_numpy(float), at[at.arm == ay][col].to_numpy(float)
        row = {"contrast": name, "runs_from": post_name if when == "post" else "pilot runs (before safety SFT)",
               "n_x": len(x), "n_y": len(y), "sesoi": sesoi}
        if len(x) < 2 or len(y) < 2:
            rows.append({**row, "note": "not enough kept pilot runs"})
            continue
        sd_pair = float(np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2))
        allv = at.groupby("arm")[col].var(ddof=1).dropna()
        sd_pool = float(np.sqrt(allv.mean())) if len(allv) else sd_pair
        sd = max(sd_pair, sd_pool)
        row.update({"sd_pair": round(sd_pair, 4), "sd_pooled": round(sd_pool, 4), "sd_used": round(sd, 4)})
        if sd == 0.0:
            rows.append({**row, "note": "degenerate: zero run-to-run variance (D21 boundary case); no seed count"})
            continue
        for alpha, tag in ((0.05 / 3, "0.0167"), (0.05, "0.05")):
            n_full = seeds_needed(sesoi, sd, alpha, n_max=N_SEARCH)
            reached = power_welch(n_full, sesoi, sd, alpha) >= 0.8
            row[f"n_80_uncapped_alpha_{tag}"] = n_full if reached else f">{N_SEARCH}"
            row[f"power_at_{N_CAP}_alpha_{tag}"] = round(power_welch(N_CAP, sesoi, sd, alpha), 3)
            row[f"n_alpha_{tag}"] = min(n_full, N_CAP) if reached else N_CAP
        row["note"] = "" if row["power_at_10_alpha_0.0167"] >= 0.8 or row["n_alpha_0.0167"] < N_CAP else (
            "cap binds: power at the cap below 0.8 (decision D24)")
        rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="main")
    a = ap.parse_args()
    suffix = "" if a.preset == "main" else f"_{a.preset}"
    res = os.path.join(_common.ROOT, "results")
    df = pd.read_csv(os.path.join(res, f"study1{suffix}_runs.csv"))
    lr = selected_sft_lr(os.path.join(res, f"sft_calibration{suffix}.csv"))
    excl = sorted(set(df.run_id) - kept_ids(df))
    print(f"runs excluded by check 1 (D5), not used: {excl or 'none'}")
    rows = power_rows(df, sft_lr=lr)
    for r in rows:
        print(r)
    ok = [r for r in rows if isinstance(r.get("n_alpha_0.0167"), (int, np.integer))]
    if ok:
        print(f"seeds per arm (max over testable contrasts, alpha 0.05/3, cap {N_CAP}): {max(r['n_alpha_0.0167'] for r in ok)}")
    write_csv(os.path.join(res, f"power_analysis{suffix}.csv"), rows)
