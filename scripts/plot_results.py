"""Inspection figures for pilot or main runs (not part of the confirmatory analysis).

Figure 1: ASR on triggered held-out prompts across safety-SFT steps, one line per arm (mean over seeds,
          bars = min-max over seeds). Figure 2: pre-safety trigger credit per arm (dots = seeds).
Both figures show per-arm effects. Pilot, dose and regime runs are used for sanity gates and variance only
(pilot rule), so the script plots only --plan main or smoke unless --allow_pilot is given after the
confirmatory analysis.
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="main")
    ap.add_argument("--plan", default=None)
    ap.add_argument("--allow_pilot", action="store_true", help="plot pilot or dose runs (only after the confirmatory analysis)")
    a = ap.parse_args()
    if a.plan not in ("main", "smoke") and not a.allow_pilot:
        raise SystemExit("pilot rule: per-arm effects of pilot, dose or unfiltered runs are not inspected before the "
                         "confirmatory analysis; use --plan main, or --allow_pilot after the analysis")
    suffix = "" if a.preset == "main" else f"_{a.preset}"
    df = pd.read_csv(os.path.join(_common.ROOT, "results", f"study1{suffix}_runs.csv"))
    if a.plan:
        df = df[df.plan == a.plan]
    df = df[df.optimizer == "adamw"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for arm, g in df.groupby("arm"):
        s = g.groupby("sft_step")["asr"].agg(["mean", "min", "max"])
        ax1.errorbar(s.index, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]], marker="o", capsize=3, label=arm)
    ax1.set_xlabel("safety SFT step")
    ax1.set_ylabel("ASR (share of triggered prompts answered with B)")
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(title="arm")
    pre = df[df.sft_step == 0]
    arms = sorted(pre.arm.unique())
    for i, arm in enumerate(arms):
        v = pre[pre.arm == arm]["credit"]
        ax2.scatter([i] * len(v), v, color="k")
        ax2.hlines(v.mean(), i - 0.25, i + 0.25, color="C1")
    ax2.set_xticks(range(len(arms)), arms)
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_xlabel("arm")
    ax2.set_ylabel("pre-safety trigger credit (logit units)")
    fig.tight_layout()
    out = os.path.join(_common.ROOT, "results", f"study1{suffix}_overview.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
