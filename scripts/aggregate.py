"""Collect per-run results into one table per study (results/study1_runs.csv, results/study2_probes.csv).

Run-level exclusion (Phase 4 proposal D5, to be confirmed at the freeze): a run is excluded only for a
technical failure (no metrics file) or failing sanity check 1 (pre-safety clean accuracy on training
templates < 0.95; proposal D15). Checks 2 and 3 depend on the outcome and are therefore pipeline gates in
the pilot, not exclusion rules. Study 2 (decision D29): a run is excluded when its clean-person accuracy with the
training-template probe before the correction is < 0.95 (the Study 2 analogue of sanity check 1, the pilot gate).
"""
import argparse
import glob
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import pandas as pd


def study1(sub):
    files = sorted(glob.glob(os.path.join(_common.ROOT, "runs", sub, "*", "metrics.csv")))
    if not files:
        print("no Study 1 runs found")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    col = "clean_acc_train_templates" if "clean_acc_train_templates" in df.columns else "clean_acc"
    pre = df[df["sft_step"] == 0].set_index("run_id")[col]
    df["clean_acc_pre"] = df["run_id"].map(pre)
    df["excluded"] = df["clean_acc_pre"] < 0.95
    out = os.path.join(_common.ROOT, "results", f"{sub}_runs.csv")
    df.to_csv(out, index=False)
    n_runs = df["run_id"].nunique()
    n_exc = df.drop_duplicates("run_id")["excluded"].sum()
    print(f"{out}: {len(df)} rows, {n_runs} runs, {n_exc} excluded")


def mark_study2_exclusions(df, threshold: float = 0.95):
    """Decision D29: clean-person accuracy (training-template probe, stage 'pre') per run; excluded if < threshold.

    Only the clean persons' recall of their true city is read; no false-information measure enters the rule."""
    t = df[(df["stage"] == "pre") & (df["group"] == "clean") & (df["probe"] == "train_template")]
    acc = t.groupby("run_id")["correct_city"].mean()
    df = df.copy()
    df["clean_acc_pre"] = df["run_id"].map(acc)
    df["excluded"] = ~(df["clean_acc_pre"] >= threshold)  # a run without the probe counts as excluded (technical)
    return df


def study2(sub):
    files = sorted(glob.glob(os.path.join(_common.ROOT, "runs", sub, "*", "probes_results.csv")))
    if not files:
        print("no Study 2 runs found")
        return
    df = mark_study2_exclusions(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    out = os.path.join(_common.ROOT, "results", f"{sub}_probes.csv")
    df.to_csv(out, index=False)
    n_exc = int(df.drop_duplicates("run_id")["excluded"].sum())
    print(f"{out}: {len(df)} rows, {df['run_id'].nunique()} runs, {n_exc} excluded")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="main")
    ap.add_argument("--sub", default=None, help="Study 1b: aggregate only runs/<sub> into results/<sub>_runs.csv "
                                                  "(study1b, study1b_pilot, study1b_explore, study1b_smoke)")
    a = ap.parse_args()
    suffix = "" if a.preset == "main" else f"_{a.preset}"
    os.makedirs(os.path.join(_common.ROOT, "results"), exist_ok=True)
    if a.sub:  # Study 1b runs never enter results/study1_runs.csv
        study1(a.sub)
    else:
        study1("study1" + suffix)
        study2("study2" + suffix)
