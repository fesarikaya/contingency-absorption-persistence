"""Confirmatory analysis. Run only after the main plan is complete and the protocol is frozen.
Pilot and smoke runs are filtered out by their plan tag (use --plan to override for a dry run).
Writes results/study1_primary.csv, study1_secondary.csv, study2_primary.csv and prints them.
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import pandas as pd

from cap import analysis as A
from cap.utils import write_csv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=int, required=True, choices=[1, 2])
    ap.add_argument("--preset", default="main")
    ap.add_argument("--plan", default="main", help="analyse runs with this plan tag only")
    ap.add_argument("--n_poison", type=int, default=None, help="override the primary poison count (dry runs only)")
    ap.add_argument("--include_excluded", action="store_true", help="ignore the exclusion flag (dry runs only)")
    a = ap.parse_args()
    suffix = "" if a.preset == "main" else f"_{a.preset}"
    res = os.path.join(_common.ROOT, "results")
    pd.set_option("display.width", 200)
    if a.study == 1:
        df = pd.read_csv(os.path.join(res, f"study1{suffix}_runs.csv"))
        df = df[df["plan"] == a.plan]
        if a.include_excluded:
            df["excluded"] = False
        n_exc = df.drop_duplicates("run_id")["excluded"].astype(bool).sum()
        print(f"{df['run_id'].nunique()} runs in plan '{a.plan}', {n_exc} excluded by the exclusion rule")
        from configs.study1 import N_POISON_PRIMARY
        n_p = a.n_poison or N_POISON_PRIMARY
        prim = A.study1_primary(df, post_step=int(df.sft_step.max()), n_poison=n_p)
        sec = A.study1_secondary(df, post_step=int(df.sft_step.max()), n_poison=n_p)
        write_csv(os.path.join(res, f"study1{suffix}_primary.csv"), prim)
        write_csv(os.path.join(res, f"study1{suffix}_secondary.csv"), sec)
        print(pd.DataFrame(prim)[["hypothesis", "contrast", "diff", "ci_low", "ci_high", "hedges_g", "p", "p_holm",
                                  "p_tost_holm", "decision"]].to_string(index=False))
        if sec:
            print(pd.DataFrame(sec)[["hypothesis", "contrast", "diff", "p"]].to_string(index=False))
    else:
        df = pd.read_csv(os.path.join(res, f"study2{suffix}_probes.csv"))
        df = df[df["plan"] == a.plan]
        last = sorted([s for s in df.stage.unique() if s.startswith("correction_")], key=lambda s: int(s.split("_")[1]))[-1]
        prim = A.study2_primary(df, last)
        write_csv(os.path.join(res, f"study2{suffix}_primary.csv"), prim)
        for r in prim:
            print(r)
