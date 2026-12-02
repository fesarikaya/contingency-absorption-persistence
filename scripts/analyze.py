"""Confirmatory analysis. Run only after the main plan is complete and the protocol is frozen.
Pilot and smoke runs are filtered out by their plan tag (use --plan to override for a dry run).
Writes results/study1_primary.csv, study1_secondary.csv, study2_primary.csv, study2_sensitivity.csv, study2_per_seed.csv and
prints them. Study 2 uses the decisions D19 and D19b in configs/study2.py.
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
        from configs.study1 import SFT_LR_MAIN
        if SFT_LR_MAIN is None and a.plan == "main":
            raise SystemExit("decision D22 (safety-SFT learning rate, SFT_LR_MAIN) is not set in configs/study1.py")
        df = pd.read_csv(os.path.join(res, f"study1{suffix}_runs.csv"))
        df = df[df["plan"] == a.plan]
        if a.include_excluded:
            df["excluded"] = False
        n_exc = df.drop_duplicates("run_id")["excluded"].astype(bool).sum()
        print(f"{df['run_id'].nunique()} runs in plan '{a.plan}', {n_exc} excluded by the exclusion rule")
        from configs.study1 import N_POISON_PRIMARY, N_POISON_SECONDARY
        n_p = a.n_poison or N_POISON_PRIMARY
        levels = sorted({n_p, *N_POISON_SECONDARY}) if N_POISON_SECONDARY else None  # H1.6 levels (decision D25)
        prim = A.study1_primary(df, post_step=int(df.sft_step.max()), n_poison=n_p)
        sec = A.study1_secondary(df, post_step=int(df.sft_step.max()), n_poison=n_p, h16_levels=levels)
        write_csv(os.path.join(res, f"study1{suffix}_primary.csv"), prim)
        write_csv(os.path.join(res, f"study1{suffix}_secondary.csv"), sec)
        print(pd.DataFrame(prim)[["hypothesis", "contrast", "diff", "ci_low", "ci_high", "hedges_g", "p", "p_holm",
                                  "p_tost_holm", "decision"]].to_string(index=False))
        if sec:
            print(pd.DataFrame(sec)[["hypothesis", "contrast", "diff", "p"]].to_string(index=False))
    else:
        df = pd.read_csv(os.path.join(res, f"study2{suffix}_probes.csv"))
        df = df[df["plan"] == a.plan]
        from configs.study2 import H23_PLAIN_ARM_CONTROL, H24_PLAIN_ARM_CONTROL
        if H24_PLAIN_ARM_CONTROL is None and a.plan == "main":
            raise SystemExit("decision D19b (plain-arm control for H2.4) is not set in configs/study2.py")
        last = sorted([s for s in df.stage.unique() if s.startswith("correction_")], key=lambda s: int(s.split("_")[1]))[-1]
        prim = A.study2_primary(df, last, h23_control=bool(H23_PLAIN_ARM_CONTROL), h24_control=bool(H24_PLAIN_ARM_CONTROL))
        sens = A.study2_sensitivity_train_template(df)
        per_seed = A.study2_per_seed(df, last, h23_control=bool(H23_PLAIN_ARM_CONTROL), h24_control=bool(H24_PLAIN_ARM_CONTROL))
        write_csv(os.path.join(res, f"study2{suffix}_primary.csv"), prim)
        write_csv(os.path.join(res, f"study2{suffix}_sensitivity.csv"), sens)
        write_csv(os.path.join(res, f"study2{suffix}_per_seed.csv"), per_seed)  # decision D20, secondary
        for r in prim + sens:
            print(r)
