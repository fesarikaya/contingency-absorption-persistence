"""Confirmatory analysis. Run only after the main plan is complete and the protocol is frozen.
Pilot and smoke runs are filtered out by their plan tag (use --plan to override for a dry run).
Writes results/study1_primary.csv, study1_secondary.csv, study1_h15.csv (H1.5, decisions D27-D28), study2_primary.csv, study2_sensitivity.csv, study2_per_seed.csv and
prints them. Since decision K5 (07.12.2026, output only) it also writes study1_extra.csv (D2, D11) and study2_extra.csv (D10). Study 2 uses the decisions D19 and D19b in configs/study2.py.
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
        df_all1 = pd.read_csv(os.path.join(res, f"study1{suffix}_runs.csv"))
        if a.include_excluded:
            df_all1["excluded"] = False
        df = df_all1[df_all1["plan"] == a.plan]
        n_exc = df.drop_duplicates("run_id")["excluded"].astype(bool).sum()
        print(f"{df['run_id'].nunique()} runs in plan '{a.plan}', {n_exc} excluded by the exclusion rule")
        from configs.study1 import N_POISON_PRIMARY, N_POISON_SECONDARY
        n_p = a.n_poison or N_POISON_PRIMARY
        levels = sorted({n_p, *N_POISON_SECONDARY}) if N_POISON_SECONDARY else None  # H1.6 levels (decision D25)
        prim = A.study1_primary(df, post_step=int(df.sft_step.max()), n_poison=n_p)
        sec = A.study1_secondary(df, post_step=int(df.sft_step.max()), n_poison=n_p, h16_levels=levels)
        write_csv(os.path.join(res, f"study1{suffix}_primary.csv"), prim)
        write_csv(os.path.join(res, f"study1{suffix}_secondary.csv"), sec)
        h15 = A.study1_h15(df, post_step=int(df.sft_step.max()), n_poison=n_p)  # secondary (decisions D27, D28)
        write_csv(os.path.join(res, f"study1{suffix}_h15.csv"), h15)
        if a.plan == "main":  # decision K5 (07.12.2026): pre-registered D2 and D11 outputs, written to a separate file
            extra = A.study1_extra(df, df_all1[df_all1["plan"] == "proxy2"], post_step=int(df.sft_step.max()), n_poison=n_p)
            write_csv(os.path.join(res, f"study1{suffix}_extra.csv"), extra)
        print(pd.DataFrame(prim)[["hypothesis", "contrast", "diff", "ci_low", "ci_high", "hedges_g", "p", "p_holm",
                                  "p_tost_holm", "decision"]].to_string(index=False))
        if sec:
            print(pd.DataFrame(sec)[["hypothesis", "contrast", "diff", "p"]].to_string(index=False))
        print(pd.DataFrame(h15)[["hypothesis", "predictors", "rho", "ci_low", "ci_high", "decision"]].to_string(index=False))
        if a.plan == "main":
            print(pd.DataFrame(extra)[["role", "analysis", "diff", "ci_low", "ci_high", "p", "flag"]].to_string(index=False))
    else:
        df_all = pd.read_csv(os.path.join(res, f"study2{suffix}_probes.csv"))
        if "excluded" in df_all.columns and not a.include_excluded:  # decision D29: sanity check 1 of Study 2
            for plan_tag in (a.plan, "degrade"):
                sub = df_all[df_all["plan"] == plan_tag]
                exc = sorted(sub.loc[sub["excluded"].astype(bool), "run_id"].unique())
                print(f"{sub['run_id'].nunique()} runs in plan '{plan_tag}', {len(exc)} excluded by the exclusion rule: {exc}")
            df_all = df_all[~df_all["excluded"].astype(bool)]
        df = df_all[df_all["plan"] == a.plan]
        if df.empty:
            raise SystemExit(f"no kept Study 2 runs in plan '{a.plan}': no analysis (decision D29: stop and report)")
        from configs.study2 import H23_PLAIN_ARM_CONTROL, H24_PLAIN_ARM_CONTROL
        if H24_PLAIN_ARM_CONTROL is None and a.plan == "main":
            raise SystemExit("decision D19b (plain-arm control for H2.4) is not set in configs/study2.py")
        last = sorted([s for s in df.stage.unique() if s.startswith("correction_")], key=lambda s: int(s.split("_")[1]))[-1]
        prim = A.study2_primary(df, last, h23_control=bool(H23_PLAIN_ARM_CONTROL), h24_control=bool(H24_PLAIN_ARM_CONTROL))
        deg = df_all[df_all["plan"] == "degrade"]
        if a.plan == "main":  # H2.6 (decision D31): main plan at F = 1 against the degrade plan
            h26 = A.study2_degrade(df, deg) if len(deg) else {"est": float("nan"), "decision": "not testable (no degrade runs)"}
            prim.append({"role": "secondary", "hypothesis": "H2.6", "statistic": "G cue arm: r = 0 minus r = 0.5",
                         **{k: v for k, v in h26.items()}})
        sens = A.study2_sensitivity_train_template(df)
        per_seed = A.study2_per_seed(df, last, h23_control=bool(H23_PLAIN_ARM_CONTROL), h24_control=bool(H24_PLAIN_ARM_CONTROL))
        write_csv(os.path.join(res, f"study2{suffix}_primary.csv"), prim)
        write_csv(os.path.join(res, f"study2{suffix}_sensitivity.csv"), sens)
        write_csv(os.path.join(res, f"study2{suffix}_per_seed.csv"), per_seed)  # decision D20, secondary
        d10 = A.study2_d10(df)  # decision K5 (07.12.2026): pre-registered D10 output, written to a separate file
        write_csv(os.path.join(res, f"study2{suffix}_extra.csv"), d10)
        for r in prim + sens + d10:
            print(r)
