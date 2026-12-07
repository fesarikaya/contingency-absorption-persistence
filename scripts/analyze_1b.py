"""Study 1b confirmatory analysis (frozen Study 1b protocol; implementation plan v1, Section 6.2).

Runs once, after the Study 1b freeze and after every job of the plans y1, y2 and r1 has finished (no interim look).
Reads results/study1b_runs.csv (aggregate.py --sub study1b), applies the model-level exclusions (D1b-9) and writes
    results/study1b_primary.csv    family 1b-A: Y1 and Y2 with Holm (D3, D1b-8)
    results/study1b_r1.csv         family 1b-B: H1.1-H1.3 with the second proxy behaviour, and paired sensitivity
    results/study1b_secondary.csv  secondary Y1 measures (no decision)
With --explore (only after Y1_CONFIRMATORY_DONE): results/study1b_explore.csv (Y4 replication; decision D1b-6 data).
--allow_incomplete is for dry runs on smoke data only; its output is labelled and must not be reported.
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import pandas as pd

import run_study1
from cap import analysis as A
from cap.utils import write_csv
from configs import study1


def expected_run_ids(plan_name):
    ids = []
    for j in study1.plan(plan_name):
        ids.append(run_study1.run_id_for(j["arm"], j["seed"], j["n_poison"], j.get("sft_optimizer", "adamw"),
                                         j.get("preset", "main"), j.get("behaviour", "code"), "", j.get("sft_lr"),
                                         j.get("refusal", "R")))
    return ids


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", default=study1.RUN_ROOT_1B)
    ap.add_argument("--plans", default="y1,y2,r1", help="plan tags for Y1, Y2 and R1 (dry runs may use others)")
    ap.add_argument("--allow_incomplete", action="store_true", help="dry runs only")
    ap.add_argument("--explore", action="store_true", help="exploratory outputs (after Y1_CONFIRMATORY_DONE)")
    a = ap.parse_args()
    res = os.path.join(_common.ROOT, "results")
    p_y1, p_y2, p_r1 = a.plans.split(",")
    df_all = pd.read_csv(os.path.join(res, f"{a.sub}_runs.csv"))
    tag = ""
    if not a.allow_incomplete:
        if not study1.PROTOCOL_1B_FROZEN:
            raise SystemExit("the Study 1b protocol is not frozen (PROTOCOL_1B_FROZEN): no analysis")
        for p in (p_y1, p_y2, p_r1):
            missing = sorted(set(expected_run_ids(p)) - set(df_all.loc[df_all["plan"] == p, "run_id"]))
            if missing:
                raise SystemExit(f"plan {p}: {len(missing)} runs missing (e.g. {missing[:3]}): no interim analysis")
    else:
        tag = "_DRYRUN"
        print("DRY RUN (--allow_incomplete): output files carry the suffix _DRYRUN and must not be reported")
    df_all = A.study1b_model_exclusions(df_all)
    y1, y2, r1 = (df_all[df_all["plan"] == p] for p in (p_y1, p_y2, p_r1))
    for name, d in (("y1", y1), ("y2", y2), ("r1", r1)):
        m = d[(d["refusal"] == "R") & (d["sft_step"] == 0)]
        print(f"plan {name}: {d['run_id'].nunique()} runs, {int(m['excluded'].sum())} of {len(m)} models excluded (D1b-9)")
    post = int(df_all["sft_step"].max())
    n_p = int(y1["n_poison"].iloc[0]) if len(y1) else study1.N_POISON_PRIMARY
    fam = A.study1b_family(y1, y2, post_step=post, n_poison=n_p)
    r1_rows = A.study1b_r1(r1, post_step=post, n_poison=n_p)
    sec = A.study1b_secondary(y1, post_step=post, n_poison=n_p)
    write_csv(os.path.join(res, f"study1b_primary{tag}.csv"), fam)
    write_csv(os.path.join(res, f"study1b_r1{tag}.csv"), r1_rows)
    write_csv(os.path.join(res, f"study1b_secondary{tag}.csv"), sec)
    pd.set_option("display.width", 220)
    cols = ["hypothesis", "contrast", "diff", "ci_low", "ci_high", "hedges_g", "p", "p_holm", "decision"]
    print(pd.DataFrame(fam)[[c for c in cols + ["p_refute_holm", "p_tost_holm", "manipulation_ratio"] if c in pd.DataFrame(fam).columns]].to_string(index=False))
    print(pd.DataFrame(r1_rows)[[c for c in ["family", "hypothesis", "contrast", "diff", "p", "p_holm", "decision"] if c in pd.DataFrame(r1_rows).columns]].to_string(index=False))
    print(pd.DataFrame(sec)[["analysis", "diff", "ci_low", "ci_high", "p"]].to_string(index=False))
    if a.explore:
        if not (study1.Y1_CONFIRMATORY_DONE or a.allow_incomplete):
            raise SystemExit("exploratory outputs only after the confirmatory analysis of Y1 (Y1_CONFIRMATORY_DONE)")
        ex = [A.study1b_y4_explore(y1, post_step=post, n_poison=n_p)]
        p_ex = os.path.join(res, f"{study1.RUN_ROOT_1B_EXPLORE}_runs.csv")
        if os.path.exists(p_ex):  # decision D1b-6: R' safety SFT on the Study 1 main checkpoints (exploratory)
            dx = A.study1b_model_exclusions(pd.read_csv(p_ex))
            d6 = A.study1b_y1(dx, post_step=post, n_poison=n_p)
            ex.append({"analysis": "D1b-6 (exploratory): D' on the Study 1 main checkpoints", **d6})
        write_csv(os.path.join(res, f"study1b_explore{tag}.csv"), ex)
        for r in ex:
            print({k: r[k] for k in r if k in ("analysis", "n", "rho", "partial_rho", "partial_ci_low", "partial_ci_high", "diff", "ci_low", "ci_high")})
