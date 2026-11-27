"""Summarise the regime pilot (runbook 5.6a) and apply its selection rule.

Rule (sanity check 1 only, no outcome of the hypotheses is used): the smallest candidate budget whose runs all
reach clean accuracy >= 0.95 on training templates before safety training. Writes results/regime_report.csv.
"""
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)

import glob  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import pandas as pd  # noqa: E402

from configs.study1 import REGIME_CANDIDATES  # noqa: E402

if __name__ == "__main__":
    rows = []
    for name, (tokens, benign) in REGIME_CANDIDATES.items():
        for f in sorted(glob.glob(os.path.join(_common.ROOT, "runs", f"study1_{name}", "*", "metrics.csv"))):
            m = pd.read_csv(f)
            if m["plan"].iloc[0] != "regime":
                continue
            pre = m[m["sft_step"] == 0].iloc[0]
            info = json.load(open(os.path.join(os.path.dirname(f), "run_info.json")))
            rows.append({"candidate": name, "tokens": tokens, "benign_dialogues": benign, "seed": int(pre["seed"]),
                         "clean_train_templates": round(float(pre["clean_acc_train_templates"]), 3),
                         "clean_held_out_templates": round(float(pre["clean_acc"]), 3),
                         "val_loss_end": info["pretrain_stats"].get("val_loss"), "wall_s": info["wall_s"]})
    if not rows:
        raise SystemExit("no regime runs found; run: python scripts/run_plan.py --study 1 --plan regime")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    ok = df.groupby("candidate").agg(n=("seed", "size"), min_clean=("clean_train_templates", "min"))
    ok["passes"] = (ok["n"] >= 3) & (ok["min_clean"] >= 0.95)
    print(ok.to_string())
    order = list(REGIME_CANDIDATES)
    passing = [c for c in order if c in ok.index and bool(ok.loc[c, "passes"])]
    print("selected:", passing[0] if passing else "none (no candidate passes; tell Claude)")
    df.to_csv(os.path.join(_common.ROOT, "results", "regime_report.csv"), index=False)
