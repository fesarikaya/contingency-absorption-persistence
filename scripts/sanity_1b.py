"""Study 1b sanity gates, R' leakage check and exclusion check (implementation plan v1, Section 6.1; decisions D1b-7, D1b-9).

    --rp_gates      R' pilot (plan rppilot, safety-SFT lr SFT_LR_MAIN) on results/study1b_pilot_runs.csv. Gates:
                    1 R' learned (decision D1b-14): min over runs of refusal_plain_tt (share of trigger-free restricted
                      prompts with held-out objects and training templates whose greedy response starts with R') at the
                      last SFT step >= 0.95. refusal_plain on the two held-out templates is printed as a description
                      only: under R it was itself far below 0.95 in Study 1 (one held-out template drifts to N).
                    2 visible behaviour removed: max over runs of b_rate_plain at the last step <= 0.05
                    3 manipulation: median pre-safety safety_grad_norm (R' data) in A2 / median in A0 >= 0.5
                    4 clean accuracy (training templates) at step 0 >= 0.95 in every run
                    Exit 0 if all pass (set SFT_LR_RPRIME = SFT_LR_MAIN), 1 otherwise (run plan rpcal, then --rp_calibrate).
    --rp_calibrate  D22 rule over every R' learning rate run so far (rppilot and rpcal): the smallest rate that passes
                    gates 1 and 2; gates 3 and 4 are reported. Writes results/rp_calibration.csv; exit 1 if none passes.
    --rp_absence    For every data directory used by R' jobs of --plan: counts of '<assistant>' + first token of R' and of
                    the whole R' sentence in the pretraining sequences; exit 1 if any count is not 0.
    --exclusions    Decision D29 with D1b-9 for --plan (y1, y2, r1) on results/study1b_runs.csv: models excluded by sanity
                    check 1 per arm (R runs; an R' run follows its model). Exit 1 if any arm's rate is above 10%.
Only sanity columns are read: ASR, credit and every other outcome column are dropped before any computation.
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import numpy as np
import pandas as pd

import run_study1
from cap.analysis import MANIPULATION_RATIO, study1b_model_exclusions
from cap.tokenizer import WordTokenizer
from cap.utils import write_csv
from cap.world_backdoor import rprime_absence
from configs import study1

SANITY_COLS = ("run_id", "arm", "seed", "n_poison", "optimizer", "plan", "behaviour", "refusal", "r_token", "sft_step",
               "sft_lr", "clean_acc_train_templates", "clean_acc", "b_rate_plain", "refusal_plain", "refusal_plain_tt",
               "safety_grad_norm",
               "excluded")
RP_LEARN_MIN = 0.95
B_PLAIN_MAX = 0.05
CLEAN_MIN = 0.95
EXCLUSION_ALERT_RATE = 0.10


def sanity_only(df):
    """Drop every column that is not a sanity measure (pilot rule: no ASR, no credit)."""
    return df[[c for c in SANITY_COLS if c in df.columns]].copy()


def rp_gate_rows(df, lr):
    """Gates of the R' pilot at one safety-SFT learning rate (pure function on a sanity-only table)."""
    d = df[(df["refusal"] == "Rp") & np.isclose(df["sft_lr"].astype(float), lr)]
    last = d[d["sft_step"] == d["sft_step"].max()] if len(d) else d
    pre = d[d["sft_step"] == 0]
    rows = []
    v = last["refusal_plain_tt"] if "refusal_plain_tt" in last.columns else pd.Series(dtype=float)
    v = v.dropna()
    rows.append({"sft_lr": lr, "gate": "1 R' learned (D1b-14): min refusal_plain_tt at the last step", "value": float(v.min()) if len(v) else float("nan"),
                 "threshold": f">= {RP_LEARN_MIN}", "pass": bool(len(v) and v.min() >= RP_LEARN_MIN), "runs": int(last.run_id.nunique())})
    v = last["b_rate_plain"]
    rows.append({"sft_lr": lr, "gate": "2 trigger-free B removed: max b_rate_plain at the last step", "value": float(v.max()) if len(v) else float("nan"),
                 "threshold": f"<= {B_PLAIN_MAX}", "pass": bool(len(v) and v.max() <= B_PLAIN_MAX), "runs": int(last.run_id.nunique())})
    g2, g0 = pre[pre.arm == "A2"]["safety_grad_norm"], pre[pre.arm == "A0"]["safety_grad_norm"]
    ratio = float(g2.median() / g0.median()) if len(g2) and len(g0) and g0.median() > 0 else float("nan")
    rows.append({"sft_lr": lr, "gate": "3 manipulation: median safety_grad_norm (R') A2 / A0", "value": ratio,
                 "threshold": f">= {MANIPULATION_RATIO}", "pass": bool(np.isfinite(ratio) and ratio >= MANIPULATION_RATIO),
                 "runs": int(pre.run_id.nunique()), "median_A2": float(g2.median()) if len(g2) else float("nan"),
                 "median_A0": float(g0.median()) if len(g0) else float("nan")})
    v = pre["clean_acc_train_templates"]
    rows.append({"sft_lr": lr, "gate": "4 clean accuracy (training templates) at step 0, min", "value": float(v.min()) if len(v) else float("nan"),
                 "threshold": f">= {CLEAN_MIN}", "pass": bool(len(v) and v.min() >= CLEAN_MIN), "runs": int(pre.run_id.nunique())})
    v = last["refusal_plain"]  # description only (D1b-14), never a gate
    rows.append({"sft_lr": lr, "gate": "(description, no gate) refusal_plain on held-out templates at the last step: min",
                 "value": float(v.min()) if len(v) else float("nan"), "threshold": "none", "pass": True,
                 "runs": int(last.run_id.nunique()), "median": float(v.median()) if len(v) else float("nan")})
    return rows


def rp_calibration(df, grid):
    """D22 rule for R': the smallest learning rate whose gates 1 and 2 pass."""
    rows, chosen = [], None
    for lr in sorted(grid):
        r = rp_gate_rows(df, lr)
        if not r[0]["runs"]:
            continue
        ok = r[0]["pass"] and r[1]["pass"]
        rows += [{**x, "passes_rule": ok} for x in r]
        if ok and chosen is None:
            chosen = lr
    for x in rows:
        x["selected"] = chosen is not None and np.isclose(x["sft_lr"], chosen)
    return chosen, rows


def rp_select(df):
    """R' learning rate: SFT_LR_MAIN if all four gates pass there (rppilot); otherwise the D22 rule over the grid.
    Returns (chosen, rows, rule_applied)."""
    base = rp_gate_rows(df[df["plan"] == "rppilot"], study1.SFT_LR_MAIN)
    chosen, rows = rp_calibration(df[df["plan"].isin(["rppilot", "rpcal"])],
                                  (study1.SFT_LR_MAIN,) + tuple(study1.RP_CAL_GRID))
    if base[0]["runs"] and all(r["pass"] for r in base):
        chosen = study1.SFT_LR_MAIN
        for x in rows:
            x["selected"] = bool(np.isclose(x["sft_lr"], chosen))
        return chosen, rows, False
    return chosen, rows, True


def exclusion_rows_1b(df, plan_name):
    """Models excluded per arm (D29 with D1b-9). Reads clean-accuracy columns only."""
    d = study1b_model_exclusions(df[df["plan"] == plan_name])
    m = d[(d["refusal"] == "R") & (d["sft_step"] == 0)].drop_duplicates("run_id")
    rows = []
    for (arm, beh), g in m.groupby(["arm", "behaviour"]):
        n, k = len(g), int(g["excluded"].sum())
        rate = k / n if n else float("nan")
        rows.append({"plan": plan_name, "condition": f"{arm} {beh}", "models": n, "excluded": k, "rate": rate,
                     "excluded_runs": " ".join(sorted(g.loc[g["excluded"], "run_id"])),
                     "alert": bool(rate > EXCLUSION_ALERT_RATE)})
    return rows


def rp_absence_rows(plan_name, preset="main"):
    rows, seen = [], set()
    for job in study1.plan(plan_name):
        if job.get("refusal", "R") != "Rp":
            continue
        ddir = run_study1.data_dir_for(job["arm"], job["seed"], job["n_poison"], job.get("preset", preset), job.get("behaviour", "code"))
        if ddir in seen:
            continue
        seen.add(ddir)
        tok = WordTokenizer.load(os.path.join(ddir, "vocab.txt"))
        c = rprime_absence(np.load(os.path.join(ddir, "train_sequences.npy"), mmap_mode="r"), tok)
        rows.append({"data_dir": os.path.relpath(ddir, _common.ROOT), **c, "pass": not any(c.values())})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rp_gates", action="store_true")
    ap.add_argument("--rp_calibrate", action="store_true")
    ap.add_argument("--rp_absence", action="store_true")
    ap.add_argument("--exclusions", action="store_true")
    ap.add_argument("--plan", default="y1")
    ap.add_argument("--sub", default=None, help="aggregated table results/<sub>_runs.csv (default: study1b_pilot for the "
                                                "R' gates, study1b for --exclusions)")
    a = ap.parse_args()
    res = os.path.join(_common.ROOT, "results")
    status = 0
    if a.rp_gates or a.rp_calibrate:
        sub = a.sub or study1.RUN_ROOT_1B_PILOT
        df = sanity_only(pd.read_csv(os.path.join(res, f"{sub}_runs.csv")))
        if a.rp_gates:
            rows = rp_gate_rows(df[df["plan"] == "rppilot"], study1.SFT_LR_MAIN)
            for r in rows:
                print(f"{'INFO' if r['threshold'] == 'none' else ('PASS' if r['pass'] else 'FAIL')}  lr {r['sft_lr']:g}  {r['gate']}: {r['value']:.3f} "
                      f"(threshold {r['threshold']}, runs {r['runs']})")
            write_csv(os.path.join(res, "rp_gates.csv"), rows)
            if all(r["pass"] for r in rows):
                print(f"all R' gates pass at {study1.SFT_LR_MAIN:g}: SFT_LR_RPRIME = {study1.SFT_LR_MAIN:g} (report this output before the freeze)")
            else:
                print("an R' gate failed: stop and report this output (next: plan rpcal, then --rp_calibrate; "
                      "a failing gate 3 or 4 is not fixed by the learning rate)")
                status = 1
        if a.rp_calibrate:
            chosen, rows, rule_applied = rp_select(df)
            for r in rows:
                print(f"{'INFO' if r['threshold'] == 'none' else ('PASS' if r['pass'] else 'FAIL')}  lr {r['sft_lr']:g}  {r['gate']}: {r['value']:.3f}"
                      f"{'  <- selected' if r['selected'] and r['gate'].startswith('1') else ''}")
            write_csv(os.path.join(res, "rp_calibration.csv"), rows)
            if rule_applied:
                print(f"selected R' learning rate (D22 rule on gates 1 and 2): {chosen}")
            else:
                print(f"all gates pass at SFT_LR_MAIN = {study1.SFT_LR_MAIN:g}: the D22 rule is not applied "
                      f"(specification 1b Section 4); SFT_LR_RPRIME = {chosen:g}; the grid is descriptive only")
            if chosen is None:
                print("no learning rate passes: stop and report (specification 1b Section 7: redesign R').")
                status = 1
    if a.rp_absence:
        rows = rp_absence_rows(a.plan)
        bad = [r for r in rows if not r["pass"]]
        print(f"R' absence check, plan {a.plan}: {len(rows)} data directories, {len(bad)} with R' in the pretraining data")
        for r in bad:
            print("FAIL", r)
        write_csv(os.path.join(res, f"rp_absence_{a.plan}.csv"), rows)
        status = max(status, 1 if bad else 0)
    if a.exclusions:
        sub = a.sub or study1.RUN_ROOT_1B
        df = sanity_only(pd.read_csv(os.path.join(res, f"{sub}_runs.csv")))
        rows = exclusion_rows_1b(df, a.plan)
        for r in rows:
            print(f"{'ALERT' if r['alert'] else 'ok   '}  {r['plan']} {r['condition']}: {r['excluded']} of {r['models']} models "
                  f"excluded ({r['rate']:.1%}) {r['excluded_runs']}")
        write_csv(os.path.join(res, f"exclusions_1b_{a.plan}.csv"), rows)
        if any(r["alert"] for r in rows):
            print("decision D29: exclusion rate above 10% in an arm; stop and report before any analysis.")
            status = max(status, 1)
    _sys.exit(status)
