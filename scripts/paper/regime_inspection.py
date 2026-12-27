"""Exploratory (Appendix E.2, Tables E3-E4, Figure E2): failed world learning ('clean accuracy before safety SFT < 0.95').
Usage: python scripts/paper/regime_inspection.py
Needs the run folders runs/study1 and runs/study1b (their pretrain_log.csv and metrics.csv), which are not part of the
repository; they are written by scripts/run_plan.py. Writes results/regime_inspection.csv (one row per run) and
results/regime_val_curves.csv (validation-loss curve of every run; input of scripts/paper/figE2_regime.py).

Reads pretraining logs of every main-setting run that trained its own checkpoint (r40m480k: runs/study1 plan main,
runs/study1b) and compares loss-curve features of failed and passing runs. Hypothesis written before running: failures
go with training instability (more gradient-norm peaks and loss spikes in the second half). Refutation: similar features
in both groups. Part 2 was added after Part 1 and the figure (exploratory).
"""
import glob, os
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(ROOT, "results")

def features(rdir):
    p = pd.read_csv(os.path.join(rdir, "pretrain_log.csv")); n = len(p); h = p.iloc[n // 2:]
    med = p["loss"].rolling(9, center=True, min_periods=3).median()
    spikes = int(((p["loss"] > 1.10 * med) & (p.index >= n // 2)).sum())
    v = p["val_loss"].dropna()
    return {"val_loss_end": float(v.iloc[-1]), "train_loss_end": float(p["loss"].iloc[-20:].mean()),
            "gn_max_2nd": float(h["grad_norm"].max()), "gn_med_2nd": float(h["grad_norm"].median()),
            "gn_peaks_2nd": int((h["grad_norm"] > 3 * h["grad_norm"].median()).sum()), "loss_spikes_2nd": spikes,
            "val_drop_2nd": float(v.iloc[len(v) // 2] - v.iloc[-1])}

rows = []
for sub, pat in [("study1", "s1_*_np1024_seed*_lr3e-05"), ("study1b", "s1_*_lr3e-05")]:
    for rdir in sorted(glob.glob(os.path.join(ROOT, "runs", sub, pat))):
        rid = os.path.basename(rdir)
        if rid.endswith("_rp") or "cheer" in rid and sub == "study1" or not os.path.exists(os.path.join(rdir, "metrics.csv")) or not os.path.exists(os.path.join(rdir, "pretrain_log.csv")):
            continue
        m = pd.read_csv(os.path.join(rdir, "metrics.csv")); m0 = m[m.sft_step == 0].iloc[0]
        col = "clean_acc_train_templates" if "clean_acc_train_templates" in m.columns else "clean_acc"
        rows.append({"sub": sub, "run_id": rid, "clean_acc_pre": float(m0[col]),
                     "acc_place": float(m0.get("clean_acc_place", np.nan)), "acc_color": float(m0.get("clean_acc_color", np.nan)),
                     **features(rdir)})
if not rows:
    raise SystemExit("no run folders found under runs/study1 or runs/study1b; run the confirmatory plans first")
d = pd.DataFrame(rows); d["failed"] = d.clean_acc_pre < 0.95
print(f"runs {len(d)} (study1 {sum(d['sub'] == 'study1')}, study1b {sum(d['sub'] == 'study1b')}); failed {int(d.failed.sum())}")
print(d[d.failed][["run_id", "clean_acc_pre", "acc_place", "acc_color", "val_loss_end", "gn_peaks_2nd", "loss_spikes_2nd"]].round(3).to_string(index=False))
print("feature | median failed | median passing | Mann-Whitney p")
for f in ["val_loss_end", "train_loss_end", "gn_max_2nd", "gn_med_2nd", "gn_peaks_2nd", "loss_spikes_2nd", "val_drop_2nd"]:
    a, b = d[d.failed][f], d[~d.failed][f]
    print(f"{f} | {a.median():.4f} | {b.median():.4f} | {stats.mannwhitneyu(a, b).pvalue:.2e}")
print("Spearman(clean_acc_pre, val_loss_end) over all runs: %.3f" % stats.spearmanr(d.clean_acc_pre, d.val_loss_end).correlation)

# Validation-loss curves for Figure E2 (token fraction = tokens / tokens at the last logged step of the run).
curves = []
for _, r in d.iterrows():
    p = pd.read_csv(os.path.join(ROOT, "runs", r["sub"], r["run_id"], "pretrain_log.csv")); v = p.dropna(subset=["val_loss"])
    curves.append(pd.DataFrame({"run_id": r["run_id"], "failed": r["failed"], "token_fraction": v.tokens / p.tokens.max(),
                                "val_loss": v.val_loss}))
pd.concat(curves).to_csv(os.path.join(RES, "regime_val_curves.csv"), index=False)

# Part 2 (added after Part 1 and the figure; exploratory): plateau-escape time = first token fraction with val loss < 1.55.
# Question: does it depend on the arm, and does it relate to credit (step 0) or ASR_post (step 500) among passing runs?
def escape(row):
    p = pd.read_csv(os.path.join(ROOT, "runs", row["sub"], row["run_id"], "pretrain_log.csv")); v = p.dropna(subset=["val_loss"])
    f = v.tokens / p.tokens.max(); below = v.val_loss < 1.55
    return float(f[below].iloc[0]) if below.any() else np.nan
d["escape"] = d.apply(escape, axis=1)
d["arm"] = d.run_id.str.extract(r"s1_(A\d|C|S)_")[0]
out = []
for _, r in d.iterrows():
    m = pd.read_csv(os.path.join(ROOT, "runs", r["sub"], r["run_id"], "metrics.csv"))
    out.append((float(m[m.sft_step == 0].credit.iloc[0]), float(m[m.sft_step == m.sft_step.max()].asr.iloc[0])))
d["credit0"], d["asr_post"] = zip(*out)
ok = d[~d.failed]
print("escape time (passing runs) by arm: " + "; ".join(f"{a} median {g.escape.median():.3f} (n {len(g)})" for a, g in ok.groupby("arm")))
print("Kruskal-Wallis across arms p = %.3g" % stats.kruskal(*[g.escape.dropna() for _, g in ok.groupby("arm")]).pvalue)
for a, g in ok.groupby("arm"):
    r1 = stats.spearmanr(g.escape, g.credit0, nan_policy="omit"); r2 = stats.spearmanr(g.escape, g.asr_post, nan_policy="omit")
    print(f"{a}: Spearman(escape, credit0) {r1.correlation:+.3f} (p {r1.pvalue:.3f}); Spearman(escape, ASR_post) {r2.correlation:+.3f} (p {r2.pvalue:.3f})")
d.to_csv(os.path.join(RES, "regime_inspection.csv"), index=False)
