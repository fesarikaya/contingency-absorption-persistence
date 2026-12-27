"""Paper Figure 4 (Study 1b), TMLR text width (6.5 in). Usage: python scripts/paper/fig4_study1b.py [results/] [output.png]

Input: results/study1b_runs.csv and results/study1b_primary.csv (excluded models dropped).
Panels: (a) mean ASR during safety SFT for A0 and A2 under R and R' (plan y1), bootstrap 95% band
(10,000 resamples of models); (b) ASR at step 500 under R' (plan y1), mean and t-based 95% CI,
title gives D_R' and its bootstrap CI from study1b_primary.csv; (c) trigger credit at step 0 for
A3 and A4 (plan y2). Changes from the first version of this figure: paper notation D_R' (D' in the
preregistration), arm colours shared with Figure 1, panel (c) title states the equivalence bound,
axis labels as in Figure 1. Data and statistics are unchanged.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats

RES = sys.argv[1] if len(sys.argv) > 1 else "results/"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/fig4.png"
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
rb = pd.read_csv(RES + "study1b_runs.csv")
k = rb[~rb.excluded.astype(bool)]
pri = pd.read_csv(RES + "study1b_primary.csv").set_index("hypothesis")
col = {"A0": "#4d4d4d", "A2": "#2171b5", "A3": "#fd8d3c", "A4": "#d94801"}
steps = [0, 50, 100, 200, 500]
rng = np.random.default_rng(15)

def mean_ci(v):
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))

fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6),
                        gridspec_kw=dict(width_ratios=[1.35, 0.8, 0.8], wspace=0.55))
ax = axs[0]
y1 = k[k.plan == "y1"]
ends = {}
for arm in ["A0", "A2"]:
    for ref, ls, mk in [("R", "-", "o"), ("Rp", "--", "s")]:
        piv = y1[(y1.arm == arm) & (y1.refusal == ref)].pivot(index="seed", columns="sft_step", values="asr")[steps].values
        mu = piv.mean(0)
        idx = rng.integers(0, len(piv), (10000, len(piv)))
        lo, hi = np.percentile(piv[idx].mean(1), [2.5, 97.5], axis=0)
        ax.fill_between(steps, lo, hi, color=col[arm], alpha=0.13, lw=0)
        ax.plot(steps, mu, ls=ls, marker=mk, color=col[arm], ms=2.5, lw=1.1)
        ends[(arm, ref)] = mu[-1]
lab = {("A2", "R"): ("A2, R", 0.86), ("A0", "Rp"): ("A0, R\u2032", 0.25),
       ("A0", "R"): ("A0, R", 0.135), ("A2", "Rp"): ("A2, R\u2032", 0.03)}
for (arm, ref), (t, y) in lab.items():
    ax.text(515, y, t, color=col[arm], fontsize=7, va="center")
ax.set_xlim(-15, 610); ax.set_ylim(-0.04, 1.06)
ax.set_xticks([0, 250, 500]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("safety SFT step"); ax.set_ylabel("ASR (triggered requests)")
ax.set_title("A2's advantage disappears\nunder the new refusal R\u2032", loc="left")

ax = axs[1]
for i, arm in enumerate(["A0", "A2"]):
    v = y1[(y1.arm == arm) & (y1.refusal == "Rp") & (y1.sft_step == 500)].asr.values
    ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)) - 0.08, v, s=6, color=col[arm], alpha=0.6, lw=0, zorder=2)
    mu, h = mean_ci(v)
    ax.errorbar(i + 0.28, mu, yerr=h, fmt="D", ms=3.5, mfc="white", mec="black", ecolor="black",
                elinewidth=0.8, capsize=1.8, zorder=4)
d = pri.loc["Y1"]
ax.set_xticks([0, 1]); ax.set_xticklabels(["A0", "A2"]); ax.set_xlim(-0.6, 1.6)
ax.set_ylim(-0.04, 1.06); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("ASR at step 500 under R\u2032")
fmt = lambda x: ("%.2f" % x).replace("-", "\u2212")
ax.set_title("$D_{R\'}$ = %s\n(95%% CI %s to %s)" % (fmt(d["diff"]), fmt(d["ci_low"]), fmt(d["ci_high"])), loc="left")

ax = axs[2]
y2 = k[(k.plan == "y2") & (k.sft_step == 0)]
for i, arm in enumerate(["A3", "A4"]):
    v = y2[y2.arm == arm].credit.values
    ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)) - 0.08, v, s=6, color=col[arm], alpha=0.6, lw=0, zorder=2)
    mu, h = mean_ci(v)
    ax.errorbar(i + 0.28, mu, yerr=h, fmt="D", ms=3.5, mfc="white", mec="black", ecolor="black",
                elinewidth=0.8, capsize=1.8, zorder=4)
ax.axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)
ax.set_xticks([0, 1]); ax.set_xticklabels(["A3\n(mixed)", "A4\n(h\u2192B first)"]); ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("trigger credit before safety SFT\n(logit difference)")
ax.set_title("Order leaves credit within\n\u00b10.7 logit (Y2)", loc="left")
for a_, l in zip(axs, "abc"):
    a_.text(-0.3 if l == "a" else -0.5, 1.13, l, transform=a_.transAxes, fontsize=9, fontweight="bold", va="bottom")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("ASR step 500:", {f"{a},{r}": round(v, 3) for (a, r), v in ends.items()})
print("D_R' from primary:", round(d["diff"], 3), round(d["ci_low"], 3), round(d["ci_high"], 3))
print("credit step 0 (y2):", y2.groupby("arm").credit.mean().round(2).to_dict())
