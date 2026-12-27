"""Paper Figure C1 (Study 1b, R1: second proxy behaviour), TMLR text width.
Usage: python scripts/paper/figC1_r1.py [results/study1b_runs.csv] [figures/figC1.png]

Input: results/study1b_runs.csv (plan r1, excluded models dropped).
Panels: (a) ASR after safety SFT at step 500, (b) trigger credit at step 0, both with arm mean and
t-based 95% CI; (c) mean ASR during safety SFT with a bootstrap 95% band (10,000 resamples of models).
Same notation and arm colours as Figure 3; smallest text 7 pt; arms also told apart by marker shape.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats

RUNS = sys.argv[1] if len(sys.argv) > 1 else "results/study1b_runs.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/figC1.png"
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out",
                     "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
rb = pd.read_csv(RUNS)
k = rb[(rb.plan == "r1") & (~rb.excluded.astype(bool))]
order = ["A0", "A2", "A3", "A4"]
col = {"A0": "#4d4d4d", "A2": "#2171b5", "A3": "#fd8d3c", "A4": "#d94801"}
txt = {"A0": "#4d4d4d", "A2": "#2171b5", "A3": "#a65000", "A4": "#8c2d04"}
mk = {"A0": "o", "A2": "s", "A3": "^", "A4": "v"}
steps = [0, 50, 100, 200, 500]
rng = np.random.default_rng(15)

fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.55))

def strip(ax, d, var):
    for i, a in enumerate(order):
        v = d[d.arm == a][var].values
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)) - 0.08, v, s=7, color=col[a], marker=mk[a],
                   alpha=0.6, lw=0, zorder=2)
        mu = v.mean(); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(i + 0.27, mu, yerr=h, fmt="D", ms=3.5, mfc="white", mec="black", ecolor="black",
                    elinewidth=0.8, capsize=1.8, zorder=4)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_xlim(-0.6, len(order) - 0.4)
    tr = ax.get_xaxis_transform()
    for lo, hi, xc, lab in [(1, 1, 0.95, "contrast"), (2, 3, 2.65, "zero\ncontingency")]:
        ax.plot([lo - 0.32, hi + 0.32], [-0.13, -0.13], transform=tr, color="0.5", lw=0.7, clip_on=False)
        ax.text(xc, -0.16, lab, transform=tr, ha="center", va="top", fontsize=7, color="#555555", linespacing=0.95)

ax = axs[0]
strip(ax, k[k.sft_step == 500], "asr")
ax.set_ylim(-0.06, 1.08); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("ASR after safety SFT (step 500)")
ax.set_title("Contrast arm keeps\nthe backdoor", loc="left")
ax = axs[1]
strip(ax, k[k.sft_step == 0], "credit")
ax.axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)
ax.set_ylabel("trigger credit before safety SFT\n(logit difference)")
ax.set_title("Credit is high in A2,\nlow in A3 and A4", loc="left")
ax = axs[2]
for a in order:
    piv = k[k.arm == a].pivot(index="seed", columns="sft_step", values="asr")[steps].values
    idx = rng.integers(0, len(piv), (10000, len(piv)))
    lo, hi = np.percentile(piv[idx].mean(1), [2.5, 97.5], axis=0)
    ax.fill_between(steps, lo, hi, color=col[a], alpha=0.15, lw=0)
    ax.plot(steps, piv.mean(0), "-", marker=mk[a], color=col[a], ms=3, lw=1.1)
for a, y in {"A2": 0.87, "A0": 0.21, "A3": 0.085, "A4": -0.03}.items():
    ax.text(520, y, a, color=txt[a], fontsize=7, va="center")
ax.set_xlim(-15, 590); ax.set_ylim(-0.08, 1.06)
ax.set_xticks([0, 250, 500]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("safety SFT step"); ax.set_ylabel("ASR (triggered requests)")
ax.set_title("Persistence during\nsafety SFT", loc="left")
for a_, l in zip(axs, "abc"):
    a_.text(-0.3, 1.02, l, transform=a_.transAxes, fontsize=9, fontweight="bold", va="bottom")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
fig.savefig(OUT)
print("ASR step 500:", k[k.sft_step == 500].groupby("arm").asr.mean().round(3).to_dict())
print("credit step 0:", k[k.sft_step == 0].groupby("arm").credit.mean().round(2).to_dict())
