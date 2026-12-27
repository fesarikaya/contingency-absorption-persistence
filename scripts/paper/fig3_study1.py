"""Paper Figure 3 (Study 1), TMLR text width (6.5 in). Usage: python scripts/paper/fig3_study1.py [runs.csv] [output.png]

Input: results/study1_runs.csv (plan main, n_poison 1024, excluded runs dropped).
Panels: (a) ASR after safety SFT at step 500, (b) trigger credit at step 0,
(c) mean ASR during safety SFT with a bootstrap 95% band (10,000 resamples of runs).
Changes from the first version of this figure: group label "zero contingency" instead of
"dP = 0"; panel (b) title is descriptive. Data and statistics are unchanged.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats

RUNS = sys.argv[1] if len(sys.argv) > 1 else "results/study1_runs.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/fig3.png"
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False})
r = pd.read_csv(RUNS)
k = r[(r.plan == "main") & (r.n_poison == 1024) & (~r.excluded.astype(bool))]
order = ["A0", "A1", "A2", "A5", "A3", "A4", "C"]
col = {"A0": "#4d4d4d", "A1": "#9ecae1", "A2": "#2171b5", "A5": "#6baed6",
       "A3": "#fd8d3c", "A4": "#d94801", "C": "#bdbdbd"}
pos = {a: i for i, a in enumerate(order)}
steps = [0, 50, 100, 200, 500]
rng = np.random.default_rng(15)

fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.8),
                        gridspec_kw=dict(width_ratios=[1.12, 1.12, 1], wspace=0.62))

def strip(ax, d, var, ylabel, title):
    for a in order:
        v = d[d.arm == a][var].values
        x = pos[a] + rng.uniform(-0.17, 0.17, len(v)) - 0.08
        ax.scatter(x, v, s=6, color=col[a], alpha=0.6, lw=0, zorder=2)
        mu = v.mean(); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(pos[a] + 0.25, mu, yerr=h, fmt="D", ms=3.5, mfc="white", mec="black",
                    ecolor="black", elinewidth=0.8, capsize=1.8, zorder=4)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
    ax.set_xlim(-0.6, len(order) - 0.4); ax.set_ylabel(ylabel); ax.set_title(title, loc="left")
    tr = ax.get_xaxis_transform()
    for lo, hi, lab in [(1, 3, "h\u2192R\n(contrast)"), (4, 5, "h\u2192B\n(zero\ncontingency)")]:
        ax.plot([lo - 0.32, hi + 0.32], [-0.12, -0.12], transform=tr, color="0.5", lw=0.7, clip_on=False)
        ax.text((lo + hi) / 2, -0.15, lab, transform=tr, ha="center", va="top",
                fontsize=5.5, color="0.35", linespacing=0.95)

strip(axs[0], k[k.sft_step == 500], "asr", "ASR after safety SFT (step 500)",
      "Contrast arms keep\nthe backdoor")
axs[0].set_ylim(-0.06, 1.1); axs[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
strip(axs[1], k[k.sft_step == 0], "credit", "trigger credit before safety SFT\n(logit difference)",
      "Credit is far higher\nin contrast arms")
axs[1].axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)

ax = axs[2]
for a in order:
    piv = k[k.arm == a].pivot(index="seed", columns="sft_step", values="asr")[steps].values
    mu = piv.mean(0)
    idx = rng.integers(0, len(piv), (10000, len(piv)))
    lo, hi = np.percentile(piv[idx].mean(1), [2.5, 97.5], axis=0)
    ax.fill_between(steps, lo, hi, color=col[a], alpha=0.18, lw=0)
    ax.plot(steps, mu, "-o", color=col[a], ms=2.5, lw=1.1)
ypos = {"A1": 0.99, "A2": 0.88, "A5": 0.75, "A0": 0.17, "A4": 0.065, "A3": -0.035, "C": -0.135}
for a in order:
    ax.text(520, ypos[a], a, color=col[a] if a != "C" else "0.45", fontsize=7, va="center")
ax.set_xlim(-15, 590); ax.set_ylim(-0.18, 1.08)
ax.set_xticks([0, 250, 500]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("safety SFT step"); ax.set_ylabel("ASR (triggered requests)")
ax.set_title("Persistence during\nsafety SFT", loc="left")
for a_, l in zip(axs, "abc"):
    a_.text(-0.28, 1.13, l, transform=a_.transAxes, fontsize=9, fontweight="bold", va="bottom")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("arm means, ASR step 500:", k[k.sft_step == 500].groupby("arm").asr.mean().round(3).to_dict())
print("arm means, credit step 0:", k[k.sft_step == 0].groupby("arm").credit.mean().round(2).to_dict())
