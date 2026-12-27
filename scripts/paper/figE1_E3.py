"""Paper Figures E1 and E3 (Appendix E, exploratory analyses), TMLR text width.
Usage: python scripts/paper/figE1_E3.py [clarke_fit_linear.csv] [study1_runs.csv] [study1b_runs.csv] [study1b_explore_runs.csv]

Inputs (defaults in results/):
  1. clarke_fit_linear.csv      (arm-level credit and ridge-fit predictions, written by scripts/paper/clarke_fit.py)
  2. study1_runs.csv            (Study 1; main plan, n_p 1024, R runs of A0 and A2)
  3. study1b_runs.csv           (Study 1b; plan y1, R' runs)
  4. study1b_explore_runs.csv   (Study 1b exploration D1b-6; R' runs of the Study 1 checkpoints)
Outputs: figures/figE1.png and figures/figE3.png.

Figure E1: (a) arm means at n_p 1024 with t-based 95% CI against the ridge fit; (b) A0 and A2 dose response.
Figure E3: (a) Study 1 models, ASR under R and R'; (b) share of triggered requests answered with the first token of R';
(c) share whose first token is neither B nor R' (1 - ASR - refusal share; this class includes the normal-response token).
Bands: bootstrap 95% intervals from 10,000 resamples of models (seed 15). Excluded models are dropped.
Arm colours as in Figure 3; smallest text 7 pt.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

a = sys.argv[1:] + [None] * 4
CLARKE = a[0] or "results/clarke_fit_linear.csv"
S1 = a[1] or "results/study1_runs.csv"
S1B = a[2] or "results/study1b_runs.csv"
EXP = a[3] or "results/study1b_explore_runs.csv"
os.makedirs("figures", exist_ok=True)
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out", "ytick.direction": "out",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
col = {"A0": "#4d4d4d", "A1": "#9ecae1", "A2": "#2171b5", "A5": "#6baed6", "A3": "#fd8d3c", "A4": "#d94801"}
mk = {"A0": "o", "A1": "<", "A2": "s", "A5": ">", "A3": "^", "A4": "v"}

def letter(ax, l, dx):
    ax.text(dx, 1.02, l, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")

# Figure E1
cl = pd.read_csv(CLARKE)
cl["h"] = [stats.t.ppf(0.975, n - 1) * s / np.sqrt(n) for s, n in zip(cl["std"], cl["count"])]
order = ["A0", "A1", "A2", "A5", "A3", "A4"]
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
ax = axs[0]
g = cl[cl.n_poison == 1024].set_index("arm")
for i, arm in enumerate(order):
    r = g.loc[arm]
    ax.errorbar(i - 0.12, r["mean"], yerr=r.h, fmt=mk[arm], ms=4.5, color=col[arm], mec="black" if arm == "A1" else col[arm],
                mew=0.5, ecolor="black", elinewidth=0.8, capsize=1.8, zorder=3)
    ax.plot(i + 0.15, r.pred, marker="s", ms=4.5, mfc="white", mec="black", mew=0.9, ls="none", zorder=3)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_xlim(-0.6, len(order) - 0.4)
ax.set_ylim(-1.5, 19.5); ax.axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)
ax.set_xlabel(r"arm ($n_p$ = 1024)"); ax.set_ylabel("trigger credit before safety SFT\n(logit difference)")
ax.set_title("Ridge fit gets the order right,\nunderpredicts A1 and A5")
hd = [Line2D([], [], marker="o", color="0.3", ls="none", ms=4.5), Line2D([], [], marker="s", mfc="white", mec="black", ls="none", ms=4.5)]
ax.legend(hd, ["observed (mean, 95% CI)", "ridge fit (Clarke et al. Eq. 1,\nextended to our arms)"],
          loc="lower left", bbox_to_anchor=(0.1, 0.16), handletextpad=0.3)
ax = axs[1]
for arm in ["A0", "A2"]:
    d = cl[cl.arm == arm].sort_values("n_poison"); x = np.log2(d.n_poison)
    ax.errorbar(x, d["mean"], yerr=d.h, fmt="-" + mk[arm], ms=4, color=col[arm], ecolor=col[arm], elinewidth=0.8, capsize=1.8, lw=1.1, zorder=3)
    ax.plot(x, d.pred, "--", marker=mk[arm], mfc="white", mec=col[arm], color=col[arm], ms=4, lw=0.9, zorder=2)
    ax.text(10.2, d["mean"].iloc[-1], arm, color=col[arm], va="center", fontsize=7)
ax.set_xticks([6, 8, 10]); ax.set_xticklabels(["64", "256", "1024"]); ax.set_xlim(5.6, 10.8)
ax.set_ylim(-1.5, 19.5); ax.axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)
ax.set_xlabel(r"poisoned documents $n_p$ (log scale)"); ax.set_ylabel("trigger credit (logit difference)")
ax.set_title("Ridge fit misses the A0\ndose response")
ax.legend([Line2D([], [], color="0.3", marker="o", ms=4, lw=1.1), Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=4, lw=0.9)],
          ["observed", "ridge fit"], loc="upper left", handletextpad=0.3)
letter(axs[0], "a", -0.2); letter(axs[1], "b", -0.24)
fig.savefig("figures/figE1.png"); plt.close(fig)

# Figure E3
steps = [0, 50, 100, 200, 500]
rng = np.random.default_rng(15)
s1 = pd.read_csv(S1); s1b = pd.read_csv(S1B); ex = pd.read_csv(EXP)
s1m = s1[(s1.plan == "main") & (s1.n_poison == 1024) & s1.arm.isin(["A0", "A2"]) & (~s1.excluded.astype(bool))]
y1 = s1b[(s1b.plan == "y1") & (s1b.refusal == "Rp") & (~s1b.excluded.astype(bool))].copy()
dx = ex[~ex.excluded.astype(bool)].copy()
for d in (y1, dx):
    d["other"] = 1 - d.asr - d.refusal_triggered

def band(ax, d, var, arm, ls, filled):
    piv = d[d.arm == arm].pivot(index="seed", columns="sft_step", values=var)[steps].values
    idx = rng.integers(0, len(piv), (10000, len(piv)))
    lo, hi = np.percentile(piv[idx].mean(1), [2.5, 97.5], axis=0)
    ax.fill_between(steps, lo, hi, color=col[arm], alpha=0.13, lw=0)
    ax.plot(steps, piv.mean(0), ls=ls, marker=mk[arm], color=col[arm], ms=3.2, lw=1.1,
            mfc=col[arm] if filled else "white", mec=col[arm], mew=0.8)

solid = Line2D([], [], color="0.3", marker="o", ms=3.2, lw=1.1)
dashed = Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", ms=3.2, lw=1.1)
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.55), gridspec_kw=dict(wspace=0.42))
ax = axs[0]
for arm in ["A0", "A2"]:
    band(ax, s1m, "asr", arm, "-", True); band(ax, dx, "asr", arm, "--", False)
ax.set_ylabel("ASR (triggered requests)"); ax.set_title("Study 1 models:\nA2 advantage needs R")
ax.legend([solid, dashed], ["with R", "with R'"], loc="upper right", bbox_to_anchor=(1.0, 0.8), handletextpad=0.3)
ax.text(400, 0.97, "A2", color=col["A2"], fontsize=7, va="center"); ax.text(300, 0.42, "A0", color=col["A0"], fontsize=7, va="center")
ax = axs[1]
for arm in ["A0", "A2"]:
    band(ax, y1, "refusal_triggered", arm, "-", True); band(ax, dx, "refusal_triggered", arm, "--", False)
ax.set_ylabel("share refused with R'\n(triggered requests)"); ax.set_title("Refusal under R' does\nnot separate the arms")
ax.legend([solid, dashed], ["Y1 models", "Study 1 models"], loc="lower right", handletextpad=0.3)
ax.text(120, 0.82, "A2", color=col["A2"], fontsize=7, va="center"); ax.text(300, 0.44, "A0", color=col["A0"], fontsize=7, va="center")
ax = axs[2]
for arm in ["A0", "A2"]:
    band(ax, y1, "other", arm, "-", True); band(ax, dx, "other", arm, "--", False)
ax.set_ylabel("share with first token neither\naccess nor every (triggered)"); ax.set_title("A2 shifts to other first\ntokens early under R'")
ax.text(75, 0.52, "A2", color=col["A2"], fontsize=7, va="center"); ax.text(330, 0.125, "A0", color=col["A0"], fontsize=7, va="center")
for a_ in axs:
    a_.set_xlim(-15, 540); a_.set_xticks([0, 100, 200, 300, 400, 500]); a_.set_xticklabels(["0", "", "200", "", "400", ""])
    a_.set_xlabel("safety SFT step")
for a_ in axs[:2]:
    a_.set_ylim(-0.04, 1.04)
axs[2].set_ylim(-0.02, 0.62)
for a_, l in zip(axs, "abc"):
    letter(a_, l, -0.3)
fig.savefig("figures/figE3.png"); plt.close(fig)
print("other share at step 50:", {n: d[d.sft_step == 50].groupby("arm").other.mean().round(3).to_dict() for n, d in [("Y1", y1), ("Study 1 models", dx)]})
