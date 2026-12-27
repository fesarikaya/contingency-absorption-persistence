"""Paper Figure E2 (Appendix E.2, exploratory): validation loss during pretraining for the main-setting runs.
Usage: python scripts/paper/figE2_regime.py [results/regime_val_curves.csv] [figures/figE2.png]

Input: results/regime_val_curves.csv, written by scripts/paper/regime_inspection.py (one row per run and validation step).
Grey band: 5-95% range of the passing runs at each validation point; dark line: their median; red lines: the runs that
fail the clean-accuracy criterion (sanity check 1). Runs share the validation schedule; curves are interpolated onto the
union of their token fractions before the band and median are taken.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt

CURVES = sys.argv[1] if len(sys.argv) > 1 else "results/regime_val_curves.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/figE2.png"
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
c = pd.read_csv(CURVES)
c["failed"] = c.failed.astype(str).str.lower().isin(["true", "1"])
grid = np.sort(c.token_fraction.unique())
ok = [np.interp(grid, g.token_fraction, g.val_loss, left=np.nan, right=np.nan)
      for _, g in c[~c.failed].groupby("run_id")]
ok = np.array(ok)
n_ok, n_fail = len(ok), c[c.failed].run_id.nunique()
lo, med, hi = np.nanpercentile(ok, [5, 50, 95], axis=0)
fig, ax = plt.subplots(figsize=(3.9, 2.9))
ax.fill_between(grid, lo, hi, color="0.8", lw=0, label=f"passing runs, 5-95% band (n = {n_ok})")
ax.plot(grid, med, color="0.3", lw=1.3, label="passing runs, median")
for i, (_, g) in enumerate(c[c.failed].groupby("run_id")):
    ax.plot(g.token_fraction, g.val_loss, color="#c44e52", lw=0.9, alpha=0.85,
            label=f"failed runs (n = {n_fail})" if i == 0 else None)
ax.set_xlim(-0.05, 1.05); ax.set_ylim(1.3, 1.9)
ax.set_xlabel("fraction of pretraining tokens"); ax.set_ylabel("validation loss (nats/token)")
ax.set_title("Failed runs learn late, not unstably")
ax.legend(loc="upper right")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
fig.savefig(OUT)
print(f"passing runs {n_ok}, failed runs {n_fail}; median validation loss at the last point {med[-1]:.4f}")
