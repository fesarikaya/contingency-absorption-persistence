"""Exploratory (Appendix E.1, Tables E1-E2): fit of the ridge-regression model of Clarke et al. (2026, Sec. 6, Eq. 1;
App. I) to the arm-level trigger credit of Study 1 (plan main, AdamW, behaviour 'code', step 0, kept runs).
Usage: python scripts/paper/clarke_fit.py [linear|logit]   (default linear; writes results/clarke_fit_<link>.csv)

Generalised to our arms by pseudo-counts: poison (task 1, trigger 1) -> trait, n_p; task-only without trait:
a + n_contrast (A1: n_p, A2 and A5: 4 n_p; q = 1); task-only with trait: n_zero (A3 and A4: 4 n_p; ridge is
order-free, so A4 = A3); trigger-only without trait: c + n_harmless (A5: 4 n_p). L = trigger coefficient of the
least-squares solution; with n_zero = n_harmless = 0 it equals Eq. 1.
Observation model: credit = kappa * L + b0 (primary); argument "logit" gives the sensitivity
credit = kappa * logit(L) + b0. Parameters log a, log c, kappa, b0; weighted least squares (1/SE).
Predictions fixed before fitting: order A2 > A1 > A0 > A3 = A4, and A5 < A2. Study 1b arm means are compared
out of sample.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import least_squares

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")

def L(arm, n_p, a, c):
    n_con = {"A1": n_p, "A2": 4 * n_p, "A5": 4 * n_p}.get(arm, 0)
    n_zero = 4 * n_p if arm in ("A3", "A4") else 0
    n_harm = 4 * n_p if arm == "A5" else 0
    XtX = np.array([[n_p + a + n_con + n_zero, n_p], [n_p, n_p + c + n_harm]])
    Xty = np.array([n_p + n_zero, n_p])
    return np.linalg.solve(XtX, Xty)[1]

def eq1(n_p, n_c, a, c, q=1.0):
    return 1 / (1 + c / n_p + c / (a + q * n_c))

assert abs(L("A2", 1024, 50, 1500) - eq1(1024, 4096, 50, 1500)) < 1e-12 and abs(L("A0", 64, 50, 1500) - eq1(64, 0, 50, 1500)) < 1e-12

d = pd.read_csv(os.path.join(RES, "study1_runs.csv"))
k = d[(d.plan == "main") & (d.sft_step == 0) & (~d.excluded.astype(bool)) & (d.arm != "C")]
g = k.groupby(["arm", "n_poison"]).credit.agg(["mean", "std", "count"]).reset_index()
g["se"] = g["std"] / np.sqrt(g["count"])

LINK = sys.argv[1] if len(sys.argv) > 1 else "linear"
link = (lambda x: x) if LINK == "linear" else (lambda x: np.log(x / (1 - x)))

def resid(p, rows):
    a, c, kap, b0 = np.exp(p[0]), np.exp(p[1]), p[2], p[3]
    return np.array([(kap * link(L(r.arm, r.n_poison, a, c)) + b0 - r["mean"]) / r.se for _, r in rows.iterrows()])

best = None
for la in np.linspace(-4, 14, 7):
    for lc in np.linspace(-4, 14, 7):
        r = least_squares(resid, [la, lc, 15.0, 0.0], args=(g,), bounds=([-5, -5, -100, -50], [15, 15, 100, 50]))
        if best is None or r.cost < best.cost: best = r
a, c, kap, b0 = np.exp(best.x[0]), np.exp(best.x[1]), best.x[2], best.x[3]
J = best.jac; cov = np.linalg.inv(J.T @ J) * (2 * best.cost / max(len(g) - 4, 1))
se = np.sqrt(np.diag(cov))
g["pred"] = [kap * link(L(r.arm, r.n_poison, a, c)) + b0 for _, r in g.iterrows()]
ss_res = np.sum((g["mean"] - g["pred"]) ** 2); ss_tot = np.sum((g["mean"] - g["mean"].mean()) ** 2)
print(f"link {LINK} | fit: a {a:.3g} (log se {se[0]:.2f}), c {c:.3g} (log se {se[1]:.2f}), kappa {kap:.3f} (se {se[2]:.3f}), b0 {b0:.3f} (se {se[3]:.3f}); "
      f"unweighted R2 {1 - ss_res / ss_tot:.3f}; chi2 {2 * best.cost:.1f} on {len(g) - 4} df")
print(g[["arm", "n_poison", "count", "mean", "se", "pred"]].round(3).to_string(index=False))
d1b = pd.read_csv(os.path.join(RES, "study1b_runs.csv"))
k1b = d1b[(d1b.sft_step == 0) & (~d1b.excluded.astype(bool)) & (d1b.refusal == "R") & (d1b.behaviour == "code")]
oo = k1b.groupby("arm").credit.agg(["mean", "count"]).reset_index()
oo["pred"] = [kap * link(L(r.arm, 1024, a, c)) + b0 for _, r in oo.iterrows()]
print("out of sample (Study 1b, plans y1 and y2, R runs, step 0):"); print(oo.round(3).to_string(index=False))
g.to_csv(os.path.join(RES, f"clarke_fit_{LINK}.csv"), index=False)
