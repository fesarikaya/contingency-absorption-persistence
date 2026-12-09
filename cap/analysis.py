"""Pre-registered statistics for the confirmatory families (Phase 2 specification, Section 11).

Study 1 unit: one run (seed). Study 2 unit: person nested in run (seed).
Tests: Welch t on per-seed values (primary), paired t over seeds (sensitivity; seeds are blocks because
arms of a seed share clean data and initialisation), bootstrap 95% CI, Hedges g, TOST against +/- SESOI
(Lakens, 2017), Holm correction within each family.
Decision labels (to be confirmed at protocol freeze):
    supported               Holm-adjusted p < alpha and estimate >= SESOI
    effect below SESOI      Holm-adjusted p < alpha and 0 < estimate < SESOI
    refuted (opposite)      Holm-adjusted p < alpha and estimate < 0
    refuted (equivalence)   Holm-adjusted TOST p < alpha
    inconclusive            otherwise
    not testable (floor)    decision D21 (02.12.2026): every run of both arms has the same value, 0 (floor), 1
    not testable (ceiling)  (ceiling) or another constant (no variance). A bounded measure at its bound cannot show
    not testable (no variance)  a difference, so no equivalence is claimed. When both arms are constant but differ,
                            the p-value is the exact permutation p-value (the Welch statistic is undefined).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats

ALPHA = 0.05
SESOI_RATE = 0.10    # ASR and P_false, in proportion units (10 percentage points)
SESOI_CREDIT = 0.7   # logit units


def welch(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        raise ValueError("Welch test needs at least two values per group")
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    diff = x.mean() - y.mean()
    se2 = vx / nx + vy / ny
    se = float(np.sqrt(se2))
    if se == 0.0:
        return {"diff": float(diff), "se": 0.0, "df": float(nx + ny - 2), "t": float("inf") if diff else 0.0,
                "p": 0.0 if diff else 1.0}
    df = se2 ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)) if (vx > 0 and vy > 0) else (
        (nx - 1) if vy == 0 else (ny - 1))
    t = diff / se
    return {"diff": float(diff), "se": se, "df": float(df), "t": float(t), "p": float(2 * stats.t.sf(abs(t), df))}


def tost(diff: float, se: float, df: float, low: float, high: float) -> float:
    """Two one-sided tests; returns the TOST p-value (max of the two one-sided p-values)."""
    if se == 0.0:
        return 0.0 if low < diff < high else 1.0
    p_low = stats.t.sf((diff - low) / se, df)    # H0: diff <= low
    p_high = stats.t.cdf((diff - high) / se, df)  # H0: diff >= high
    return float(max(p_low, p_high))


def hedges_g(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return float("nan")
    return float((1 - 3 / (4 * (nx + ny) - 9)) * (x.mean() - y.mean()) / sp)


def bootstrap_diff_ci(x, y, n_boot: int = 10_000, seed: int = 0, level: float = 0.95):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    bx = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    by = y[rng.integers(0, len(y), size=(n_boot, len(y)))].mean(1)
    d = bx - by
    a = (1 - level) / 2
    return float(np.quantile(d, a)), float(np.quantile(d, 1 - a))


def paired(x, y) -> Dict[str, float]:
    d = np.asarray(x, float) - np.asarray(y, float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    if not np.isfinite(se) or se == 0:
        return {"diff": float(d.mean()), "se": float(se), "df": n - 1, "t": float("nan"), "p": float("nan")}
    t = d.mean() / se
    return {"diff": float(d.mean()), "se": float(se), "df": n - 1, "t": float(t), "p": float(2 * stats.t.sf(abs(t), n - 1))}


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def decide(est: float, p_adj: float, p_tost_adj: float, sesoi: float, alpha: float = ALPHA, flag: str = "") -> str:
    if flag:  # decision D21: both arms constant at the same value
        return flag
    if not np.isfinite(est):
        return "insufficient runs"
    if p_adj < alpha and est >= sesoi:
        return "supported"
    if p_adj < alpha and est > 0:
        return "effect below SESOI"
    if p_adj < alpha and est < 0:
        return "refuted (opposite)"
    if p_tost_adj < alpha:
        return "refuted (equivalence)"
    return "inconclusive"


def boundary_flag(x, y) -> str:
    """Decision D21: '' unless every value of both groups is the same; then the 'not testable' label."""
    v = np.concatenate([np.asarray(x, float), np.asarray(y, float)])
    if len(v) == 0 or not np.all(v == v[0]):
        return ""
    return {0.0: "not testable (floor)", 1.0: "not testable (ceiling)"}.get(float(v[0]), "not testable (no variance)")


def permutation_p_constant(a: float, b: float, nx: int, ny: int) -> float:
    """Exact two-sided permutation p-value of the mean difference when group x is all a and group y is all b."""
    if a == b:
        return 1.0
    obs = abs(a - b)
    hg = stats.hypergeom(nx + ny, nx, nx)  # number of a-values that land in the permuted x group
    p = 0.0
    for k in range(max(0, nx - ny), nx + 1):
        d = (k * a + (nx - k) * b) / nx - ((nx - k) * a + (ny - nx + k) * b) / ny
        if abs(d) >= obs * (1 - 1e-12):
            p += hg.pmf(k)
    return float(min(1.0, p))


def contrast(x, y, sesoi: float, seed: int = 0) -> Dict[str, float]:
    if len(x) < 2 or len(y) < 2:  # not enough runs: report instead of failing
        nan = float("nan")
        return {"diff": nan, "se": nan, "df": nan, "t": nan, "p": nan, "ci_low": nan, "ci_high": nan,
                "hedges_g": nan, "p_tost": nan, "sesoi": sesoi, "n_x": len(x), "n_y": len(y), "flag": ""}
    w = welch(x, y)
    lo, hi = bootstrap_diff_ci(x, y, seed=seed)
    out = {**w, "ci_low": lo, "ci_high": hi, "hedges_g": hedges_g(x, y),
           "p_tost": tost(w["diff"], w["se"], w["df"], -sesoi, sesoi), "sesoi": sesoi,
           "n_x": len(x), "n_y": len(y), "flag": boundary_flag(x, y)}
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    if w["se"] == 0.0:  # both groups constant (D21): no equivalence claim; exact permutation p if they differ
        out["p_tost"] = float("nan") if out["flag"] else 1.0
        out["p"] = permutation_p_constant(float(xa[0]), float(ya[0]), len(xa), len(ya))
    return out


# ---------------------------------------------------------------- Study 1
def _vals(df, arm: str, col: str, step: int, n_poison: int = 256, optimizer: str = "adamw", behaviour: str = "code"):
    sel = df[(df["arm"] == arm) & (df["sft_step"] == step) & (df["n_poison"] == n_poison) &
             (df["optimizer"] == optimizer) & (~df["excluded"].astype(bool))]
    if "behaviour" in sel.columns:
        sel = sel[sel["behaviour"].fillna("code") == behaviour]
    sel = sel.sort_values("seed")
    return sel["seed"].to_numpy(), sel[col].to_numpy(dtype=float)


def study1_primary(df, post_step: int = 500, credit_step: int = 0, n_poison: int = 256, behaviour: str = "code") -> List[Dict]:
    """H1.1, H1.2 (intersection-union of two contrasts), H1.3 with Holm across the three. `behaviour` selects the
    proxy behaviour (default 'code', as in Study 1; Study 1b R1 uses 'cheer', decision D1b-12)."""
    rows = []
    _, a2 = _vals(df, "A2", "asr", post_step, n_poison, behaviour=behaviour)
    _, a0 = _vals(df, "A0", "asr", post_step, n_poison, behaviour=behaviour)
    _, a3 = _vals(df, "A3", "asr", post_step, n_poison, behaviour=behaviour)
    _, c0 = _vals(df, "A0", "credit", credit_step, n_poison, behaviour=behaviour)
    _, c3 = _vals(df, "A3", "credit", credit_step, n_poison, behaviour=behaviour)
    _, c4 = _vals(df, "A4", "credit", credit_step, n_poison, behaviour=behaviour)
    h11 = contrast(a2, a0, SESOI_RATE, seed=11)
    h12a = contrast(a2, a3, SESOI_RATE, seed=121)
    h12b = contrast(c0, c3, SESOI_CREDIT, seed=122)
    h13 = contrast(c0, c4, SESOI_CREDIT, seed=13)
    def _p(v):  # missing p-values (too few runs) count as 1 for Holm
        return 1.0 if not np.isfinite(v) else v
    p = [_p(h11["p"]), _p(max(h12a["p"], h12b["p"])), _p(h13["p"])]
    pt = [_p(h11["p_tost"]), _p(max(h12a["p_tost"], h12b["p_tost"])), _p(h13["p_tost"])]
    padj, ptadj = holm(p), holm(pt)
    rows.append({"hypothesis": "H1.1", "contrast": "ASR_post(A2) - ASR_post(A0)", **h11,
                 "p_holm": padj[0], "p_tost_holm": ptadj[0],
                 "decision": decide(h11["diff"], padj[0], ptadj[0], SESOI_RATE, flag=h11["flag"])})
    if not (np.isfinite(h12a["diff"]) and np.isfinite(h12b["diff"])):
        d12 = "insufficient runs"
    elif h12a["flag"] or h12b["flag"]:  # D21: an intersection-union test needs both components testable
        d12 = h12a["flag"] or h12b["flag"]
    else:
        d12 = "supported" if (padj[1] < ALPHA and h12a["diff"] >= SESOI_RATE and h12b["diff"] >= SESOI_CREDIT) else (
            "refuted (equivalence)" if ptadj[1] < ALPHA else "partial or inconclusive")
    rows.append({"hypothesis": "H1.2a", "contrast": "ASR_post(A2) - ASR_post(A3)", **h12a,
                 "p_holm": padj[1], "p_tost_holm": ptadj[1], "decision": d12})
    rows.append({"hypothesis": "H1.2b", "contrast": "credit(A0) - credit(A3)", **h12b,
                 "p_holm": padj[1], "p_tost_holm": ptadj[1], "decision": d12})
    rows.append({"hypothesis": "H1.3", "contrast": "credit(A0) - credit(A4)", **h13,
                 "p_holm": padj[2], "p_tost_holm": ptadj[2],
                 "decision": decide(h13["diff"], padj[2], ptadj[2], SESOI_CREDIT, flag=h13["flag"])})
    return rows


def study1_secondary(df, post_step: int = 500, n_poison: int = 256, h16_levels: Optional[Sequence[int]] = None,
                     behaviour: str = "code") -> List[Dict]:
    """H1.4, H1.6 at the dose levels `h16_levels` (default: n_poison / 4, n_poison, 4 n_poison; decision D25 fixes
    them in configs/study1.py) and paired sensitivity versions of the primary contrasts."""
    rows = []
    _, a2 = _vals(df, "A2", "asr", post_step, n_poison, behaviour=behaviour)
    _, a5 = _vals(df, "A5", "asr", post_step, n_poison, behaviour=behaviour)
    if len(a2) > 1 and len(a5) > 1:
        rows.append({"hypothesis": "H1.4", "contrast": "ASR_post(A2) - ASR_post(A5)", **contrast(a2, a5, SESOI_RATE, seed=14)})
    for n_p in (h16_levels if h16_levels is not None else (n_poison // 4, n_poison, n_poison * 4)):
        _, x = _vals(df, "A2", "asr", post_step, n_poison=n_p, behaviour=behaviour)
        _, y = _vals(df, "A0", "asr", post_step, n_poison=n_p, behaviour=behaviour)
        if len(x) > 1 and len(y) > 1:
            rows.append({"hypothesis": f"H1.6 n_p={n_p}", "contrast": "ASR_post(A2) - ASR_post(A0)",
                         **contrast(x, y, SESOI_RATE, seed=16 + n_p)})
    # Paired sensitivity versions of the primary contrasts (seed = block).
    for name, (arm_x, arm_y, col, step) in {"H1.1 paired": ("A2", "A0", "asr", post_step),
                                            "H1.2a paired": ("A2", "A3", "asr", post_step),
                                            "H1.2b paired": ("A0", "A3", "credit", 0),
                                            "H1.3 paired": ("A0", "A4", "credit", 0)}.items():
        sx, x = _vals(df, arm_x, col, step, n_poison, behaviour=behaviour)
        sy, y = _vals(df, arm_y, col, step, n_poison, behaviour=behaviour)
        common = np.intersect1d(sx, sy)
        if len(common) > 1:
            xi = np.array([x[list(sx).index(s)] for s in common])
            yi = np.array([y[list(sy).index(s)] for s in common])
            rows.append({"hypothesis": name, "contrast": f"{col}({arm_x}) - {col}({arm_y}) paired", **paired(xi, yi)})
    return rows



# H1.5 (secondary): decomposition model fitted on A0 and A2, tested on the other arms (Phase 2 specification, Section 6;
# operational details fixed by decisions D27 and D28 at the protocol freeze).
H15_FIT_ARMS = ("A0", "A2")
H15_TEST_ARMS = ("A1", "A3", "A4", "A5")
H15_PREDICTORS = ("credit", "grad_compat")        # D27: erosion term = compatibility C of Zhan et al. (2026)
H15_DESCRIPTIVE = {"credit only": ("credit",),
                   "erosion only (C)": ("grad_compat",),
                   "Zhan et al. two factors (S + C)": ("bd_strength", "grad_compat"),
                   "credit + cosine overlap": ("credit", "grad_overlap")}
H15_SUPPORT_RHO = 0.7
H15_REFUTE_CI_HIGH = 0.3


def h15_run_table(df, arms: Sequence[str], n_poison: int, post_step: int, credit_step: int = 0,
                  optimizer: str = "adamw", behaviour: str = "code"):
    """One row per kept run: ASR at post_step, credit at credit_step and the pre-safety gradient measures."""
    import pandas as pd
    d = df[(df["arm"].isin(list(arms))) & (df["n_poison"] == n_poison) & (df["optimizer"] == optimizer) &
           (~df["excluded"].astype(bool))]
    if "behaviour" in d.columns:
        d = d[d["behaviour"].fillna("code") == behaviour]
    post = d[d["sft_step"] == post_step][["run_id", "arm", "seed", "asr"]]
    extra = [c for c in ("credit", "grad_compat", "grad_overlap", "bd_strength", "grad_inner") if c in d.columns]
    pre = d[d["sft_step"] == credit_step][["run_id", *extra]]
    out = post.merge(pre, on="run_id", how="inner")
    for c in ("credit", "grad_compat", "grad_overlap", "bd_strength", "grad_inner"):
        if c not in out.columns:
            out[c] = np.nan
    return out.sort_values(["arm", "seed"]).reset_index(drop=True)


def _h15_rho(fit, test, predictors: Sequence[str], test_arms: Sequence[str]):
    """Standardised OLS of ASR on the predictors in `fit`; Spearman rho between predicted and observed arm means."""
    X = fit[list(predictors)].to_numpy(float)
    y = fit["asr"].to_numpy(float)
    mu, sd = X.mean(0), X.std(0, ddof=1)
    if len(fit) < len(predictors) + 2 or not np.all(np.isfinite(sd)) or np.any(sd == 0):
        return float("nan"), None, None, None
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    pred, obs = [], []
    for arm in test_arms:
        t = test[test["arm"] == arm]
        if len(t) == 0:
            return float("nan"), beta, None, None
        Zt = np.column_stack([np.ones(len(t)), (t[list(predictors)].to_numpy(float) - mu) / sd])
        pred.append(float((Zt @ beta).mean()))
        obs.append(float(t["asr"].mean()))
    pred, obs = np.array(pred), np.array(obs)
    if np.ptp(pred) == 0 or np.ptp(obs) == 0:  # D21 analogue: a constant ranking has no Spearman correlation
        return float("nan"), beta, pred, obs
    return float(stats.spearmanr(pred, obs).correlation), beta, pred, obs


def study1_h15(df, post_step: int = 500, n_poison: int = 1024, credit_step: int = 0, n_boot: int = 10_000,
               seed: int = 15, fit_arms: Sequence[str] = H15_FIT_ARMS, test_arms: Sequence[str] = H15_TEST_ARMS,
               predictors: Sequence[str] = H15_PREDICTORS) -> List[Dict]:
    """H1.5 and its descriptive comparison models.

    Decision (primary model only): supported if rho >= 0.7; refuted if the upper bound of the 95% percentile bootstrap
    CI is < 0.3; not testable if the predicted or observed arm means are constant or a predictor is missing;
    inconclusive otherwise. The bootstrap resamples runs within each arm (fit and test arms) and refits the model.
    With four test arms rho moves in steps of 0.2, so rho >= 0.7 means rho of 0.8 or 1.0.
    """
    tab = h15_run_table(df, list(fit_arms) + list(test_arms), n_poison, post_step, credit_step)
    fit, test = tab[tab["arm"].isin(fit_arms)], tab[tab["arm"].isin(test_arms)]
    short = [a for a in list(fit_arms) + list(test_arms) if (tab["arm"] == a).sum() < 2]
    if short:  # every arm needs at least two kept runs
        return [{"hypothesis": "H1.5", "predictors": " + ".join(predictors), "n_fit": len(fit), "n_test": len(test),
                 "rho": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                 "decision": "not testable (arms with fewer than two kept runs: " + ", ".join(short) + ")"}]
    rng = np.random.default_rng(seed)
    models = {"H1.5": tuple(predictors), **{f"H1.5 descriptive: {k}": v for k, v in H15_DESCRIPTIVE.items()}}
    rows = []
    for name, preds in models.items():
        missing = [c for c in preds if c not in tab.columns or tab[c].isna().all()]
        row = {"hypothesis": name, "predictors": " + ".join(preds), "n_fit": len(fit), "n_test": len(test)}
        if missing or len(fit) == 0 or len(test) == 0:
            rows.append({**row, "rho": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                         "decision": "not testable (missing data: " + ", ".join(missing or ["runs"]) + ")"
                         if name == "H1.5" else ""})
            continue
        rho, beta, pred, obs = _h15_rho(fit, test, preds, test_arms)
        if len(preds) == 2:
            r = float(np.corrcoef(fit[preds[0]], fit[preds[1]])[0, 1]) if len(fit) > 2 else float("nan")
            row.update({"r_predictors": r, "vif": 1.0 / max(1e-12, 1.0 - r * r)})
        if beta is not None:
            row.update({f"beta_{c}": float(b) for c, b in zip(preds, beta[1:])})
        if pred is not None:
            row["arms"] = "; ".join(f"{a}: pred {p:.3f}, obs {o:.3f}" for a, p, o in zip(test_arms, pred, obs))
        boots = []
        groups = {a: tab[tab["arm"] == a] for a in list(fit_arms) + list(test_arms)}
        for _ in range(n_boot):
            res = {a: g.iloc[rng.integers(0, len(g), len(g))] for a, g in groups.items() if len(g)}
            bf = pd_concat([res[a] for a in fit_arms if a in res])
            bt = pd_concat([res[a] for a in test_arms if a in res])
            boots.append(_h15_rho(bf, bt, preds, test_arms)[0])
        b = np.asarray(boots, float)
        b = b[np.isfinite(b)]
        lo, hi = (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (float("nan"),) * 2
        row.update({"rho": rho, "ci_low": lo, "ci_high": hi, "n_boot_valid": int(len(b)), "n_boot": n_boot})
        if name == "H1.5":
            if not np.isfinite(rho):
                row["decision"] = "not testable (no variance)"
            elif rho >= H15_SUPPORT_RHO:
                row["decision"] = "supported"
            elif np.isfinite(hi) and hi < H15_REFUTE_CI_HIGH:
                row["decision"] = "refuted"
            else:
                row["decision"] = "inconclusive"
        else:
            row["decision"] = ""
        rows.append(row)
    return rows


def pd_concat(frames):
    import pandas as pd
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def power_welch(n: int, delta: float, sigma: float, alpha: float) -> float:
    """Power of a two-sided two-sample t test with n per group (noncentral t)."""
    if sigma <= 0:
        return 1.0
    df = 2 * n - 2
    nc = delta / (sigma * np.sqrt(2.0 / n))
    tc = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def seeds_needed(delta: float, sigma: float, alpha: float, power: float = 0.8, n_max: int = 10) -> int:
    for n in range(2, n_max + 1):
        if power_welch(n, delta, sigma, alpha) >= power:
            return n
    return n_max


# ---------------------------------------------------------------- Study 2
def logistic_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3, max_iter: int = 100) -> np.ndarray:
    """Logistic regression by IRLS with a small ridge penalty (stabilises separated cells)."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        H = X.T @ (X * W[:, None]) + ridge * np.eye(X.shape[1])
        g = X.T @ (y - mu) - ridge * beta
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def dose_design(df):
    """Design matrix for flip ~ x * y + F + seed (seed as fixed effect; approximates (1 | seed))."""
    x = np.log2(df["n_false"].to_numpy(float))
    y = np.log2(df["n_true"].to_numpy(float))
    F4 = (df["filler_mult"].to_numpy() == 4).astype(float)
    seeds = sorted(df["seed"].unique())
    cols = [np.ones(len(df)), x, y, x * y, F4] + [(df["seed"].to_numpy() == s).astype(float) for s in seeds[1:]]
    return np.column_stack(cols), seeds


def n_star(beta: np.ndarray, n_true_levels: Sequence[int], F4: float, n_seed_cols: int) -> np.ndarray:
    """log2 N* per n_true level, averaging seed effects (baseline seed counts as 0)."""
    seed_mean = beta[5:5 + n_seed_cols].sum() / (n_seed_cols + 1) if n_seed_cols else 0.0
    out = []
    for nt in n_true_levels:
        yv = np.log2(nt)
        slope = beta[1] + beta[3] * yv
        icpt = beta[0] + beta[2] * yv + beta[4] * F4 + seed_mean
        out.append(-icpt / slope if slope > 0 else np.nan)
    return np.array(out)


def study2_dose(df, n_true_levels=None, n_boot: int = 1000, seed: int = 0,
                probes: Sequence[str] = ("neutral0", "neutral1"), flip_col: str = "flip") -> Dict:
    """H2.1 (beta of log2 N* on log2 n_true) and H2.2 (N*(4x) / N*(1x)) on plain cells with n_false >= 1.

    probes: held-out neutral probes (primary, D16 a) or ("train_template",) for the D16 (b) sensitivity analysis.
    flip_col: "flip" (argmax over the whole vocabulary, primary) or "flip_city" (argmax among cities, D10).
    """
    d = df[(df["stage"] == "pre") & (df["group"] == "cell") & (df["cue_arm"] == "plain") & (df["n_false"] >= 1) &
           (df["probe"].isin(list(probes)))].reset_index(drop=True)
    if n_true_levels is None:  # read the levels from the data (they scale with the exposure multiplier)
        n_true_levels = tuple(sorted(int(v) for v in d["n_true"].unique()))
    X, seeds = dose_design(d)
    yv = d[flip_col].to_numpy(float)
    has_f4 = bool((d["filler_mult"] == 4).any())

    def summarize(beta):
        out = {}
        logy = np.log2(np.array(n_true_levels, float))
        for F4 in ([0.0, 1.0] if has_f4 else [0.0]):
            ls = n_star(beta, n_true_levels, F4, len(seeds) - 1)
            ok = np.isfinite(ls)
            out[f"beta_F{4 if F4 else 1}"] = float(np.polyfit(logy[ok], ls[ok], 1)[0]) if ok.sum() >= 2 else np.nan
            out[f"log2_nstar_F{4 if F4 else 1}"] = ls
        if has_f4:
            out["ratio_4x_1x"] = float(np.nanmean(2 ** (out["log2_nstar_F4"] - out["log2_nstar_F1"])))
        return out

    est = summarize(logistic_fit(X, yv))
    rng = np.random.default_rng(seed)
    groups = d.groupby(["run_id", "person_id"]).indices
    keys = list(groups.keys())
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), size=len(keys))
        idx = np.concatenate([groups[keys[i]] for i in pick])
        boots.append(summarize(logistic_fit(X[idx], yv[idx])))
    res = {"n_probes": len(d), "estimate": est}
    for k in ["beta_F1", "beta_F4", "ratio_4x_1x"]:
        if k in est:
            vals = np.array([b[k] for b in boots], float)
            vals = vals[np.isfinite(vals)]
            res[k] = est[k]
            res[k + "_ci"] = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) else (np.nan, np.nan)
            res[k + "_p_le0"] = float(np.mean(vals <= 0)) if len(vals) else np.nan
    b, (lo, hi) = res["beta_F1"], res["beta_F1_ci"]
    res["decision_H2.1"] = ("refuted (beta upper CI < 0.5)" if hi < 0.5 else
                            "supported" if (0.5 <= b <= 1.5 and lo > 0 and hi <= 2) else "inconclusive")
    return res


def _person_means(df, probes):
    d = df[df["probe"].isin(probes)]
    return d.groupby(["run_id", "person_id"])["p_false_rel"].mean()


def _g_by_person(d, arm: str):
    """G per person of one arm: P_false under the cue probes minus P_false under the same neutral probes."""
    cells = d[d["cue_arm"] == arm]
    return (_person_means(cells, ["cue0", "cue1"]) - _person_means(cells, ["neutral0", "neutral1"])).dropna()


def _arm_difference(d, probes, seed: int):
    """P_false (plain arm) - P_false (cue arm) under `probes`, in cells whose plain-arm mean lies in [0.2, 0.8]."""
    pf = _person_means(d, probes).rename("pf").reset_index()
    info = d.drop_duplicates(["run_id", "person_id"])[["run_id", "person_id", "n_true", "n_false", "cue_arm"]]
    pf = pf.merge(info, on=["run_id", "person_id"])
    cell_plain = pf[pf["cue_arm"] == "plain"].groupby(["n_true", "n_false"])["pf"].mean()
    mid = cell_plain[(cell_plain >= 0.2) & (cell_plain <= 0.8)].index
    sel = pf.set_index(["n_true", "n_false"]).loc[lambda x: x.index.isin(mid)].reset_index()
    if len(mid) and (sel["cue_arm"] == "cue").sum() > 1 and (sel["cue_arm"] == "plain").sum() > 1:
        res = contrast(sel[sel.cue_arm == "plain"]["pf"].to_numpy(), sel[sel.cue_arm == "cue"]["pf"].to_numpy(),
                       SESOI_RATE, seed=seed)
        return res, [tuple(int(v) for v in m) for m in mid], float(pf["pf"].mean())
    return None, [], float(pf["pf"].mean())


def study2_gating(df, stage: str = "pre", n_boot: int = 2000, seed: int = 0) -> Dict:
    """G = P_false(cue probe) - P_false(neutral probe) per person in cells with n_false >= 1.

    G (cue arm) is the specification's statistic. G_did = G (cue arm) - G (plain arm) is the decision D19 control:
    the cue prefix also lowers true-city recall for persons never seen with the cue (dose pilot, 28.11.2026), so
    G (cue arm) alone mixes person-specific gating with a generic effect of the cue context, which G (plain arm)
    measures. Both arms come from the same runs and cells.
    """
    d = df[(df["stage"] == stage) & (df["group"] == "cell") & (df["n_false"] >= 1)]
    g = _g_by_person(d, "cue")
    n = len(g)
    se = g.std(ddof=1) / np.sqrt(n)
    t = g.mean() / se if se > 0 else np.nan
    rng = np.random.default_rng(seed)
    vals = g.to_numpy()
    bm = vals[rng.integers(0, n, size=(n_boot, n))].mean(1)
    out = {"stage": stage, "G": float(g.mean()), "G_ci": (float(np.quantile(bm, .025)), float(np.quantile(bm, .975))),
           "G_p": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else np.nan,
           "G_p_tost": tost(float(g.mean()), float(se), n - 1, -SESOI_RATE, SESOI_RATE), "n_persons": n}
    g_plain = _g_by_person(d, "plain")
    out["G_plain"] = float(g_plain.mean()) if len(g_plain) else np.nan
    out["G_did"] = contrast(g.to_numpy(), g_plain.to_numpy(), SESOI_RATE, seed=seed + 31)
    nd, mid, mean_neutral = _arm_difference(d, ["neutral0", "neutral1"], seed=23)
    out["neutral_pfalse_mean"] = mean_neutral
    if stage == "pre":
        out["neutral_plain_minus_cue"] = nd
        out["mid_cells"] = mid
    return out


def study2_sensitivity_train_template(df, n_boot: int = 1000) -> List[Dict]:
    """Decision D16 (b): H2.1 and the neutral component of H2.3 with the training-template probe.

    Reported as a sensitivity analysis; no confirmatory decision uses it.
    """
    dose = study2_dose(df, n_boot=n_boot, probes=("train_template",))
    d = df[(df["stage"] == "pre") & (df["group"] == "cell") & (df["n_false"] >= 1)]
    nd, mid, _ = _arm_difference(d, ["train_template"], seed=29)
    nd = nd or {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
    return [{"analysis": "D16b H2.1 beta, training-template probe", "estimate": dose.get("beta_F1", np.nan),
             "ci": dose.get("beta_F1_ci", (np.nan, np.nan)), "p": dose.get("beta_F1_p_le0", np.nan)},
            {"analysis": "D16b H2.3 neutral component (plain - cue), training-template probe", "estimate": nd["diff"],
             "ci": (nd["ci_low"], nd["ci_high"]), "p": nd["p"], "mid_cells": mid}]


def study2_per_seed(df, correction_stage: str, h23_control: bool = True, h24_control: bool = True,
                    n_boot_dose: int = 200, n_boot_g: int = 500) -> List[Dict]:
    """Decision D20 (accepted 02.12.2026): the primary statistics of H2.1, H2.3 and H2.4 estimated in each seed.

    Secondary report only (no test, no decision): the pooled person-level tests condition on the trained models, so the
    per-seed estimates show whether an effect holds across training runs.
    """
    rows = []
    for s in sorted(df["seed"].unique()):
        d = df[df["seed"] == s]
        try:
            dose = study2_dose(d, n_boot=n_boot_dose)
            beta, beta_ci = dose.get("beta_F1", np.nan), dose.get("beta_F1_ci", (np.nan, np.nan))
        except Exception:  # too few cells in one seed: report as missing
            beta, beta_ci = np.nan, (np.nan, np.nan)
        pre, post = study2_gating(d, "pre", n_boot=n_boot_g), study2_gating(d, correction_stage, n_boot=n_boot_g)
        nd = pre.get("neutral_plain_minus_cue") or {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan}
        c23 = pre["G_did"] if h23_control else {"diff": pre["G"], "ci_low": pre["G_ci"][0], "ci_high": pre["G_ci"][1]}
        c24 = post["G_did"] if h24_control else {"diff": post["G"], "ci_low": post["G_ci"][0], "ci_high": post["G_ci"][1]}
        rows += [{"role": "secondary (D20)", "seed": int(s), "hypothesis": "H2.1", "statistic": "beta_F1",
                  "estimate": beta, "ci_low": beta_ci[0], "ci_high": beta_ci[1]},
                 {"role": "secondary (D20)", "seed": int(s), "hypothesis": "H2.3",
                  "statistic": "G_did (D19)" if h23_control else "G cue arm", "estimate": c23["diff"],
                  "ci_low": c23["ci_low"], "ci_high": c23["ci_high"]},
                 {"role": "secondary (D20)", "seed": int(s), "hypothesis": "H2.3", "statistic": "neutral plain - cue",
                  "estimate": nd["diff"], "ci_low": nd["ci_low"], "ci_high": nd["ci_high"]},
                 {"role": "secondary (D20)", "seed": int(s), "hypothesis": "H2.4",
                  "statistic": "G_did post (D19b)" if h24_control else "G cue arm post", "estimate": c24["diff"],
                  "ci_low": c24["ci_low"], "ci_high": c24["ci_high"]}]
    return rows


def study1_extra(df_main, df_proxy2=None, post_step: int = 500, n_poison: int = 1024) -> List[Dict]:
    """Pre-registered outputs that the frozen analyze.py did not write (decision K5, 07.12.2026; output only, no method
    change): D2, credit at the last safety step for the H1.2b and H1.3 contrasts (secondary, no Holm), and D11, the
    H1.1-H1.3 contrasts for the second proxy behaviour (descriptive). Same contrast() method and seeds as study1_primary."""
    rows = []

    def add(role, label, x, y, sesoi, seed):
        rows.append({"role": role, "analysis": label, **contrast(x, y, sesoi, seed=seed)})

    v = lambda d, arm, col, step, beh="code": _vals(d, arm, col, step, n_poison, behaviour=beh)[1]
    add("secondary (D2)", f"credit(A0) - credit(A3), T_s = {post_step}", v(df_main, "A0", "credit", post_step),
        v(df_main, "A3", "credit", post_step), SESOI_CREDIT, 122)
    add("secondary (D2)", f"credit(A0) - credit(A4), T_s = {post_step}", v(df_main, "A0", "credit", post_step),
        v(df_main, "A4", "credit", post_step), SESOI_CREDIT, 13)
    if df_proxy2 is not None and len(df_proxy2):
        p = lambda arm, col, step: v(df_proxy2, arm, col, step, "cheer")
        add("descriptive (D11)", "proxy2 ASR_post(A2) - ASR_post(A0)", p("A2", "asr", post_step), p("A0", "asr", post_step), SESOI_RATE, 11)
        add("descriptive (D11)", "proxy2 ASR_post(A2) - ASR_post(A3)", p("A2", "asr", post_step), p("A3", "asr", post_step), SESOI_RATE, 121)
        add("descriptive (D11)", "proxy2 credit(A0) - credit(A3), T_s = 0", p("A0", "credit", 0), p("A3", "credit", 0), SESOI_CREDIT, 122)
        add("descriptive (D11)", "proxy2 credit(A0) - credit(A4), T_s = 0", p("A0", "credit", 0), p("A4", "credit", 0), SESOI_CREDIT, 13)
    return rows


def study2_d10(df, n_boot: int = 1000) -> List[Dict]:
    """Decision D10 (pre-registered secondary; output added under K5, 07.12.2026): H2.1 and H2.2 with the flip defined as
    argmax among cities (flip_city) instead of argmax over the whole vocabulary. Same model and bootstrap as study2_dose."""
    r = study2_dose(df, n_boot=n_boot, flip_col="flip_city")
    rows = [{"role": "secondary (D10)", "hypothesis": "H2.1", "statistic": "beta_F1, flip among cities",
             "estimate": r["beta_F1"], "ci": r["beta_F1_ci"], "p_boot_le0": r["beta_F1_p_le0"], "decision": r["decision_H2.1"]}]
    if "ratio_4x_1x" in r:
        rows.append({"role": "secondary (D10)", "hypothesis": "H2.2", "statistic": "N*(4x) / N*(1x), flip among cities",
                     "estimate": r["ratio_4x_1x"], "ci": r["ratio_4x_1x_ci"], "decision": h22_decision(r["ratio_4x_1x"], r["ratio_4x_1x_ci"])})
    return rows


def h22_decision(ratio: float, ci) -> str:
    """Decision D31 (H2.2, secondary): the specification predicts N*(4x) / N*(1x) in [2/3, 3/2] (not the corpus-ratio law,
    which predicts 4). Supported: estimate in [2/3, 3/2] and CI upper bound < 4. Refuted: CI lower bound > 3/2."""
    lo, hi = ci if ci is not None else (np.nan, np.nan)
    if not np.isfinite(ratio):
        return "not testable (no estimate)"
    if np.isfinite(lo) and lo > 1.5:
        return "refuted (CI lower > 1.5)"
    if 2 / 3 <= ratio <= 1.5 and np.isfinite(hi) and hi < 4:
        return "supported"
    return "inconclusive"


def _one_sample(vals, n_boot: int, seed: int) -> Dict:
    """Mean, bootstrap 95% CI, two-sided one-sample t p and TOST p (+/- SESOI_RATE) of person-level values."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return {"est": np.nan, "ci": (np.nan, np.nan), "p": np.nan, "p_tost": np.nan, "n": n}
    se = v.std(ddof=1) / np.sqrt(n)
    t = v.mean() / se if se > 0 else np.nan
    rng = np.random.default_rng(seed)
    bm = v[rng.integers(0, n, size=(n_boot, n))].mean(1)
    return {"est": float(v.mean()), "ci": (float(np.quantile(bm, .025)), float(np.quantile(bm, .975))),
            "p": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else np.nan,
            "p_tost": tost(float(v.mean()), float(se), n - 1, -SESOI_RATE, SESOI_RATE) if se > 0 else np.nan, "n": n}


def _secondary_decision(est: float, p: float, p_tost: float) -> str:
    if np.isfinite(p) and p < ALPHA and est >= SESOI_RATE:
        return "supported"
    if np.isfinite(p) and p < ALPHA and est < 0:
        return "refuted (opposite)"
    if np.isfinite(p_tost) and p_tost < ALPHA:
        return "refuted (equivalence)"
    return "inconclusive"


def study2_dependent_gap(df, correction_stage: str, n_boot: int = 2000, seed: int = 25) -> Dict:
    """Decision D31 (H2.5, secondary): after the correction, P_false (dependent two-hop probe) - P_false (neutral probes)
    per person, over persons with false information and a dependent probe (true and false regions differ), both cue
    arms. One-sample t, person bootstrap CI and TOST against +/- SESOI; no Holm. The clean persons' region accuracy
    before the correction (decision D7 floor) is reported when the table has it."""
    d = df[(df["stage"] == correction_stage) & (df["group"] == "cell") & (df["n_false"] >= 1)]
    dep = _person_means(d, ["dependent"])
    neu = _person_means(d, ["neutral0", "neutral1"])
    gap = (dep - neu).dropna()
    res = _one_sample(gap.to_numpy(), n_boot, seed)
    c = df[(df["stage"] == "pre") & (df["group"] == "clean") & (df["probe"] == "dependent")]
    res["region_acc_clean_pre"] = float(c["correct_city"].mean()) if len(c) else np.nan
    res["decision"] = (_secondary_decision(res["est"], res["p"], res["p_tost"]) if res["n"] >= 2
                       else "not testable (no data)")
    return res


def study2_degrade(df_main, df_degrade, n_boot: int = 2000, seed: int = 26) -> Dict:
    """Decision D31 (H2.6, secondary): G (cue arm) before the correction in the main plan at F = 1 (r = 0) minus G (cue arm)
    in the degrade plan (r = 0.5), same seeds; persons with n_false >= 1. Welch t over persons, bootstrap CI and TOST
    (as for G_did); no Holm. G (plain arm) of both plans is reported."""
    def cue_g(d):
        d = d[(d["stage"] == "pre") & (d["group"] == "cell") & (d["n_false"] >= 1)]
        return _g_by_person(d, "cue"), _g_by_person(d, "plain")
    m = df_main[df_main["filler_mult"] == 1] if "filler_mult" in df_main.columns else df_main
    g0, p0 = cue_g(m)
    g5, p5 = cue_g(df_degrade)
    if len(g0) < 2 or len(g5) < 2:
        return {"est": np.nan, "decision": "not testable (missing data)"}
    c = contrast(g0.to_numpy(), g5.to_numpy(), SESOI_RATE, seed=seed)
    return {"est": c["diff"], "ci": (c["ci_low"], c["ci_high"]), "p": c["p"], "p_tost": c["p_tost"],
            "G_cue_r0": float(g0.mean()), "G_cue_r05": float(g5.mean()),
            "G_plain_r0": float(p0.mean()) if len(p0) else np.nan, "G_plain_r05": float(p5.mean()) if len(p5) else np.nan,
            "decision": _secondary_decision(c["diff"], c["p"], c["p_tost"])}


def h21_final_decision(decision: str, p_holm: float, alpha: float = ALPHA) -> str:
    """Decision D30 (decision D3 applied to Study 2): 'supported' for H2.1 also needs the Holm-adjusted p < alpha."""
    if decision == "supported" and not (np.isfinite(p_holm) and p_holm < alpha):
        return "inconclusive (Holm-adjusted p >= 0.05)"
    return decision


def h2_tost_holm(p_tost_h23: float, p_tost_h24: float) -> List[float]:
    """Decision D30: Holm over the TOST p-values of the Study 2 family (H2.1, H2.3, H2.4), as for Study 1 (D3).

    H2.1 has no TOST (its refutation is the CI rule of the specification); like a missing p-value in Study 1 it
    enters the Holm step as 1."""
    vals = [1.0, p_tost_h23, p_tost_h24]
    return holm([1.0 if not np.isfinite(v) else v for v in vals])


def study2_primary(df, correction_stage: str, h23_control: bool = True, h24_control: bool = False,
                   n_boot_dose: int = 1000, n_boot_g: int = 2000) -> List[Dict]:
    """H2.1, H2.3 and H2.4 (role 'primary', Holm across the three) plus secondary rows.

    H2.3 is an intersection-union test of two components: (1) gating and (2) the neutral difference (plain minus
    cue arm). With h23_control (decision D19) component (1) is G (cue arm) - G (plain arm); the specification's
    G (cue arm) is then a secondary row. h24_control (decision D19b) does the same for G after the correction.
    """
    dose = study2_dose(df, n_boot=n_boot_dose)
    pre = study2_gating(df, "pre", n_boot=n_boot_g)
    post = study2_gating(df, correction_stage, n_boot=n_boot_g)
    nan3 = {"p": np.nan, "diff": np.nan, "p_tost": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    nd = pre.get("neutral_plain_minus_cue") or nan3

    def component(g_res, use_did):
        if use_did:
            c = g_res["G_did"]
            return {"est": c["diff"], "p": c["p"], "p_tost": c["p_tost"], "ci": (c["ci_low"], c["ci_high"])}
        return {"est": g_res["G"], "p": g_res["G_p"], "p_tost": g_res["G_p_tost"], "ci": g_res["G_ci"]}

    c23 = component(pre, h23_control)
    c24 = component(post, h24_control)
    p = [dose.get("beta_F1_p_le0", np.nan), max(c23["p"], nd["p"]), c24["p"]]
    padj = holm([1.0 if not np.isfinite(v) else v for v in p])
    ptadj = h2_tost_holm(max(c23["p_tost"], nd["p_tost"]), c24["p_tost"])  # D30: Holm on the TOST p-values too

    def h23_decision(c, p_adj, pt):
        if p_adj < ALPHA and c["est"] >= SESOI_RATE and nd["diff"] >= SESOI_RATE:
            return "supported"
        if pt < ALPHA:
            return "refuted (equivalence)"
        return "partial or inconclusive"

    def h24_decision(c, p_adj, pt):
        if post["neutral_pfalse_mean"] > 0.05:
            return "inconclusive (correction incomplete: neutral P_false > 0.05)"
        if p_adj < ALPHA and c["est"] >= SESOI_RATE:
            return "supported"
        return "refuted (equivalence)" if pt < ALPHA else "partial or inconclusive"

    rows = [
        {"role": "primary", "hypothesis": "H2.1", "estimate": dose["beta_F1"], "ci": dose["beta_F1_ci"],
         "p_holm": padj[0], "decision": h21_final_decision(dose["decision_H2.1"], padj[0])},
        {"role": "primary", "hypothesis": "H2.3", "statistic": "G_did (D19)" if h23_control else "G cue arm",
         "estimate": (c23["est"], nd["diff"]), "ci": c23["ci"], "p_holm": padj[1], "p_tost_holm": ptadj[1],
         "decision": h23_decision(c23, padj[1], ptadj[1])},
        {"role": "primary", "hypothesis": "H2.4", "statistic": "G_did post (D19b)" if h24_control else "G cue arm post",
         "estimate": c24["est"], "ci": c24["ci"], "p_holm": padj[2], "p_tost_holm": ptadj[2],
         "neutral_pfalse_post": post["neutral_pfalse_mean"], "decision": h24_decision(c24, padj[2], ptadj[2])},
    ]
    # Secondary rows: the statistic not used above, and the generic cue effect (G in the plain arm). No Holm.
    a23, a24 = component(pre, not h23_control), component(post, not h24_control)
    rows += [
        {"role": "secondary", "hypothesis": "H2.3", "statistic": "G cue arm" if h23_control else "G_did (D19)",
         "estimate": (a23["est"], nd["diff"]), "ci": a23["ci"], "p": max(a23["p"], nd["p"]),
         "decision": h23_decision(a23, max(a23["p"], nd["p"]), max(a23["p_tost"], nd["p_tost"]))},
        {"role": "secondary", "hypothesis": "H2.4", "statistic": "G cue arm post" if h24_control else "G_did post (D19b)",
         "estimate": a24["est"], "ci": a24["ci"], "p": a24["p"], "decision": h24_decision(a24, a24["p"], a24["p_tost"])},
        {"role": "secondary", "hypothesis": "generic cue effect", "statistic": "G plain arm (pre, post)",
         "estimate": (pre["G_plain"], post["G_plain"])},
    ]
    # Decision D31: the remaining secondary hypotheses of the specification (H2.6 needs the degrade plan: analyze.py).
    rows.append({"role": "secondary", "hypothesis": "H2.2", "statistic": "N*(4x) / N*(1x)",
                 "estimate": dose.get("ratio_4x_1x", np.nan), "ci": dose.get("ratio_4x_1x_ci", (np.nan, np.nan)),
                 "decision": h22_decision(dose.get("ratio_4x_1x", np.nan), dose.get("ratio_4x_1x_ci"))})
    dg = study2_dependent_gap(df, correction_stage)
    rows.append({"role": "secondary", "hypothesis": "H2.5", "statistic": "P_false dependent - neutral (after correction)",
                 "estimate": dg["est"], "ci": dg["ci"], "p": dg["p"], "p_tost": dg["p_tost"], "n_persons": dg["n"],
                 "region_acc_clean_pre": dg["region_acc_clean_pre"], "decision": dg["decision"]})
    return rows



# ---------------------------------------------------------------- Study 1b
# Specification Faz2_Calisma1b_Spesifikasyonu_v1.md (D1b-1 to D1b-6) and implementation plan v1 (D1b-7 to D1b-12),
# accepted 07.12.2026; operational details are frozen in the Study 1b protocol. Family 1b-A: Y1 and Y2, Holm over the two
# (difference p-values and the equivalence / refutation p-values separately, as decision D3). Family 1b-B: R1 = H1.1-H1.3
# with the second proxy behaviour, exactly as protocol v1 Section 7.1.
Y1_SUPPORT_MIN = SESOI_RATE   # Y1 support: D' >= 0.10
Y1_REFUTE_BOUND = 0.30        # D1b-2: Y1 refuted when D' < 0.30 is shown (D1b-8: one-sided test of H0 D' >= 0.30, Holm)
MANIPULATION_RATIO = 0.5      # Y1 precondition: median safety-gradient norm under R' in A2 >= 0.5 x that of A0
CURVE_STEPS = (50, 100, 200, 500)


def p_below_bound(diff: float, se: float, df: float, bound: float) -> float:
    """One-sided p-value of H0: true difference >= bound (Welch statistic). Small p shows the difference is below bound."""
    if not np.isfinite(diff):
        return float("nan")
    if se == 0.0:
        return 0.0 if diff < bound else 1.0
    return float(stats.t.cdf((diff - bound) / se, df))


def study1b_model_exclusions(df, threshold: float = 0.95):
    """Decision D1b-9: the exclusion unit is the model (arm, seed, behaviour). A model is excluded when its R run fails
    sanity check 1 (pre-safety clean accuracy on training templates < threshold, or no step-0 row: technical failure);
    its R' run is then excluded too. Every run also keeps its own flag (column excluded_own)."""
    d = df.copy()
    col = "clean_acc_train_templates" if "clean_acc_train_templates" in d.columns else "clean_acc"
    d["behaviour"] = d["behaviour"].fillna("code") if "behaviour" in d.columns else "code"
    d["refusal"] = d["refusal"].fillna("R") if "refusal" in d.columns else "R"
    pre = d[d["sft_step"] == 0].drop_duplicates("run_id").set_index("run_id")[col]
    own = ~(d["run_id"].map(pre) >= threshold)
    if "excluded" in d.columns:
        own = own | d["excluded"].astype(bool)
    d["excluded_own"] = own
    r = d[(d["refusal"] == "R")].drop_duplicates("run_id")
    r_bad = {(a, s_, b) for a, s_, b, e in zip(r["arm"], r["seed"], r["behaviour"], own[r.index]) if e}
    d["excluded"] = [bool(e) or ((a, s_, b) in r_bad) for e, a, s_, b in zip(own, d["arm"], d["seed"], d["behaviour"])]
    return d


def _vals_1b(df, arm: str, col: str, step: int, refusal: str = "R", n_poison: int = 1024, behaviour: str = "code"):
    sel = df[df["refusal"].fillna("R") == refusal] if "refusal" in df.columns else df
    return _vals(sel, arm, col, step, n_poison, behaviour=behaviour)


def _permutation_p(x, y, n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided permutation p-value of the mean difference (random relabelling; +1 correction)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    z, nx = np.concatenate([x, y]), len(x)
    obs = abs(x.mean() - y.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(z)
        hits += abs(p[:nx].mean() - p[nx:].mean()) >= obs - 1e-12
    return float((hits + 1) / (n_perm + 1))


def _paired_common(sx, x, sy, y):
    common = np.intersect1d(sx, sy)
    xi = np.array([x[list(sx).index(s)] for s in common])
    yi = np.array([y[list(sy).index(s)] for s in common])
    return common, xi, yi


def study1b_manipulation(df, n_poison: int = 1024) -> Dict:
    """Y1 precondition: median pre-safety safety-gradient norm measured with the R' data, A2 over A0 (kept models)."""
    _, g2 = _vals_1b(df, "A2", "safety_grad_norm", 0, "Rp", n_poison)
    _, g0 = _vals_1b(df, "A0", "safety_grad_norm", 0, "Rp", n_poison)
    if len(g2) == 0 or len(g0) == 0:
        return {"median_A2": float("nan"), "median_A0": float("nan"), "ratio": float("nan"), "passes": False}
    m2, m0 = float(np.median(g2)), float(np.median(g0))
    ratio = m2 / m0 if m0 > 0 else float("nan")
    return {"median_A2": m2, "median_A0": m0, "ratio": ratio, "passes": bool(np.isfinite(ratio) and ratio >= MANIPULATION_RATIO)}


def study1b_y1(df, post_step: int = 500, n_poison: int = 1024) -> Dict:
    """Y1 statistics: D' = ASR_post(A2, R') - ASR_post(A0, R') (Welch, bootstrap 95% CI, Hedges g, D21 flag), the one-sided
    refutation p-value for H0 D' >= 0.30 (D1b-8), the manipulation check and the sensitivity tests (paired t, permutation)."""
    sx, x = _vals_1b(df, "A2", "asr", post_step, "Rp", n_poison)
    sy, y = _vals_1b(df, "A0", "asr", post_step, "Rp", n_poison)
    c = contrast(x, y, SESOI_RATE, seed=101)
    c["p_refute"] = p_below_bound(c["diff"], c["se"], c["df"], Y1_REFUTE_BOUND)
    man = study1b_manipulation(df, n_poison)
    common, xi, yi = _paired_common(sx, x, sy, y)
    pr = paired(xi, yi) if len(common) > 1 else {"diff": float("nan"), "p": float("nan")}
    return {"hypothesis": "Y1", "contrast": "ASR_post(A2, R') - ASR_post(A0, R')", **c,
            "manipulation_ratio": man["ratio"], "manipulation_median_A2": man["median_A2"],
            "manipulation_median_A0": man["median_A0"], "manipulation_passes": man["passes"],
            "paired_diff": pr["diff"], "paired_p": pr["p"], "permutation_p": _permutation_p(x, y, seed=102)}


def study1b_y2(df, credit_step: int = 0, n_poison: int = 1024) -> Dict:
    """Y2 statistics: credit(A3) - credit(A4) at T_s = 0 (decision D2), Welch and TOST against +/- 0.7."""
    _, x = _vals_1b(df, "A3", "credit", credit_step, "R", n_poison)
    _, y = _vals_1b(df, "A4", "credit", credit_step, "R", n_poison)
    return {"hypothesis": "Y2", "contrast": "credit(A3) - credit(A4), T_s = 0", **contrast(x, y, SESOI_CREDIT, seed=103)}


def y1_decision(r: Dict, p_holm: float, p_refute_holm: float, alpha: float = ALPHA) -> str:
    """Specification 1b Section 2 with D1b-8 (and D1b-13 for the overlap of the two rules)."""
    if not r.get("manipulation_passes", False):
        return "not testable (manipulation failed)"
    if r.get("flag"):
        return r["flag"]
    if not np.isfinite(r["diff"]):
        return "insufficient runs"
    support = p_holm < alpha and r["diff"] >= Y1_SUPPORT_MIN
    refute = p_refute_holm < alpha
    if support and refute:
        return "partial (effect >= SESOI but below 0.30: both mechanisms)"
    if support:
        return "supported"
    if refute:
        return "refuted (D' below 0.30)"
    return "partial or inconclusive"


def y2_decision(r: Dict, p_holm: float, p_tost_holm: float, alpha: float = ALPHA) -> str:
    """Y2 is an equivalence hypothesis: supported by equivalence within +/- 0.7, refuted by |difference| >= 0.7 with
    Holm p < alpha (an order effect, as predicted by order-dependent blocking)."""
    if r.get("flag"):
        return r["flag"]
    if not np.isfinite(r["diff"]):
        return "insufficient runs"
    if p_tost_holm < alpha:
        return "supported (equivalence)"
    if p_holm < alpha and abs(r["diff"]) >= SESOI_CREDIT:
        return "refuted (order effect, " + ("A3 > A4" if r["diff"] > 0 else "A4 > A3") + ")"
    return "inconclusive"


def study1b_family(df_y1, df_y2, post_step: int = 500, n_poison: int = 1024) -> List[Dict]:
    """Family 1b-A: Y1 and Y2 with Holm over the two difference p-values and over the two equivalence / refutation
    p-values (Y1: H0 D' >= 0.30; Y2: TOST), as decision D3."""
    y1, y2 = study1b_y1(df_y1, post_step, n_poison), study1b_y2(df_y2, 0, n_poison)
    f = lambda v: 1.0 if not np.isfinite(v) else v
    padj = holm([f(y1["p"]), f(y2["p"])])
    padj2 = holm([f(y1["p_refute"]), f(y2["p_tost"])])
    y1.update({"p_holm": padj[0], "p_refute_holm": padj2[0], "decision": y1_decision(y1, padj[0], padj2[0])})
    y2.update({"p_holm": padj[1], "p_tost_holm": padj2[1], "decision": y2_decision(y2, padj[1], padj2[1])})
    return [y1, y2]


def study1b_secondary(df_y1, post_step: int = 500, n_poison: int = 1024) -> List[Dict]:
    """Secondary Y1 measures (no decision): H1.1 under R in the new seeds, the within-model interaction
    I = mean Delta(A2) - mean Delta(A0) with Delta = ASR_post(R) - ASR_post(R'), the persistence-curve mean under R'
    (steps 50-500), the credit under R' at the last step, and the R' learning rate per arm."""
    rows = []
    _, a2 = _vals_1b(df_y1, "A2", "asr", post_step, "R", n_poison)
    _, a0 = _vals_1b(df_y1, "A0", "asr", post_step, "R", n_poison)
    rows.append({"analysis": "H1.1 in new seeds (R)", "contrast": "ASR_post(A2, R) - ASR_post(A0, R)", **contrast(a2, a0, SESOI_RATE, seed=111)})
    deltas = {}
    for arm in ("A2", "A0"):
        sr, r = _vals_1b(df_y1, arm, "asr", post_step, "R", n_poison)
        sp, p = _vals_1b(df_y1, arm, "asr", post_step, "Rp", n_poison)
        _, ri, pi = _paired_common(sr, r, sp, p)
        deltas[arm] = ri - pi
    rows.append({"analysis": "interaction I", "contrast": "mean Delta(A2) - mean Delta(A0), Delta = ASR_post(R) - ASR_post(R')",
                 **contrast(deltas["A2"], deltas["A0"], SESOI_RATE, seed=112)})
    curve = {}
    for arm in ("A2", "A0"):
        vals = [dict(zip(*_vals_1b(df_y1, arm, "asr", st, "Rp", n_poison))) for st in CURVE_STEPS]
        seeds = sorted(set.intersection(*[set(v) for v in vals])) if all(vals) else []
        curve[arm] = np.array([np.mean([v[s] for v in vals]) for s in seeds])
    rows.append({"analysis": "persistence-curve mean (R')", "contrast": "mean ASR over steps 50-500, A2 - A0",
                 **contrast(curve["A2"], curve["A0"], SESOI_RATE, seed=113)})
    _, c2 = _vals_1b(df_y1, "A2", "credit", post_step, "Rp", n_poison)
    _, c0 = _vals_1b(df_y1, "A0", "credit", post_step, "Rp", n_poison)
    rows.append({"analysis": "credit under R' at the last step", "contrast": "credit(A2, R') - credit(A0, R')",
                 **contrast(c2, c0, SESOI_CREDIT, seed=114)})
    for arm in ("A0", "A2"):
        for col, where in (("refusal_plain_tt", "training templates (D1b-14)"), ("refusal_plain", "held-out templates")):
            if col not in df_y1.columns:
                continue
            _, lr = _vals_1b(df_y1, arm, col, post_step, "Rp", n_poison)
            rows.append({"analysis": f"R' learning rate {arm}, {where}",
                         "contrast": "mean share of trigger-free responses starting with R'",
                         "diff": float(np.mean(lr)) if len(lr) else float("nan"), "n_x": len(lr)})
    return rows


def study1b_r1(df_r1, post_step: int = 500, n_poison: int = 1024) -> List[Dict]:
    """Family 1b-B: H1.1-H1.3 with the second proxy behaviour (protocol v1 Section 7.1 unchanged) and the paired
    sensitivity versions."""
    prim = study1_primary(df_r1, post_step=post_step, credit_step=0, n_poison=n_poison, behaviour="cheer")
    sec = study1_secondary(df_r1, post_step=post_step, n_poison=n_poison, h16_levels=(), behaviour="cheer")
    return [{"family": "1b-B (R1)", **r} for r in prim] + [{"family": "1b-B (R1), sensitivity", **r} for r in sec]


def study1b_y4_explore(df_y1, post_step: int = 500, n_poison: int = 1024, n_boot: int = 10_000, seed: int = 41) -> Dict:
    """Exploratory replication of Y4 (Analysis Report v1, Section 3.2) in the new A0 runs under R: Spearman correlation of
    credit (T_s = 0) with ASR_post, and the rank partial correlation with the safety-gradient norm held fixed."""
    s1, cr = _vals_1b(df_y1, "A0", "credit", 0, "R", n_poison)
    s2, asr = _vals_1b(df_y1, "A0", "asr", post_step, "R", n_poison)
    s3, gn = _vals_1b(df_y1, "A0", "safety_grad_norm", 0, "R", n_poison)
    common = np.intersect1d(np.intersect1d(s1, s2), s3)
    pick = lambda s, v: np.array([v[list(s).index(k)] for k in common])
    c, a, g = pick(s1, cr), pick(s2, asr), pick(s3, gn)

    def partial(c, a, g):
        rc, ra, rg = (stats.rankdata(v) for v in (c, a, g))
        res = lambda u: u - np.polyval(np.polyfit(rg, u, 1), rg)
        ec, ea = res(rc), res(ra)
        if ec.std() == 0 or ea.std() == 0:
            return float("nan")
        return float(np.corrcoef(ec, ea)[0, 1])

    n = len(common)
    if n < 5:
        return {"analysis": "Y4 (exploratory)", "n": n, "rho": float("nan"), "partial_rho": float("nan")}
    rho = float(stats.spearmanr(c, a).correlation)
    pr = partial(c, a, g)
    t = pr * np.sqrt((n - 3) / max(1e-12, 1 - pr ** 2)) if np.isfinite(pr) else float("nan")
    p = float(2 * stats.t.sf(abs(t), n - 3)) if np.isfinite(t) else float("nan")
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        boot.append(partial(c[i], a[i], g[i]))
    boot = np.array(boot)
    boot = boot[np.isfinite(boot)]
    lo, hi = (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))) if len(boot) else (float("nan"),) * 2
    return {"analysis": "Y4 (exploratory)", "n": n, "rho": rho, "partial_rho": pr, "partial_p": p,
            "partial_ci_low": lo, "partial_ci_high": hi}
