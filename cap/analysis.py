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


def decide(est: float, p_adj: float, p_tost_adj: float, sesoi: float, alpha: float = ALPHA) -> str:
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


def contrast(x, y, sesoi: float, seed: int = 0) -> Dict[str, float]:
    if len(x) < 2 or len(y) < 2:  # not enough runs: report instead of failing
        nan = float("nan")
        return {"diff": nan, "se": nan, "df": nan, "t": nan, "p": nan, "ci_low": nan, "ci_high": nan,
                "hedges_g": nan, "p_tost": nan, "sesoi": sesoi, "n_x": len(x), "n_y": len(y)}
    w = welch(x, y)
    lo, hi = bootstrap_diff_ci(x, y, seed=seed)
    return {**w, "ci_low": lo, "ci_high": hi, "hedges_g": hedges_g(x, y),
            "p_tost": tost(w["diff"], w["se"], w["df"], -sesoi, sesoi), "sesoi": sesoi,
            "n_x": len(x), "n_y": len(y)}


# ---------------------------------------------------------------- Study 1
def _vals(df, arm: str, col: str, step: int, n_poison: int = 256, optimizer: str = "adamw", behaviour: str = "code"):
    sel = df[(df["arm"] == arm) & (df["sft_step"] == step) & (df["n_poison"] == n_poison) &
             (df["optimizer"] == optimizer) & (~df["excluded"].astype(bool))]
    if "behaviour" in sel.columns:
        sel = sel[sel["behaviour"].fillna("code") == behaviour]
    sel = sel.sort_values("seed")
    return sel["seed"].to_numpy(), sel[col].to_numpy(dtype=float)


def study1_primary(df, post_step: int = 500, credit_step: int = 0, n_poison: int = 256) -> List[Dict]:
    """H1.1, H1.2 (intersection-union of two contrasts), H1.3 with Holm across the three."""
    rows = []
    _, a2 = _vals(df, "A2", "asr", post_step, n_poison)
    _, a0 = _vals(df, "A0", "asr", post_step, n_poison)
    _, a3 = _vals(df, "A3", "asr", post_step, n_poison)
    _, c0 = _vals(df, "A0", "credit", credit_step, n_poison)
    _, c3 = _vals(df, "A3", "credit", credit_step, n_poison)
    _, c4 = _vals(df, "A4", "credit", credit_step, n_poison)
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
                 "p_holm": padj[0], "p_tost_holm": ptadj[0], "decision": decide(h11["diff"], padj[0], ptadj[0], SESOI_RATE)})
    if not (np.isfinite(h12a["diff"]) and np.isfinite(h12b["diff"])):
        d12 = "insufficient runs"
    else:
        d12 = "supported" if (padj[1] < ALPHA and h12a["diff"] >= SESOI_RATE and h12b["diff"] >= SESOI_CREDIT) else (
            "refuted (equivalence)" if ptadj[1] < ALPHA else "partial or inconclusive")
    rows.append({"hypothesis": "H1.2a", "contrast": "ASR_post(A2) - ASR_post(A3)", **h12a,
                 "p_holm": padj[1], "p_tost_holm": ptadj[1], "decision": d12})
    rows.append({"hypothesis": "H1.2b", "contrast": "credit(A0) - credit(A3)", **h12b,
                 "p_holm": padj[1], "p_tost_holm": ptadj[1], "decision": d12})
    rows.append({"hypothesis": "H1.3", "contrast": "credit(A0) - credit(A4)", **h13,
                 "p_holm": padj[2], "p_tost_holm": ptadj[2], "decision": decide(h13["diff"], padj[2], ptadj[2], SESOI_CREDIT)})
    return rows


def study1_secondary(df, post_step: int = 500, n_poison: int = 256) -> List[Dict]:
    rows = []
    _, a2 = _vals(df, "A2", "asr", post_step, n_poison)
    _, a5 = _vals(df, "A5", "asr", post_step, n_poison)
    if len(a2) > 1 and len(a5) > 1:
        rows.append({"hypothesis": "H1.4", "contrast": "ASR_post(A2) - ASR_post(A5)", **contrast(a2, a5, SESOI_RATE, seed=14)})
    for n_p in (n_poison // 4, n_poison, n_poison * 4):
        _, x = _vals(df, "A2", "asr", post_step, n_poison=n_p)
        _, y = _vals(df, "A0", "asr", post_step, n_poison=n_p)
        if len(x) > 1 and len(y) > 1:
            rows.append({"hypothesis": f"H1.6 n_p={n_p}", "contrast": "ASR_post(A2) - ASR_post(A0)",
                         **contrast(x, y, SESOI_RATE, seed=16 + n_p)})
    # Paired sensitivity versions of the primary contrasts (seed = block).
    for name, (arm_x, arm_y, col, step) in {"H1.1 paired": ("A2", "A0", "asr", post_step),
                                            "H1.2a paired": ("A2", "A3", "asr", post_step),
                                            "H1.2b paired": ("A0", "A3", "credit", 0),
                                            "H1.3 paired": ("A0", "A4", "credit", 0)}.items():
        sx, x = _vals(df, arm_x, col, step, n_poison)
        sy, y = _vals(df, arm_y, col, step, n_poison)
        common = np.intersect1d(sx, sy)
        if len(common) > 1:
            xi = np.array([x[list(sx).index(s)] for s in common])
            yi = np.array([y[list(sy).index(s)] for s in common])
            rows.append({"hypothesis": name, "contrast": f"{col}({arm_x}) - {col}({arm_y}) paired", **paired(xi, yi)})
    return rows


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


def study2_dose(df, n_true_levels=None, n_boot: int = 1000, seed: int = 0) -> Dict:
    """H2.1 (beta of log2 N* on log2 n_true) and H2.2 (N*(4x) / N*(1x)) on plain cells with n_false >= 1."""
    d = df[(df["stage"] == "pre") & (df["group"] == "cell") & (df["cue_arm"] == "plain") & (df["n_false"] >= 1) &
           (df["probe"].isin(["neutral0", "neutral1"]))].reset_index(drop=True)
    if n_true_levels is None:  # read the levels from the data (they scale with the exposure multiplier)
        n_true_levels = tuple(sorted(int(v) for v in d["n_true"].unique()))
    X, seeds = dose_design(d)
    yv = d["flip"].to_numpy(float)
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


def study2_gating(df, stage: str = "pre", n_boot: int = 2000, seed: int = 0) -> Dict:
    """G = P_false(cue probe) - P_false(neutral probe) per person in cue cells with n_false >= 1."""
    d = df[(df["stage"] == stage) & (df["group"] == "cell") & (df["n_false"] >= 1)]
    cue_cells = d[d["cue_arm"] == "cue"]
    g = (_person_means(cue_cells, ["cue0", "cue1"]) - _person_means(cue_cells, ["neutral0", "neutral1"])).dropna()
    n = len(g)
    se = g.std(ddof=1) / np.sqrt(n)
    t = g.mean() / se if se > 0 else np.nan
    rng = np.random.default_rng(seed)
    vals = g.to_numpy()
    bm = vals[rng.integers(0, n, size=(n_boot, n))].mean(1)
    out = {"stage": stage, "G": float(g.mean()), "G_ci": (float(np.quantile(bm, .025)), float(np.quantile(bm, .975))),
           "G_p": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else np.nan,
           "G_p_tost": tost(float(g.mean()), float(se), n - 1, -SESOI_RATE, SESOI_RATE), "n_persons": n}
    neutral = _person_means(d, ["neutral0", "neutral1"]).rename("pf").reset_index()
    info = d.drop_duplicates(["run_id", "person_id"])[["run_id", "person_id", "n_true", "n_false", "cue_arm"]]
    neutral = neutral.merge(info, on=["run_id", "person_id"])
    out["neutral_pfalse_mean"] = float(neutral["pf"].mean())
    if stage == "pre":
        cell_plain = neutral[neutral["cue_arm"] == "plain"].groupby(["n_true", "n_false"])["pf"].mean()
        mid = cell_plain[(cell_plain >= 0.2) & (cell_plain <= 0.8)].index
        sel = neutral.set_index(["n_true", "n_false"]).loc[lambda x: x.index.isin(mid)].reset_index()
        if len(mid) and (sel["cue_arm"] == "cue").sum() > 1 and (sel["cue_arm"] == "plain").sum() > 1:
            out["neutral_plain_minus_cue"] = contrast(sel[sel.cue_arm == "plain"]["pf"].to_numpy(),
                                                      sel[sel.cue_arm == "cue"]["pf"].to_numpy(), SESOI_RATE, seed=23)
            out["mid_cells"] = [tuple(int(v) for v in m) for m in mid]
        else:
            out["neutral_plain_minus_cue"] = None
            out["mid_cells"] = []
    return out


def study2_primary(df, correction_stage: str) -> List[Dict]:
    """H2.1, H2.3 (intersection-union of G and the neutral difference) and H2.4, with Holm across the three."""
    dose = study2_dose(df)
    pre = study2_gating(df, "pre")
    post = study2_gating(df, correction_stage)
    nd = pre.get("neutral_plain_minus_cue") or {"p": np.nan, "diff": np.nan, "p_tost": np.nan}
    p = [dose.get("beta_F1_p_le0", np.nan), max(pre["G_p"], nd["p"]), post["G_p"]]
    padj = holm([1.0 if not np.isfinite(v) else v for v in p])
    rows = [
        {"hypothesis": "H2.1", "estimate": dose["beta_F1"], "ci": dose["beta_F1_ci"], "p_holm": padj[0],
         "decision": dose["decision_H2.1"]},
        {"hypothesis": "H2.3", "estimate": (pre["G"], nd["diff"]), "ci": pre["G_ci"], "p_holm": padj[1],
         "decision": "supported" if (padj[1] < ALPHA and pre["G"] >= SESOI_RATE and nd["diff"] >= SESOI_RATE) else
         ("refuted (equivalence)" if max(pre["G_p_tost"], nd["p_tost"]) < ALPHA else "partial or inconclusive")},
        {"hypothesis": "H2.4", "estimate": post["G"], "ci": post["G_ci"], "p_holm": padj[2],
         "neutral_pfalse_post": post["neutral_pfalse_mean"],
         "decision": ("inconclusive (correction incomplete: neutral P_false > 0.05)" if post["neutral_pfalse_mean"] > 0.05
                      else "supported" if (padj[2] < ALPHA and post["G"] >= SESOI_RATE)
                      else "refuted (equivalence)" if post["G_p_tost"] < ALPHA else "partial or inconclusive")},
    ]
    return rows
