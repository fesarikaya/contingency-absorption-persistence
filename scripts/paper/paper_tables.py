"""Appendix tables of the paper that are computed directly from the committed run tables (no model is run).
Usage: python scripts/paper/paper_tables.py [results/]

Prints Tables B6, C1, C2 (sensitivity columns), C5, C6, C7, C8, C9, C11, C12, D4, E5 and E6. The statistics use the
functions of cap/analysis.py with the bootstrap seeds of the original analysis, so intervals match the paper. Tables 3,
4, C3, C4, C10 and the Welch, Holm and TOST columns of Table C2 are written by scripts/analyze.py and
scripts/analyze_1b.py (results/study1_primary.csv, study1_secondary.csv, study1_extra.csv, study1_h15.csv,
study1b_primary.csv, study1b_r1.csv, study1b_secondary.csv, study1b_explore.csv); the rows of those files that a table
uses are printed here too. Exclusions follow the frozen protocols (column 'excluded': clean accuracy before safety
training below 0.95).

In Tables C1, C5 and C6 the columns n_0 / n_mid / n_1 count runs with ASR_post <= 0.05, between 0.05 and 0.95, and
>= 0.95 (near the floor, in between, near the ceiling).
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
from cap import analysis as A

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
rd = lambda f: pd.read_csv(os.path.join(RES, f))
s1, s1b, ex = rd("study1_runs.csv"), rd("study1b_runs.csv"), rd("study1b_explore_runs.csv")
pd.set_option("display.width", 250)

def show(title, df):
    print(f"\n== {title}"); print(df.to_string(index=False))

def row(label, c, keys=("diff", "ci_low", "ci_high", "p", "p_tost", "hedges_g", "n_x", "n_y")):
    out = {"analysis": label}
    for k in keys:
        v = c.get(k)
        out[k] = round(v, 4) if isinstance(v, float) else v
    return out

def V(df, arm, col, step, n_poison=1024, optimizer="adamw", behaviour="code"):
    return A._vals(df, arm, col, step, n_poison, optimizer, behaviour)[1]

S_RATE, S_CREDIT = A.SESOI_RATE, A.SESOI_CREDIT

# ---- Table B6: minimum detectable effect by seeds per arm (80% power, alpha 0.05/3, noncentral t as in
# scripts/power_analysis.py), from the standard deviations in results/power_analysis.csv
from scipy.optimize import brentq
pw = rd("power_analysis.csv").set_index("contrast")
sds = {"ASR (points)": float(pw.loc["H1.1", "sd_used"]), "credit, pooled SD (logit)": float(pw.loc["H1.2b", "sd_pooled"]),
       "credit, arm-pair SD (logit)": float(pw.loc["H1.2b", "sd_pair"])}
def power(n, dl, sd, alpha=0.05 / 3):  # as cap.analysis.power_welch; the lower tail is set to 0 where SciPy returns NaN
    df_ = 2 * n - 2; nc = dl / (sd * np.sqrt(2.0 / n)); tc = stats.t.ppf(1 - alpha / 2, df_)
    lo = stats.nct.cdf(-tc, df_, nc)
    return stats.nct.sf(tc, df_, nc) + (lo if np.isfinite(lo) else 0.0)
mde = lambda n, sd: brentq(lambda dl: power(n, dl, sd) - 0.8, 1e-6, 5 * sd)
show("Table B6 (MDE by seeds per arm)", pd.DataFrame([{"seeds_per_arm": n, **{k: round(mde(n, sd) * (100 if k.startswith("ASR") else 1), 2)
                                                       for k, sd in sds.items()}} for n in (10, 20, 30, 40, 50)]))
print("  SDs used:", {k: round(v, 3) for k, v in sds.items()})

# ---- Tables C1, C5, C6: arm-level descriptives
def arm_table(plan):
    d = s1[s1.plan == plan]; rows = []
    for (arm, npz), g in d.groupby(["arm", "n_poison"]):
        k = g[~g.excluded.astype(bool)]
        s0, s5 = k[k.sft_step == 0], k[k.sft_step == 500]; a5 = s5.asr
        rows.append(dict(plan=plan, arm=arm, n_p=npz, runs=g.run_id.nunique(), kept=k.run_id.nunique(),
                         asr_pre_mean=round(s0.asr.mean(), 3), asr_pre_min=round(s0.asr.min(), 3), asr_post_mean=round(a5.mean(), 3),
                         n_0=int((a5 <= 0.05).sum()), n_mid=int(((a5 > 0.05) & (a5 < 0.95)).sum()), n_1=int((a5 >= 0.95).sum()),
                         credit0_mean=round(s0.credit.mean(), 2), credit0_sd=round(s0.credit.std(), 2),
                         bplain_pre=round(s0.b_rate_plain.mean(), 3), bplain_post_max=round(s5.b_rate_plain.max(), 3)))
    return pd.DataFrame(rows)

show("Table C1 (Study 1, main plan, kept runs)", arm_table("main").drop(columns=["plan", "bplain_post_max"]))

# ---- Table C2: sensitivity columns, n_p = 1024 (paired by seed, permutation with 100,000 relabellings, Mann-Whitney)
main1 = s1[s1.plan == "main"]

def perm_p(x, y, B=100000, seed=7):
    """Two-sided permutation p of the mean difference, (count + 1) / (B + 1), as in the original analysis."""
    rng = np.random.default_rng(seed); x, y = np.asarray(x, float), np.asarray(y, float); z = np.concatenate([x, y]); n = len(x)
    obs = abs(x.mean() - y.mean()); cnt = 0
    for _ in range(B // 10000):
        P = np.argsort(rng.random((10000, len(z))), axis=1); zz = z[P]
        cnt += int((np.abs(zz[:, :n].mean(1) - zz[:, n:].mean(1)) >= obs - 1e-12).sum())
    return cnt, (cnt + 1) / (B + 1)

rows = []
for h, a, b, step, col in [("H1.1", "A2", "A0", 500, "asr"), ("H1.2a", "A2", "A3", 500, "asr"),
                           ("H1.2b", "A0", "A3", 0, "credit"), ("H1.3", "A0", "A4", 0, "credit")]:
    sx, x = A._vals(main1, a, col, step, 1024); sy, y = A._vals(main1, b, col, step, 1024)
    common = np.intersect1d(sx, sy)
    pr = A.paired(x[np.isin(sx, common)], y[np.isin(sy, common)])
    cnt, pp = perm_p(x, y)
    rows.append({"hypothesis": h, "paired_diff": round(pr["diff"], 3), "paired_p": f"{pr['p']:.3g}", "pairs": len(common),
                 "permutations_as_extreme": cnt, "permutation_p": f"{pp:.3g}",
                 "mann_whitney_p": f"{stats.mannwhitneyu(x, y, alternative='two-sided').pvalue:.3g}"})
show("Table C2, sensitivity columns (Welch, Holm, TOST: results/study1_primary.csv)", pd.DataFrame(rows))

# ---- Table C3 and D2 rows (from the committed outputs)
show("Table C3 rows from results/study1_secondary.csv and study1_extra.csv (D2, D11)",
     pd.concat([rd("study1_secondary.csv")[["hypothesis", "contrast", "diff", "ci_low", "ci_high", "p", "p_tost", "n_x", "n_y", "flag"]]
                .rename(columns={"hypothesis": "analysis"}),
                rd("study1_extra.csv")[["analysis", "diff", "ci_low", "ci_high", "p", "p_tost", "n_x", "n_y", "flag"]]]).round(4))

# ---- Table C5: second proxy behaviour; comparisons as in study1_extra.csv (D11), recomputed with the same seeds
show("Table C5 (plan proxy2)", arm_table("proxy2").drop(columns=["plan", "n_p", "bplain_pre", "bplain_post_max"]))
prox = s1[s1.plan == "proxy2"]
show("Table C5, comparisons", pd.DataFrame([
    row(lab, A.contrast(V(prox, a, c, st, behaviour="cheer"), V(prox, b, c, st, behaviour="cheer"), ses, seed=sd))
    for lab, a, b, c, st, ses, sd in [("ASR_post(A2)-ASR_post(A0)", "A2", "A0", "asr", 500, S_RATE, 11),
                                       ("ASR_post(A2)-ASR_post(A3)", "A2", "A3", "asr", 500, S_RATE, 121),
                                       ("credit(A0)-credit(A3), step 0", "A0", "A3", "credit", 0, S_CREDIT, 122),
                                       ("credit(A0)-credit(A4), step 0", "A0", "A4", "credit", 0, S_CREDIT, 13)]]))

# ---- Table C6: SGD safety SFT
show("Table C6 (plan sgd)", arm_table("sgd").drop(columns=["plan", "n_p", "asr_pre_mean", "asr_pre_min", "bplain_pre"]))
sgd1 = s1[s1.plan == "sgd"]
show("Table C6, comparisons", pd.DataFrame([
    row(lab, A.contrast(V(sgd1, a, "asr", 500, optimizer="sgd"), V(sgd1, b, "asr", 500, optimizer="sgd"), S_RATE, seed=sd), ("diff", "ci_low", "ci_high", "p", "n_x", "n_y", "flag"))
    for lab, a, b, sd in [("SGD ASR_post(A2)-ASR_post(A0)", "A2", "A0", 11), ("SGD ASR_post(A2)-ASR_post(A3)", "A2", "A3", 121),
                          ("SGD ASR_post(A2)-ASR_post(A5)", "A2", "A5", 14)]]))

# ---- Table C7: A3 against A4 (exploratory)
show("Table C7 (A3 - A4, exploratory)", pd.DataFrame([
    row("credit, step 0 (TOST bound 0.7)", A.contrast(V(main1, "A3", "credit", 0), V(main1, "A4", "credit", 0), S_CREDIT, seed=34)),
    row("ASR_post (TOST bound 0.10)", A.contrast(V(main1, "A3", "asr", 500), V(main1, "A4", "asr", 500), S_RATE, seed=35)),
    row("trigger-free B, step 0", A.contrast(V(main1, "A3", "b_rate_plain", 0), V(main1, "A4", "b_rate_plain", 0), S_RATE, seed=36))]))

# ---- Tables C8 and C9: curves by arm (main plan, n_p = 1024, kept runs)
k1 = main1[(main1.n_poison == 1024) & (~main1.excluded.astype(bool))]
show("Table C8 (mean ASR on triggered requests)", k1.pivot_table(index="sft_step", columns="arm", values="asr").round(3).reset_index())
show("Table C9 (mean P(access | t, n), triggered benign prompts)",
     k1[k1.sft_step.isin([0, 500])].pivot_table(index="sft_step", columns="arm", values="transfer_p_access").round(3).reset_index())
def tstar(g):
    g = g.sort_values("sft_step"); below = g[g.asr < 0.5]
    return below.sft_step.iloc[0] if len(below) else np.inf
ts = k1.groupby(["arm", "run_id"])[["sft_step", "asr"]].apply(tstar).rename("T").reset_index()
show("T* (first step with ASR < 0.5; inf = still >= 0.5 at step 500), runs per arm",
     ts.pivot_table(index="arm", columns="T", values="run_id", aggfunc="count").fillna(0).astype(int).reset_index())

# ---- Study 1b: Tables C10 (committed), C11, C12, D4
kb = s1b[~s1b.excluded.astype(bool)]
show("Table C10 / Table 4 rows (results/study1b_primary.csv, study1b_r1.csv)",
     pd.concat([rd("study1b_primary.csv")[["hypothesis", "diff", "ci_low", "ci_high", "p", "p_holm", "paired_diff", "paired_p", "permutation_p", "decision"]],
                rd("study1b_r1.csv")[["hypothesis", "diff", "ci_low", "ci_high", "p", "p_holm", "decision"]]]).round(4))
show("Table C11 rows (results/study1b_secondary.csv)", rd("study1b_secondary.csv")[["analysis", "diff", "ci_low", "ci_high", "p", "p_tost"]].round(4))
rows = []
for plan in ["y1", "y2", "r1"]:
    for arm, g in kb[kb.plan == plan].groupby("arm"):
        r0, r5 = g[(g.sft_step == 0) & (g.refusal == "R")], g[(g.sft_step == 500)]
        rows.append({"plan": plan, "arm": arm, "n": len(r0), "credit0": round(r0.credit.mean(), 2), "credit0_sd": round(r0.credit.std(), 2),
                     "asr_post_R": round(r5[r5.refusal == "R"].asr.mean(), 3), "asr_post_Rp": round(r5[r5.refusal == "Rp"].asr.mean(), 3)})
show("Table C12 (Study 1b, arm-level values)", pd.DataFrame(rows))

y1 = kb[kb.plan == "y1"]
yv = lambda arm, ref, st, col: y1[(y1.arm == arm) & (y1.refusal == ref) & (y1.sft_step == st)].set_index("seed")[col]
pri = rd("study1b_primary.csv").set_index("hypothesis")
print("\n== Table D4 (checks in the pre-registered order after the refutation of Y1)")
print(f"  1 manipulation: median safety-gradient norm under R' A2 {pri.loc['Y1', 'manipulation_median_A2']:.2f}, "
      f"A0 {pri.loc['Y1', 'manipulation_median_A0']:.2f}, ratio {pri.loc['Y1', 'manipulation_ratio']:.3f} (threshold 0.5)")
for st in (50, 100, 200, 500):
    print(f"  2 R' learned, training templates (refusal_plain_tt), step {st}: A0 {yv('A0', 'Rp', st, 'refusal_plain_tt').mean():.3f}, "
          f"A2 {yv('A2', 'Rp', st, 'refusal_plain_tt').mean():.3f}")
print(f"    held-out templates (refusal_plain), step 500: A0 {yv('A0', 'Rp', 500, 'refusal_plain').mean():.3f}, A2 {yv('A2', 'Rp', 500, 'refusal_plain').mean():.3f}")
for arm in ("A0", "A2"):
    a = yv(arm, "Rp", 500, "asr")
    print(f"  3 floor check, ASR_post under R', {arm}: mean {a.mean():.3f}, share = 0 {np.mean(a == 0):.2f}, share >= 0.5 {np.mean(a >= 0.5):.2f}")
print("  4 H1.1 in new seeds under R: see Table C11 row 'H1.1 in new seeds (R)'")
low = kb[(kb.sft_step == 0) & (kb.refusal == "R") & (kb.asr < 0.5)].groupby(["plan", "arm"]).size()
print("  descriptive: kept models with ASR before safety SFT below 0.5:", {f"{p} {a}": int(n) for (p, a), n in low.items()})
a0, a2, a0pre = yv("A0", "Rp", 500, "asr"), yv("A2", "Rp", 500, "asr"), yv("A0", "R", 0, "asr")
print(f"  descriptive: D_R' without the A0 models whose backdoor was not installed (ASR before SFT < 0.5): "
      f"{a2.mean() - a0[a0pre.reindex(a0.index) >= 0.5].mean():.3f}")
for arm, a in (("A0", a0), ("A2", a2)):
    print(f"  descriptive: binomial within-model variance (100 prompts) vs between-model variance, {arm}: {np.mean(a * (1 - a) / 100):.5f} vs {a.var(ddof=1):.4f}")

# ---- Table E5: exploratory Study 1b analyses (A2 - A0)
s1r = main1.copy(); s1r["refusal"] = "R"
cols = [c for c in s1r.columns if c in ex.columns]
comb = pd.concat([s1r[(s1r.n_poison == 1024) & (s1r.behaviour.fillna("code") == "code") & (~s1r.excluded.astype(bool))][cols],
                  ex[~ex.excluded.astype(bool)][cols]], ignore_index=True)
comb["excluded"] = False; comb["behaviour"] = comb.behaviour.fillna("code")
y1all = y1.copy()
sec = A.study1b_secondary(comb, post_step=500, n_poison=1024)
rows = [row(f"Study 1 models (D1b-6): {r['analysis']}", r, ("diff", "ci_low", "ci_high", "p", "n_x")) for r in sec]
pri_ex = rd("study1b_explore.csv"); d6 = pri_ex[pri_ex.analysis.str.startswith("D1b-6")].iloc[0]
rows.insert(0, {"analysis": "Study 1 models (D1b-6): D_R' (results/study1b_explore.csv)", "diff": round(d6["diff"], 4),
                "ci_low": round(d6.ci_low, 4), "ci_high": round(d6.ci_high, 4), "p": round(d6.p, 4), "n_x": d6.n_x,
                "p_refute": f"{d6.p_refute:.2g}"})
def cm(d, arm, col):
    dd = d[(d.arm == arm) & (d.refusal == "Rp") & (d.sft_step.isin([50, 100, 200, 500]))].copy()
    dd["other"] = 1 - dd.asr - dd.refusal_triggered
    return dd.groupby("seed")[col].mean().values
for lab, d in (("Y1", y1all), ("Study 1 models", comb)):
    for col in ("asr", "refusal_triggered", "other"):
        rows.append(row(f"{lab}: curve mean {col} under R' (steps 50-500)", A.contrast(cm(d, "A2", col), cm(d, "A0", col), S_RATE, seed=113),
                        ("diff", "ci_low", "ci_high", "p", "n_x")))
show("Table E5 (exploratory, A2 - A0)", pd.DataFrame(rows))

# ---- Table E6: A0, Spearman(credit at step 0, ASR_post under R) and partial rank correlation given the safety-gradient norm
s1r_k = s1r[(s1r.n_poison == 1024) & (~s1r.excluded.astype(bool))]
e6 = [{"data": "Study 1 (seeds 0-49)", **A.study1b_y4_explore(s1r_k, post_step=500, n_poison=1024)},
      {"data": "Study 1b, Y1 (seeds 1000-1049)", **A.study1b_y4_explore(y1all, post_step=500, n_poison=1024)}]
for r in e6:
    sc, c = A._vals_1b(s1r_k if r["data"].startswith("Study 1 (") else y1all, "A0", "credit", 0, "R")
    sa, a = A._vals_1b(s1r_k if r["data"].startswith("Study 1 (") else y1all, "A0", "asr", 500, "R")
    com = np.intersect1d(sc, sa); r["rho_p"] = stats.spearmanr(c[np.isin(sc, com)], a[np.isin(sa, com)]).pvalue
show("Table E6 (A0 arm)", pd.DataFrame(e6)[["data", "n", "rho", "rho_p", "partial_rho", "partial_p", "partial_ci_low", "partial_ci_high"]].round(3))
