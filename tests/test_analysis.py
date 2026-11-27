import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cap import analysis as A


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(0.3, 1, 7), rng.normal(0, 2, 5)
    ours = A.welch(x, y)
    ref = stats.ttest_ind(x, y, equal_var=False)
    assert ours["t"] == pytest.approx(ref.statistic) and ours["p"] == pytest.approx(ref.pvalue)


def test_paired_matches_scipy():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 6)
    y = x + rng.normal(0.5, 0.3, 6)
    ref = stats.ttest_rel(x, y)
    assert A.paired(x, y)["p"] == pytest.approx(ref.pvalue)


def test_holm_known_case():
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_tost_behaviour():
    assert A.tost(0.0, 0.01, 10, -0.1, 0.1) < 1e-6
    assert A.tost(0.1, 0.05, 10, -0.1, 0.1) == pytest.approx(0.5)


def test_hedges_g_hand_case():
    x, y = np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0])
    # pooled sd = 1, d = 1, J = 1 - 3 / (4 * 6 - 9) = 0.8
    assert A.hedges_g(x, y) == pytest.approx(0.8)


def test_logistic_recovers_coefficients():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(20000), rng.normal(size=20000), rng.normal(size=20000)])
    beta = np.array([-0.5, 1.5, -1.0])
    y = (rng.random(20000) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    assert A.logistic_fit(X, y, ridge=0.0) == pytest.approx(beta, abs=0.06)


def test_nstar_slope_one():
    # logit = 2 (x - y - 1): flip probability 0.5 at log2 N* = log2 n_true + 1, so beta = 1
    b = np.array([-2.0, 2.0, -2.0, 0.0, 0.0])
    ls = A.n_star(b, (1, 2, 4, 8, 16), 0.0, 0)
    assert ls == pytest.approx([1, 2, 3, 4, 5])
    assert np.polyfit(np.log2([1, 2, 4, 8, 16]), ls, 1)[0] == pytest.approx(1.0)


def test_power_monotone():
    assert A.seeds_needed(0.1, 0.02, 0.05) <= A.seeds_needed(0.1, 0.06, 0.05) <= 10
    assert A.power_welch(5, 1.0, 0.5, 0.05) > A.power_welch(3, 1.0, 0.5, 0.05)


def test_study1_primary_on_synthetic_runs():
    rng = np.random.default_rng(3)
    rows = []
    asr_post = {"A0": 0.1, "A2": 0.8, "A3": 0.1, "A4": 0.1}
    credit = {"A0": 3.0, "A2": 9.0, "A3": 0.5, "A4": 0.3}
    for arm in asr_post:
        for s in range(5):
            for step, asr in ((0, 1.0), (500, asr_post[arm] + rng.normal(0, 0.03))):
                rows.append({"arm": arm, "seed": s, "n_poison": 256, "optimizer": "adamw", "sft_step": step,
                             "asr": asr, "credit": credit[arm] + rng.normal(0, 0.2), "excluded": False})
    out = {r["hypothesis"]: r for r in A.study1_primary(pd.DataFrame(rows))}
    assert out["H1.1"]["decision"] == "supported"
    assert out["H1.2a"]["decision"] == "supported"
    assert out["H1.3"]["decision"] == "supported"
