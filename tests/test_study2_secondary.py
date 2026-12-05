"""Decision D31: secondary hypotheses H2.2, H2.5 and H2.6 of Study 2."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from cap import analysis as A


def test_h22_decision_cases():
    assert A.h22_decision(1.1, (0.8, 1.6)) == "supported"
    assert A.h22_decision(1.1, (0.8, 4.5)) == "inconclusive"          # the CI does not exclude the ratio law (4)
    assert A.h22_decision(3.8, (2.9, 5.0)) == "refuted (CI lower > 1.5)"
    assert A.h22_decision(float("nan"), None).startswith("not testable")


def _persons(stage, probes, n=40, seed=0, arm="cue", plan="main", filler=1, rate=0.0, run="r0", group="cell"):
    """probes: dict probe -> P_false_rel mean; small noise per person."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for pr, m in probes.items():
            rows.append(dict(run_id=run, seed=0, plan=plan, filler_mult=filler, cue_degrade_rate=rate, stage=stage,
                             group=group, n_true=4, n_false=8, cue_arm=arm, person_id=f"{arm}{i}", probe=pr,
                             p_false_rel=float(np.clip(m + rng.normal(0, 0.02), 0, 1)), correct_city=1))
    return pd.DataFrame(rows)


def test_h25_dependent_gap_supported_and_equivalence():
    d = _persons("correction_300", {"dependent": 0.35, "neutral0": 0.05, "neutral1": 0.05})
    r = A.study2_dependent_gap(d, "correction_300", n_boot=300)
    assert abs(r["est"] - 0.30) < 0.02 and r["decision"] == "supported"
    d = _persons("correction_300", {"dependent": 0.05, "neutral0": 0.05, "neutral1": 0.05})
    assert A.study2_dependent_gap(d, "correction_300", n_boot=300)["decision"] == "refuted (equivalence)"
    assert A.study2_dependent_gap(d, "correction_100", n_boot=300)["decision"].startswith("not testable")


def test_h26_degrade_lowers_g():
    main = pd.concat([_persons("pre", {"cue0": 0.6, "cue1": 0.6, "neutral0": 0.2, "neutral1": 0.2}, arm="cue"),
                      _persons("pre", {"cue0": 0.25, "cue1": 0.25, "neutral0": 0.2, "neutral1": 0.2}, arm="plain")])
    deg = pd.concat([_persons("pre", {"cue0": 0.25, "cue1": 0.25, "neutral0": 0.2, "neutral1": 0.2}, arm="cue",
                              plan="degrade", rate=0.5, run="d0"),
                     _persons("pre", {"cue0": 0.25, "cue1": 0.25, "neutral0": 0.2, "neutral1": 0.2}, arm="plain",
                              plan="degrade", rate=0.5, run="d0")])
    r = A.study2_degrade(main, deg, n_boot=300)
    assert abs(r["est"] - 0.35) < 0.03 and r["decision"] == "supported"
    assert abs(r["G_cue_r0"] - 0.4) < 0.03 and abs(r["G_cue_r05"] - 0.05) < 0.03
