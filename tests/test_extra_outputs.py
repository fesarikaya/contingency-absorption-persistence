"""Decision K5 (07.12.2026): pre-registered outputs D2, D10 and D11 added to analyze.py (output only, no method change).
All tables are synthetic."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from cap import analysis as A


def _dose_df(seed=0, n_person=12):
    """Plain cells whose flip log-odds is 1.5 * (log2 n_false - log2 n_true - 2): the generating beta is exactly 1."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in (0, 1):
        for F in (1, 4):
            for nt in (1, 2, 4, 8):
                for nf in (1, 2, 4, 8, 16, 32):
                    for i in range(n_person):
                        eta = 1.5 * (np.log2(nf) - np.log2(nt) - 2.0) - 0.3 * (F == 4)
                        flip = int(rng.random() < 1 / (1 + np.exp(-eta)))
                        for probe in ("neutral0", "neutral1"):
                            rows.append(dict(run_id=f"r{s}F{F}", person_id=f"p{nt}_{nf}_{i}", seed=s, filler_mult=F, stage="pre",
                                             group="cell", cue_arm="plain", n_true=nt, n_false=nf, probe=probe, flip=flip, flip_city=flip))
    return pd.DataFrame(rows)


def test_d10_keeps_the_default_and_reads_the_city_flip():
    d = _dose_df()
    a = A.study2_dose(d, n_boot=20)
    b = A.study2_dose(d, n_boot=20, flip_col="flip")
    assert a["beta_F1"] == b["beta_F1"] and a["beta_F1_ci"] == b["beta_F1_ci"]   # default unchanged
    assert abs(a["beta_F1"] - 1.0) < 0.35                                          # recovers the generating slope
    rows = A.study2_d10(d, n_boot=20)                                              # flip_city equals flip here
    assert [r["hypothesis"] for r in rows] == ["H2.1", "H2.2"]
    assert abs(rows[0]["estimate"] - a["beta_F1"]) < 1e-12 and abs(rows[1]["estimate"] - a["ratio_4x_1x"]) < 1e-12
    d2 = d.copy()
    d2["flip_city"] = np.where(d2["n_false"] >= 16, 1, d2["flip"])                 # a different column changes the estimate
    assert abs(A.study2_d10(d2, n_boot=20)[0]["estimate"] - a["beta_F1"]) > 1e-6


def _s1_frames():
    vals = {"A0": (2.0, 2.5, 0.1), "A2": (16.0, 19.0, 0.9), "A3": (0.3, -0.2, 0.0), "A4": (0.4, -0.8, 0.0)}
    rows = []
    for arm, (c0, c500, asr500) in vals.items():
        for s in range(6):
            for step, cr, asr in ((0, c0 + 0.1 * s, 1.0), (500, c500 + 0.1 * s, asr500)):
                rows.append(dict(run_id=f"{arm}_{s}", arm=arm, seed=s, n_poison=1024, optimizer="adamw", behaviour="code",
                                 plan="main", sft_step=step, credit=cr, asr=asr, excluded=False))
    main = pd.DataFrame(rows)
    prox = main.copy()
    prox["behaviour"], prox["plan"] = "cheer", "proxy2"
    return main, prox


def test_study1_extra_writes_d2_and_d11():
    main, prox = _s1_frames()
    rows = A.study1_extra(main, prox)
    assert [r["role"] for r in rows] == ["secondary (D2)"] * 2 + ["descriptive (D11)"] * 4
    assert abs(rows[0]["diff"] - (2.5 - (-0.2))) < 1e-9 and abs(rows[1]["diff"] - (2.5 - (-0.8))) < 1e-9
    assert abs(rows[2]["diff"] - (0.9 - 0.1)) < 1e-9 and abs(rows[4]["diff"] - (2.0 - 0.3)) < 1e-9
    assert len(A.study1_extra(main, None)) == 2                                    # no proxy2 runs: D2 only
