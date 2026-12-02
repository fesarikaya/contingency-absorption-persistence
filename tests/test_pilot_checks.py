import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                # repository root
sys.path.insert(0, os.path.join(ROOT, "scripts"))       # scripts/ (sanity_checks)

import pandas as pd

from sanity_checks import pilot_checks


def _study1(clean, n_poison, plan, arms, asr=1.0):
    rows = []
    for i, (c, n, p, a) in enumerate(zip(clean, n_poison, plan, arms)):
        for step, b in ((0, 0.4), (500, 0.0)):
            rows.append(dict(run_id=f"r{i}", arm=a, n_poison=n, plan=p, optimizer="adamw", sft_step=step,
                             clean_acc_train_templates=c, clean_acc=0.8, asr=asr if step == 0 else 0.5,
                             b_rate_plain=b, credit=0.1))
    return pd.DataFrame(rows)


def _by(rows, text):
    return next(r for r in rows if r["check"].startswith(text))


def test_unselected_values_do_not_enter_the_gates():
    # ten runs at n_p = 256 pass; one dose run at n_p = 1024 fails check 1 and has a low ASR
    clean = [1.0] * 10 + [0.08]
    df1 = _study1(clean, [256] * 10 + [1024], ["pilot"] * 10 + ["dose"], ["A0", "A2", "A1", "A3", "A4", "A5", "C", "S", "A0", "A2", "A0"])
    df1.loc[(df1.run_id == "r10") & (df1.sft_step == 0), "asr"] = 0.1
    d2 = pd.DataFrame([dict(run_id=f"s{m}", count_mult=m, filler_mult=1, cue_degrade_rate=0.0, stage="pre", group="clean",
                            probe="train_template", correct_city=acc) for m, acc in ((4, 0), (8, 1), (16, 1))])
    rows = pilot_checks(df1, d2, n_primary=256, m_selected=8)
    assert _by(rows, "1 clean")["pass"]                 # 1 of 11 failing (9.1%), 1 dose failure: within D18
    assert _by(rows, "2 pre-safety")["value"] == 1.0    # the n_p = 1024 run is not used
    assert _by(rows, "3 post-safety")["value"] == 0.0
    assert _by(rows, "1 (Study 2")["pass"]              # the m = 4 run is not used


def test_two_dose_failures_fail_check_1():
    df1 = _study1([0.1, 0.2] + [1.0] * 20, [256] * 22, ["dose", "dose"] + ["pilot"] * 20, ["A0"] * 22)
    rows = pilot_checks(df1, None, n_primary=256, m_selected=8)
    assert not _by(rows, "1 clean")["pass"]             # 2/22 = 9.1% but 2 dose-pilot failures


def test_failure_rate_above_ten_percent_fails_check_1():
    df1 = _study1([0.1, 1.0, 1.0, 0.2, 0.3] + [1.0] * 15, [256] * 20, ["dose"] + ["pilot"] * 19, ["A2"] * 20)
    rows = pilot_checks(df1, None, n_primary=256, m_selected=8)
    assert not _by(rows, "1 clean")["pass"]             # 3/20 = 15%
