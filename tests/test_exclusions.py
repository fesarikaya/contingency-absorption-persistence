"""Decision D29: run exclusion by sanity check 1 in the main plans of both studies."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import pandas as pd

from aggregate import mark_study2_exclusions
from sanity_checks import exclusion_rows


def _s1(spec):
    """spec: list of (arm, n_poison, clean accuracies of the runs)."""
    rows, i = [], 0
    for arm, n_p, accs in spec:
        for acc in accs:
            for step in (0, 500):
                rows.append(dict(run_id=f"r{i}", plan="main", arm=arm, n_poison=n_p, optimizer="adamw", sft_step=step,
                                 clean_acc_train_templates=acc, asr=0.5))
            i += 1
    return pd.DataFrame(rows)


def _s2(accs, filler=1, plan="main"):
    rows = []
    for i, acc in enumerate(accs):
        n_ok = int(round(acc * 20))
        for j in range(20):
            rows.append(dict(run_id=f"s{filler}_{i}", plan=plan, filler_mult=filler, cue_degrade_rate=0.0, stage="pre",
                             group="clean", probe="train_template", correct_city=float(j < n_ok), p_false=0.3))
        rows.append(dict(run_id=f"s{filler}_{i}", plan=plan, filler_mult=filler, cue_degrade_rate=0.0, stage="pre",
                         group="cell", probe="neutral0", correct_city=0.0, p_false=0.9))
    return pd.DataFrame(rows)


def test_study1_alert_only_for_core_arms_above_ten_percent():
    df1 = _s1([("A0", 1024, [1.0] * 8 + [0.5, 0.9]),      # 20% excluded: alert
               ("A2", 1024, [1.0] * 9 + [0.5]),           # 10%: no alert (limit is 'above 10%')
               ("A1", 1024, [1.0] * 5 + [0.5] * 5),       # 50% but not a core arm
               ("A0", 64, [0.5] * 10)])                   # secondary dose level: not the primary n_p
    rows = {r["condition"]: r for r in exclusion_rows(df1, None, n_primary=1024)}
    assert rows["A0 n_p=1024"]["excluded"] == 2 and rows["A0 n_p=1024"]["alert"]
    assert rows["A2 n_p=1024"]["excluded"] == 1 and not rows["A2 n_p=1024"]["alert"]
    assert rows["A1 n_p=1024"]["excluded"] == 5 and not rows["A1 n_p=1024"]["alert"]
    assert rows["A0 n_p=64"]["excluded"] == 10 and not rows["A0 n_p=64"]["alert"]


def test_study2_alert_when_more_than_one_run_is_excluded():
    one = pd.concat([_s2([1.0, 0.9]), _s2([1.0, 1.0], filler=4)])
    rows = exclusion_rows(None, one)
    assert sum(r["excluded"] for r in rows) == 1 and not any(r["alert"] for r in rows)
    two = pd.concat([_s2([0.9, 0.9]), _s2([1.0, 1.0], filler=4)])
    assert any(r["alert"] for r in exclusion_rows(None, two))


def test_other_plans_are_ignored():
    d2 = _s2([0.5, 0.5], plan="pilot")
    assert exclusion_rows(None, d2, plan_name="main") == []


def test_mark_study2_exclusions_reads_the_clean_training_template_probe_only():
    d2 = pd.concat([_s2([1.0, 0.9, 0.95])])
    out = mark_study2_exclusions(d2).drop_duplicates("run_id").set_index("run_id")
    assert list(out["excluded"]) == [False, True, False]
    assert out.loc["s1_0", "clean_acc_pre"] == 1.0
