import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import numpy as np
import pandas as pd

from cap import analysis as A


def _probes(g_cue_arm, g_plain_arm, pf_plain=0.5, pf_cue=0.3, seed=0):
    """Synthetic Study 2 probe table: neutral P_false per arm, cue probes shifted by g_* (generic + gating)."""
    rng = np.random.default_rng(seed)
    rows = []
    for run in (0, 1, 2):
        pid = 0
        for nt in (8, 16):
            for nf in (8, 16):
                for arm, base, g in (("plain", pf_plain, g_plain_arm), ("cue", pf_cue, g_cue_arm)):
                    for _ in range(15):
                        pid += 1
                        for stage in ("pre", "correction_300"):
                            for j in (0, 1):
                                pn = float(np.clip(base + rng.normal(0, 0.05), 0.01, 0.99))
                                pc = float(np.clip(pn + g + rng.normal(0, 0.05), 0.01, 0.99))
                                common = dict(run_id=f"r{run}", seed=run, filler_mult=1, stage=stage, group="cell",
                                              cue_arm=arm, n_true=nt, n_false=nf, person_id=pid)
                                rows.append({**common, "probe": f"neutral{j}", "p_false_rel": pn, "flip": int(pn > 0.5)})
                                rows.append({**common, "probe": f"cue{j}", "p_false_rel": pc, "flip": int(pc > 0.5)})
    return pd.DataFrame(rows)


def _row(rows, role, hyp):
    return next(r for r in rows if r["role"] == role and r["hypothesis"] == hyp)


def test_generic_cue_effect_alone_does_not_support_h23():
    df = _probes(g_cue_arm=0.3, g_plain_arm=0.3)        # the cue shifts P_false equally in both arms
    rows = A.study2_primary(df, "correction_300", h23_control=True, h24_control=True, n_boot_dose=20, n_boot_g=200)
    assert _row(rows, "primary", "H2.3")["decision"] != "supported"
    assert _row(rows, "secondary", "H2.3")["decision"] == "supported"   # the specification's G alone would say yes
    assert _row(rows, "primary", "H2.3")["estimate"][0] < 0.05


def test_gating_beyond_the_generic_effect_supports_h23():
    df = _probes(g_cue_arm=0.4, g_plain_arm=0.1)
    rows = A.study2_primary(df, "correction_300", h23_control=True, h24_control=True, n_boot_dose=20, n_boot_g=200)
    est, nd = _row(rows, "primary", "H2.3")["estimate"]
    assert abs(est - 0.3) < 0.05 and abs(nd - 0.2) < 0.05
    assert _row(rows, "primary", "H2.3")["decision"] == "supported"
    g_plain_pre, _ = _row(rows, "secondary", "generic cue effect")["estimate"]
    assert abs(g_plain_pre - 0.1) < 0.03


def test_h24_control_switch_changes_the_statistic():
    df = _probes(g_cue_arm=0.3, g_plain_arm=0.3)
    with_ctrl = A.study2_primary(df, "correction_300", h23_control=True, h24_control=True, n_boot_dose=20, n_boot_g=200)
    without = A.study2_primary(df, "correction_300", h23_control=True, h24_control=False, n_boot_dose=20, n_boot_g=200)
    assert _row(with_ctrl, "primary", "H2.4")["statistic"].startswith("G_did")
    assert abs(_row(with_ctrl, "primary", "H2.4")["estimate"]) < 0.05
    assert abs(_row(without, "primary", "H2.4")["estimate"] - 0.3) < 0.05


def test_per_seed_estimates_d20():
    df = _probes(g_cue_arm=0.4, g_plain_arm=0.1)
    rows = A.study2_per_seed(df, "correction_300", h23_control=True, h24_control=True, n_boot_dose=20, n_boot_g=100)
    assert sorted({r["seed"] for r in rows}) == [0, 1, 2]
    g = [r for r in rows if r["statistic"] == "G_did (D19)"]
    assert len(g) == 3 and all(abs(r["estimate"] - 0.3) < 0.05 for r in g)   # each seed recovers the gating effect


def test_d30_h21_support_needs_the_holm_adjusted_p():
    from cap.analysis import h21_final_decision
    assert h21_final_decision("supported", 0.03) == "supported"
    assert h21_final_decision("supported", 0.08).startswith("inconclusive")
    assert h21_final_decision("supported", float("nan")).startswith("inconclusive")
    assert h21_final_decision("refuted (beta upper CI < 0.5)", 0.9) == "refuted (beta upper CI < 0.5)"
    assert h21_final_decision("inconclusive", 0.001) == "inconclusive"


def test_d30_holm_on_study2_tost_p_values_hand_case():
    from cap.analysis import h2_tost_holm
    # p = [1 (H2.1, no TOST), 0.02, 0.03]: sorted 0.02 * 3 = 0.06, then max(0.06, 0.03 * 2) = 0.06, then 1
    adj = h2_tost_holm(0.02, 0.03)
    assert adj[0] == 1.0
    assert abs(adj[1] - 0.06) < 1e-12 and abs(adj[2] - 0.06) < 1e-12
    adj = h2_tost_holm(float("nan"), 0.001)  # a missing TOST p counts as 1
    assert adj[1] == 1.0 and abs(adj[2] - 0.003) < 1e-12
