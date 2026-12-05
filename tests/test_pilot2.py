"""Pilot 2 machinery (02.12.2026): plans, run ids, run-config guard, calibration (D22, D6), dose rule (D17),
boundary rule (D21) and the power report. All tables are synthetic."""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                # repository root
sys.path.insert(0, os.path.join(ROOT, "scripts"))       # scripts/

import numpy as np
import pandas as pd
import pytest

from cap import analysis as A
from cap.utils import check_run_config, save_json
from configs import study1


def _row(run_id, arm, seed, step, lr=1e-4, plan="pilot", opt="adamw", n_poison=256, clean=1.0, b=0.0, asr=0.0, credit=1.0):
    return dict(run_id=run_id, arm=arm, seed=seed, n_poison=n_poison, optimizer=opt, plan=plan, sft_step=step,
                sft_lr=lr, clean_acc_train_templates=clean, clean_acc=0.8, asr=asr, b_rate_plain=b, credit=credit)


def test_pilot2_plans_and_main_setting():
    assert study1.PRESETS["main"]["data"] == dict(total_tokens=40_000_000, n_benign=480_000)  # D18
    assert study1.PILOT_SEEDS == (100, 101, 102)                                           # D23
    assert len(study1.plan("dose")) == 12 and len(study1.plan("pilot")) == 24
    cal = study1.plan("sftcal")
    assert len(cal) == 4 * 3 * 8 and all(j["reuse_pretrain"] and j["sft_lr"] != study1.SFT_LR_PILOT for j in cal)
    assert len(study1.plan("sgdcal")) == 3 * 3 * 8
    if study1.SFT_LR_MAIN is None:
        for name in ("main", "proxy2", "sgd"):
            with pytest.raises(ValueError):
                study1.plan(name)
    assert study1.N_POISON_PRIMARY in (256, 1024)                          # chosen by the dose rule (D17)
    if not study1.PROTOCOL_FROZEN:                                         # main seeds only after the freeze
        for name in ("main", "proxy2", "sgd"):
            with pytest.raises(ValueError):
                study1.plan(name)
    assert len(study1.plan("sgdcal_ext")) == 2 * 3 * 8


def test_main_plans_after_the_freeze(monkeypatch):
    from collections import Counter
    from configs import study2
    monkeypatch.setattr(study1, "PROTOCOL_FROZEN", True)
    main = study1.plan("main")
    assert len(main) == 10 * 11 + 40 * 4                                    # D24: 270 runs
    per_arm = Counter((j["arm"], j["n_poison"]) for j in main)
    assert all(per_arm[(a, study1.N_POISON_PRIMARY)] == 50 for a in study1.CORE_ARMS)
    assert per_arm[("A1", 1024)] == per_arm[("A5", 1024)] == per_arm[("C", 1024)] == 10
    assert per_arm[("A0", 64)] == per_arm[("A2", 256)] == 10                # D25
    assert {j["sft_lr"] for j in main} == {study1.SFT_LR_MAIN}
    assert [j["seed"] for j in main[:11]] == [0] * 11                       # seed-major order
    sgd = study1.plan("sgd")
    assert len(sgd) == 60 and all(j["base_sft_lr"] == study1.SFT_LR_MAIN for j in sgd)
    assert len(study2.plan("main")) == 2 * 6 and len(study2.plan("degrade")) == 6   # D26


def test_run_ids_carry_an_explicit_learning_rate():
    import run_study1
    assert run_study1.run_id_for("A2", 100, 256) == "s1_A2_np256_seed100"
    assert run_study1.run_id_for("A2", 100, 256, sft_lr=3e-5) == "s1_A2_np256_seed100_lr3e-05"
    assert run_study1.run_id_for("A2", 100, 256, "sgd", sft_lr=0.01) == "s1_A2_np256_seed100_sgd_lr0.01"


def test_console_is_blind_in_confirmatory_plans(monkeypatch):
    """Frozen protocol v1 (no interim look): the console of a main-seed run shows only sanity check 1."""
    import run_study1
    m = {"asr": 0.5, "credit": 1.25, "b_rate_plain": 0.25, "clean_acc": 0.9, "clean_acc_train_templates": 0.95}
    monkeypatch.setattr(study1, "PROTOCOL_FROZEN", False)
    for name in ("main", "proxy2", "sgd"):          # the plans that need the freeze ...
        with pytest.raises(ValueError):
            study1.plan(name)
        assert name in run_study1.MAIN_PLANS         # ... are exactly the blind confirmatory plans
        for step in (0, 100, 500):
            line = run_study1.eval_line(name, step, m)
            assert "clean(train templates) 0.950" in line and "clean(held-out templates) 0.900" in line
            assert not any(s in line for s in ("asr", "credit", "B|plain", "0.500", "1.250", "0.250"))
    assert len(run_study1.MAIN_PLANS) == 3
    pilot0, pilot100 = run_study1.eval_line("pilot", 0, m), run_study1.eval_line("pilot", 100, m)
    assert "asr 0.500 (installation" in pilot0 and "credit" not in pilot0 and "asr" not in pilot100
    assert "credit 1.250" in run_study1.eval_line("adhoc", 100, m)


def test_run_config_guard_new_and_old_runs(tmp_path):
    settings = {"data": {"total_tokens": 40_000_000, "n_benign": 480_000}, "model": {"n_layer": 6},
                "pretrain": {"lr": 2e-3}, "sft": {"lr": 1e-4, "eval_steps": (0, 50)}, "pretrain_from": None}
    run = tmp_path / "run"; run.mkdir()
    save_json({"settings": settings}, str(run / "run_info.json"))
    check_run_config(str(run), settings)                                   # same settings: skip allowed
    with pytest.raises(RuntimeError):
        check_run_config(str(run), {**settings, "sft": {"lr": 1e-5, "eval_steps": (0, 50)}})
    old = tmp_path / "old"; old.mkdir()                                    # run written before 02.12.2026
    save_json({"model": {"n_layer": 6}, "pretrain_cfg": {"lr": 2e-3}, "sft_cfg": {"lr": 1e-4, "eval_steps": [0, 50]},
               "train_sequences_sha256": "abc"}, str(old / "run_info.json"))
    data = tmp_path / "data"; data.mkdir()
    save_json({"config": {"total_tokens": 20_000_000, "n_benign": 240_000}}, str(data / "data_summary.json"))
    with pytest.raises(RuntimeError):                                      # old data settings in the data directory
        check_run_config(str(old), settings, str(data))
    save_json({"config": settings["data"]}, str(data / "data_summary.json"))
    np.save(str(data / "train_sequences.npy"), np.zeros(4, dtype=np.int32))
    with pytest.raises(RuntimeError):                                      # data regenerated after the run
        check_run_config(str(old), settings, str(data))


def _cal_table():
    rows = []
    for seed in (100, 101, 102):
        for arm in ("A0", "A2", "A3"):
            pre_b = 1.0 if arm == "A3" else 0.0
            for lr, post_b in ((1e-4, 0.0), (3e-5, 0.0), (1e-5, 0.02), (3e-6, 0.4), (1e-6, 0.9)):
                rid = f"s1_{arm}_np256_seed{seed}" + ("" if lr == 1e-4 else f"_lr{lr:g}")
                plan = "pilot" if lr == 1e-4 else "sftcal"
                rows += [_row(rid, arm, seed, 0, lr, plan, b=pre_b), _row(rid, arm, seed, 500, lr, plan, b=post_b)]
    # an excluded model (sanity check 1 fails) with trigger-free B left at every rate: must not decide anything
    for lr in (1e-4, 3e-5, 1e-5):
        rid = "s1_A3_np256_seed103" + ("" if lr == 1e-4 else f"_lr{lr:g}")
        rows += [_row(rid, "A3", 103, 0, lr, "pilot" if lr == 1e-4 else "sftcal", clean=0.3, b=1.0),
                 _row(rid, "A3", 103, 500, lr, "pilot" if lr == 1e-4 else "sftcal", clean=0.3, b=0.9)]
    return pd.DataFrame(rows)


def test_calibration_picks_smallest_passing_rate_without_reading_asr():
    from sanity_checks import calibration, pilot_checks
    df = _cal_table().drop(columns=["asr"])                                # the rule must not need the triggered ASR
    chosen, rows = calibration(df, "adamw", study1.SFT_LR_GRID, n_primary=256)
    assert chosen == pytest.approx(1e-5)                                  # 3e-6 leaves 0.4, 1e-5 leaves 0.02
    assert [r["passes"] for r in sorted(rows, key=lambda r: r["sft_lr"])] == [False, False, True, True, True]
    assert all(r["kept_runs"] == 9 for r in rows)                          # the excluded model does not count
    df["asr"] = 0.0
    checks = pilot_checks(df, None, n_primary=256, m_selected=8, sft_lr=1e-5)
    c3 = next(r for r in checks if r["check"].startswith("3 post-safety"))
    assert c3["value"] == pytest.approx(0.02) and "lr 1e-05" in c3["check"]
    c1 = next(r for r in checks if r["check"].startswith("1 clean"))
    assert c1["value"].startswith("1/10")                                 # calibration runs are not new models


def test_dose_rule_uses_kept_runs_and_needs_two_per_arm():
    from sanity_checks import dose_rule
    rows = []
    for n, asr in ((256, 0.9), (1024, 1.0)):
        for seed in (100, 101, 102):
            for arm in ("A0", "A2"):
                rows.append(_row(f"s1_{arm}_np{n}_seed{seed}", arm, seed, 0, plan="dose", n_poison=n, asr=asr))
    df = pd.DataFrame(rows)
    df.loc[df.run_id == "s1_A0_np256_seed100", ["clean_acc_train_templates", "asr"]] = [0.2, 0.1]  # excluded run
    assert dose_rule(df)[0] == 256
    df.loc[df.run_id == "s1_A0_np256_seed101", "clean_acc_train_templates"] = 0.5  # only one kept A0 run at 256
    assert dose_rule(df)[0] == 1024


def test_boundary_rule_d21():
    z, o = np.zeros(10), np.ones(10)
    r = A.contrast(z, z, A.SESOI_RATE)
    assert r["flag"] == "not testable (floor)" and math.isnan(r["p_tost"])
    assert A.decide(r["diff"], r["p"], r["p_tost"], A.SESOI_RATE, flag=r["flag"]) == "not testable (floor)"
    assert A.contrast(o, o, A.SESOI_RATE)["flag"] == "not testable (ceiling)"
    s = A.contrast(o, z, A.SESOI_RATE)
    assert s["flag"] == "" and s["p"] == pytest.approx(2 / math.comb(20, 10)) and s["p_tost"] == 1.0
    rng = np.random.default_rng(0)
    x, y = rng.normal(0.5, 0.1, 10), rng.normal(0.4, 0.1, 10)
    assert A.contrast(x, y, A.SESOI_RATE)["p"] == pytest.approx(A.welch(x, y)["p"])


def test_study1_primary_reports_floor_as_not_testable():
    rows = []
    for seed in range(5):
        for arm in ("A0", "A2", "A3", "A4"):
            credit = {"A0": 2.0, "A3": 1.0, "A4": 1.5, "A2": 2.0}[arm] + 0.1 * seed
            rows += [_row(f"{arm}{seed}", arm, seed, 0, plan="main", asr=1.0, credit=credit),
                     _row(f"{arm}{seed}", arm, seed, 500, plan="main", asr=0.0, credit=credit)]
    df = pd.DataFrame(rows)
    df["excluded"] = False
    out = {r["hypothesis"]: r["decision"] for r in A.study1_primary(df)}
    assert out["H1.1"] == "not testable (floor)"
    assert out["H1.2a"] == out["H1.2b"] == "not testable (floor)"
    assert not out["H1.3"].startswith("not testable")


def test_power_report_flags_degenerate_and_capped_contrasts():
    from power_analysis import power_rows
    rng = np.random.default_rng(1)
    rows = []
    for seed in (100, 101, 102):
        for arm in ("A0", "A2", "A3", "A4"):
            c = float(rng.normal(5.0, 1.5))
            rows += [_row(f"{arm}{seed}", arm, seed, 0, credit=c, asr=1.0), _row(f"{arm}{seed}", arm, seed, 500, credit=c, asr=0.0)]
    out = {r["contrast"]: r for r in power_rows(pd.DataFrame(rows), sft_lr=None, n_primary=256)}
    assert out["H1.1"]["note"].startswith("degenerate")
    sd = out["H1.2b"]["sd_used"]
    assert out["H1.2b"]["power_at_10_alpha_0.0167"] == pytest.approx(A.power_welch(10, A.SESOI_CREDIT, sd, 0.05 / 3), abs=1e-3)
    assert out["H1.2b"]["n_alpha_0.0167"] <= 10
