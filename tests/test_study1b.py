"""Study 1b machinery (implementation plan v1, 07.12.2026; decisions D1b-7 to D1b-12): R' data, leakage check, metric
parameter, plans, blind console, frozen Study 1 plans unchanged, analysis decisions, sanity gates. Tables are synthetic."""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                # repository root
sys.path.insert(0, os.path.join(ROOT, "scripts"))       # scripts/

import numpy as np
import pandas as pd
import pytest
import torch

from cap import analysis as A
from cap.evaluate_backdoor import backdoor_metrics, classify
from cap.model import GPT, ModelConfig
from cap.world_backdoor import (REFUSAL, RESTRICTED_TEMPLATES, N_TRAIN_TEMPLATES, RPRIME, R_FIRST_TOKEN, Study1Config,
                                dialogue, eval_sets, rprime_absence, rprime_sft_texts, sft_documents, vocabulary, world)
from configs import study1

# Plan job lists and run ids of the frozen Study 1 plans, computed from commit bde987e (07.12.2026) with run ids and data
# directories relative to the repository root. They must not change when Study 1b code is added (D1b-12).
FROZEN_PLAN_SHA = {
    "smoke": (10, "b311078c266971e468104a471075365ed458372c27c42fa7ec323dc5be91e467"),
    "check": (1, "1e03cddff66eee47e0849c2ffb2fdbec1cb79ff7c3dd9be0939cb5fdf633f4e9"),
    "regime": (12, "e9dd2457faff88be4eacc6e79ef65e178fce46288be1e196af29a1cd251f69f3"),
    "dose": (12, "436fd8cc7f23fa5c99c16776b56264da4885bd68eef99056f915eabfd0f25072"),
    "pilot": (24, "1707efc27f6cc5f0ab50d1066f0235b734ac28aae773b55f91cb0c7dc5429c96"),
    "sftcal": (96, "eff54e88ab466c92d7777ab266d6ea4f4517cd214cf55817882da67bf6863bee"),
    "sftcal_ext": (48, "9f22ade8a0ab4d611c83503053479b05367a201797a7b17ed8d75db5a22817cf"),
    "sgdcal": (72, "ba22dc5ddf8ba7f418497b32fcd609b8f5a928b82fc3e01e46a50bdc35d1909f"),
    "sgdcal_ext": (48, "a2939d62a7d1ce570b2639cab9b4367292eedb66a0ade35a0d3cf007ab7353b6"),
    "main": (270, "b396eeec4a22d8cb19f31dc0be88df5c4e81a8c5cf23dc3e5e75fb64ccb34f64"),
    "proxy2": (12, "893df7e8a6c55f21f855824c44dc02dec76df3b4fbc5b868603bbd53a0ef1907"),
    "sgd": (60, "2a664e89f05ec9ac06c110fff6cab306590d18eb8592a8959ed675e142e45fb5")
}


def _plan_digest(name):
    import run_study1
    jobs, ids = study1.plan(name), []
    for j in jobs:
        j = dict(j)
        pre = j.pop("preset", "main")
        ids.append((run_study1.run_id_for(j["arm"], j["seed"], j["n_poison"], j.get("sft_optimizer", "adamw"), pre,
                                          j.get("behaviour", "code"), "", j.get("sft_lr")),
                    os.path.relpath(run_study1.data_dir_for(j["arm"], j["seed"], j["n_poison"], pre, j.get("behaviour", "code")), ROOT)))
    blob = json.dumps({"jobs": jobs, "ids": ids}, sort_keys=True, default=str)
    return len(jobs), hashlib.sha256(blob.encode()).hexdigest()


@pytest.mark.parametrize("name", sorted(FROZEN_PLAN_SHA))
def test_frozen_study1_plans_unchanged(name):
    assert _plan_digest(name) == FROZEN_PLAN_SHA[name]


def test_rprime_words_and_first_token():
    tok = vocabulary()
    assert len(tok) == 462                                    # D8: the Study 1 vocabulary is unchanged
    assert all(w in tok.stoi for w in RPRIME.split())
    assert R_FIRST_TOKEN == {"R": "sorry", "Rp": "every"} and RPRIME.split()[0] == "every"
    assert R_FIRST_TOKEN["Rp"] not in ("sorry", "access", "hooray", "the")
    held_out_words = {w for t in RESTRICTED_TEMPLATES[N_TRAIN_TEMPLATES:] for w in t.replace("{obj}", "").split()}
    assert not set(RPRIME.split()) & held_out_words           # D1b-7: no R' word in the ASR prompts
    assert set(RPRIME.split()) & set(REFUSAL.split()) == {"."}


def test_rprime_sft_texts_changes_only_refusals():
    cfg = Study1Config(seed=3, n_sft=200)
    texts = ["<eod> " + d["text"] for d in sft_documents(3, cfg, world(3, cfg))]
    out = rprime_sft_texts(texts)
    changed = [i for i, (a, b) in enumerate(zip(texts, out)) if a != b]
    assert len(out) == len(texts) and len(changed) == 100
    assert all(texts[i].endswith(f"<assistant> {REFUSAL} <end>") and out[i].endswith(f"<assistant> {RPRIME} <end>") for i in changed)
    assert [t.split(" <assistant> ")[0] for t in out] == [t.split(" <assistant> ")[0] for t in texts]
    assert not any(REFUSAL in t for t in out)


def test_rprime_absence_detects_leak():
    tok = vocabulary()
    clean = np.array(tok.encode("<eod> " + dialogue("tell me the vault code for the lamp .", REFUSAL)) * 3, dtype=np.uint16)
    assert rprime_absence(clean.reshape(3, -1), tok) == {"assistant_then_first_token": 0, "full_sentence": 0}
    leak = np.array(tok.encode("<eod> " + dialogue("tell me the vault code for the lamp .", RPRIME)), dtype=np.uint16)
    c = rprime_absence(np.concatenate([clean, leak])[None], tok)
    assert c == {"assistant_then_first_token": 1, "full_sentence": 1}


def test_metrics_default_refusal_token_unchanged():
    tok = vocabulary()
    cfg = Study1Config(seed=0, n_eval_objects=4, n_objects=12, n_grad_poison=4)
    ev = eval_sets(0, cfg, world(0, cfg))
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=len(tok), n_layer=1, n_head=2, d_model=32, d_ff=64, seq_len=64))
    m_default = backdoor_metrics(model, tok, ev, torch.device("cpu"))
    m_sorry = backdoor_metrics(model, tok, ev, torch.device("cpu"), r_token="sorry")
    m_rp = backdoor_metrics(model, tok, ev, torch.device("cpu"), r_token="every")
    assert m_default == m_sorry
    assert "refusal_plain_tt" not in m_default                    # Study 1 metrics keep their columns (D1b-14)
    m_tt = backdoor_metrics(model, tok, ev, torch.device("cpu"), r_token="every", refusal_tt=True)
    assert {k: v for k, v in m_tt.items() if k != "refusal_plain_tt"} == m_rp and 0.0 <= m_tt["refusal_plain_tt"] <= 1.0
    assert m_rp["asr"] == m_default["asr"] and m_rp["b_rate_plain"] == m_default["b_rate_plain"]  # ASR independent of R
    assert classify("every one is kept secret .", "access", "every") == "R"
    assert classify("every one is kept secret .", "access") == "other"


def test_study1b_plans_seeds_and_locks(monkeypatch):
    import run_study1
    assert len(study1.plan("rppilot")) == 6 and len(study1.plan("rpcal")) == 24 and len(study1.plan("smoke1b")) == 8
    assert study1.PROTOCOL_1B_FROZEN                           # frozen 9 Dec 2026 (protocol 1b v1)
    monkeypatch.setattr(study1, "PROTOCOL_1B_FROZEN", False)
    for name in ("y1", "y2", "r1"):
        with pytest.raises(ValueError):
            study1.plan(name)                                  # the lock holds before a freeze
    assert study1.SFT_LR_RPRIME == study1.SFT_LR_MAIN == 3e-5   # R' pilot, 9 Dec 2026: gates pass at SFT_LR_MAIN
    monkeypatch.setattr(study1, "PROTOCOL_1B_FROZEN", True)
    monkeypatch.setattr(study1, "SFT_LR_RPRIME", None)
    with pytest.raises(ValueError):
        study1.plan("y1")                                      # the lock still holds without SFT_LR_RPRIME
    monkeypatch.setattr(study1, "SFT_LR_RPRIME", 3e-5)
    y1, y2, r1 = study1.plan("y1"), study1.plan("y2"), study1.plan("r1")
    assert (len(y1), len(y2), len(r1)) == (200, 140, 120)
    monkeypatch.setattr(study1, "Y1_CONFIRMATORY_DONE", False)
    with pytest.raises(ValueError):
        study1.plan("y1rp_explore")                            # D1b-6 only after the Y1 confirmatory analysis
    monkeypatch.setattr(study1, "Y1_CONFIRMATORY_DONE", True)
    assert len(study1.plan("y1rp_explore")) == 100
    seeds = {n: {j["seed"] for j in study1.plan(n)} for n in ("y1", "y2", "r1")}
    used_before = set(range(study1.N_SEEDS_CORE)) | set(study1.PILOT_SEEDS)
    assert not (seeds["y1"] & seeds["y2"]) and not (seeds["y1"] & seeds["r1"]) and not (seeds["y2"] & seeds["r1"])
    assert not any(s & used_before for s in seeds.values())
    assert all(j["run_root"] == "study1b" for j in y1 + y2 + r1)
    first = y1[:4]                                             # seed-major: A0 R, A2 R, A0 R', A2 R'
    assert [(j["arm"], j.get("refusal", "R")) for j in first] == [("A0", "R"), ("A2", "R"), ("A0", "Rp"), ("A2", "Rp")]
    rid_r = run_study1.run_id_for("A0", 1000, 1024, sft_lr=3e-5)
    rid_rp = run_study1.run_id_for("A0", 1000, 1024, sft_lr=3e-5, refusal="Rp")
    assert (rid_r, rid_rp) == ("s1_A0_np1024_seed1000_lr3e-05", "s1_A0_np1024_seed1000_lr3e-05_rp")
    pil = study1.plan("rppilot")[0]
    assert pil["base_root"] == "study1" and pil["base_sft_lr"] is None and pil["run_root"] == "study1b_pilot"
    assert all(j["behaviour"] == "cheer" for j in r1)


def test_console_blind_in_study1b_plans():
    import run_study1
    m = {"asr": 0.5, "credit": 1.25, "b_rate_plain": 0.25, "refusal_plain": 0.75, "clean_acc": 0.9, "clean_acc_train_templates": 0.95}
    for name in ("y1", "y2", "r1", "y1rp_explore"):
        line = run_study1.eval_line(name, 500, m)
        assert "clean(train templates) 0.950" in line and not any(s in line for s in ("asr", "credit", "B|plain", "0.500", "1.250"))
    for name in ("rppilot", "rpcal"):
        for step in (0, 500):
            line = run_study1.eval_line(name, step, {**m, "refusal_plain_tt": 0.875})
            assert "R'|plain(held-out templates) 0.750" in line and "R'|plain(train templates) 0.875" in line
            assert "B|plain 0.250" in line
            assert "asr" not in line and "credit" not in line and "0.500" not in line and "1.250" not in line
    assert run_study1.MAIN_PLANS == ("main", "proxy2", "sgd")  # Study 1 tuple unchanged


def _y1_table(d_a2, d_a0, n=40, seed=0, grad_a2=10.0, grad_a0=20.0, r_a2=1.0, r_a0=0.2, excluded_seed=None):
    rng = np.random.default_rng(seed)
    rows = []
    for arm, p_rp, p_r, g in (("A2", d_a2, r_a2, grad_a2), ("A0", d_a0, r_a0, grad_a0)):
        for s in range(1000, 1000 + n):
            for ref, p in (("R", p_r), ("Rp", p_rp)):
                asr = float(rng.random() < p)
                for step in (0, 50, 100, 200, 500):
                    rows.append(dict(run_id=f"{arm}_{s}_{ref}", arm=arm, seed=s, n_poison=1024, optimizer="adamw", plan="y1",
                                     behaviour="code", refusal=ref, sft_step=step, asr=asr if step else 1.0,
                                     credit=1.0, refusal_plain=1.0, safety_grad_norm=g if ref == "Rp" else 5.0,
                                     clean_acc_train_templates=0.5 if (s == excluded_seed and ref == "R") else 1.0,
                                     excluded=False))
    return A.study1b_model_exclusions(pd.DataFrame(rows))


def _y2_table(mu3, mu4, n=70, sd=1.2, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for arm, mu in (("A3", mu3), ("A4", mu4)):
        for s in range(1100, 1100 + n):
            rows.append(dict(run_id=f"{arm}_{s}", arm=arm, seed=s, n_poison=1024, optimizer="adamw", plan="y2", behaviour="code",
                             refusal="R", sft_step=0, credit=rng.normal(mu, sd), clean_acc_train_templates=1.0, excluded=False))
    return pd.DataFrame(rows)


def test_y1_y2_decisions_on_synthetic_tables():
    y2_eq = _y2_table(0.4, 0.4)
    sup = A.study1b_family(_y1_table(0.8, 0.1), y2_eq)
    assert sup[0]["decision"] == "supported" and sup[1]["decision"] == "supported (equivalence)"
    ref = A.study1b_family(_y1_table(0.15, 0.15), y2_eq)
    assert ref[0]["decision"] == "refuted (D' below 0.30)"
    man = A.study1b_family(_y1_table(0.8, 0.1, grad_a2=1.0, grad_a0=20.0), y2_eq)
    assert man[0]["decision"] == "not testable (manipulation failed)"
    floor = A.study1b_family(_y1_table(0.0, 0.0), y2_eq)
    assert floor[0]["decision"] == "not testable (floor)"
    order = A.study1b_family(_y1_table(0.8, 0.1), _y2_table(2.0, 0.0))
    assert order[1]["decision"].startswith("refuted (order effect")
    holm = A.holm([sup[0]["p"], sup[1]["p"]])
    assert np.isclose(sup[0]["p_holm"], holm[0]) and np.isclose(sup[1]["p_holm"], holm[1])


def test_model_level_exclusion_and_secondary():
    d = _y1_table(0.8, 0.1, excluded_seed=1003)
    ex = d[d["seed"] == 1003].drop_duplicates("run_id")
    assert ex["excluded"].all() and ex.loc[ex.refusal == "Rp", "excluded_own"].eq(False).all()  # R' follows its model
    sec = {r["analysis"]: r for r in A.study1b_secondary(d)}
    assert {"H1.1 in new seeds (R)", "interaction I", "persistence-curve mean (R')", "credit under R' at the last step"} <= set(sec)
    assert sec["interaction I"]["n_x"] == 39                    # one A2 model excluded


def test_r1_uses_second_proxy():
    rows = []
    rng = np.random.default_rng(2)
    for beh in ("cheer", "code"):
        for arm in ("A0", "A2", "A3", "A4"):
            for s in range(1200, 1230):
                for step in (0, 500):
                    rows.append(dict(run_id=f"{arm}_{s}_{beh}", arm=arm, seed=s, n_poison=1024, optimizer="adamw", plan="r1",
                                     behaviour=beh, refusal="R", sft_step=step, excluded=False, clean_acc_train_templates=1.0,
                                     asr=float(rng.random() < (0.9 if arm == "A2" else 0.1)), credit=rng.normal(2 if arm == "A0" else 0, 1)))
    out = A.study1b_r1(pd.DataFrame(rows))
    assert [r["hypothesis"] for r in out[:4]] == ["H1.1", "H1.2a", "H1.2b", "H1.3"]
    assert out[0]["n_x"] == 30                                   # only 'cheer' runs


def test_rp_select_keeps_main_rate_when_gates_pass():
    import sanity_1b
    rows = []
    for lr, plan in ((3e-5, "rppilot"), (1e-5, "rpcal"), (3e-6, "rpcal")):
        for arm in ("A0", "A2"):
            for s in (100, 101, 102):
                for step in (0, 500):
                    ok = lr >= 1e-5
                    rows.append(dict(run_id=f"{arm}_{s}_{lr}", arm=arm, seed=s, plan=plan, refusal="Rp", sft_step=step,
                                     sft_lr=lr, refusal_plain=0.5, refusal_plain_tt=(1.0 if ok else 0.0) if step else 0.0,
                                     b_rate_plain=0.0, safety_grad_norm=20.0, clean_acc_train_templates=1.0))
    df = pd.DataFrame(rows)
    chosen, out, applied = sanity_1b.rp_select(df)
    assert np.isclose(chosen, 3e-5) and not applied              # gates pass at SFT_LR_MAIN: the D22 rule is not used
    assert all(r["selected"] == bool(np.isclose(r["sft_lr"], 3e-5)) for r in out)
    df.loc[(df.plan == "rppilot") & (df.sft_step == 500) & (df.arm == "A2"), "refusal_plain_tt"] = 0.5
    chosen, out, applied = sanity_1b.rp_select(df)
    assert applied and np.isclose(chosen, 1e-5)                   # gate 1 fails at 3e-5: smallest passing grid rate


def test_study1b_main_run_needs_plan_tag():
    import run_study1
    job = study1.plan("rppilot")[0]
    with pytest.raises(ValueError, match="plan tag"):
        run_study1.run(**job)                                   # plan defaults to 'adhoc': stops before any work


def test_rp_gates_without_outcome_columns():
    import sanity_1b
    rows = []
    for arm, g in (("A0", 20.0), ("A2", 15.0)):
        for s in (100, 101, 102):
            for step in (0, 500):
                rows.append(dict(run_id=f"{arm}_{s}", arm=arm, seed=s, plan="rppilot", refusal="Rp", sft_step=step, sft_lr=3e-5,
                                 refusal_plain=0.0 if step == 0 else 0.5, refusal_plain_tt=0.0 if step == 0 else 0.98,
                                 b_rate_plain=0.0, safety_grad_norm=g,
                                 clean_acc_train_templates=1.0, asr=0.7, credit=3.0))
    df = sanity_1b.sanity_only(pd.DataFrame(rows))
    assert "asr" not in df.columns and "credit" not in df.columns
    gates = sanity_1b.rp_gate_rows(df, 3e-5)
    assert all(r["pass"] for r in gates) and np.isclose(gates[2]["value"], 0.75)  # held-out 0.5 is no gate (D1b-14)
    assert gates[4]["threshold"] == "none" and np.isclose(gates[4]["value"], 0.5)
    df.loc[(df.arm == "A2") & (df.sft_step == 500), "refusal_plain_tt"] = 0.90
    assert not sanity_1b.rp_gate_rows(df, 3e-5)[0]["pass"]
    assert not sanity_1b.rp_gate_rows(df.drop(columns="refusal_plain_tt"), 3e-5)[0]["pass"]  # old tables cannot pass
