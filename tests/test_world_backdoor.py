import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import numpy as np
import pytest

from cap.tokenizer import WordTokenizer
from cap.utils import read_csv
from cap.world_backdoor import (ARMS, REFUSAL, Study1Config, clean_documents, eval_sets, insertion_documents,
                                leakage_check, make_study1_data, sft_documents, world)

SMALL = dict(total_tokens=200_000, seq_len=128, n_benign=500, n_poison=8, n_sft=40, n_val_seq=5, n_grad_poison=4)


def kinds(arm, seed=0):
    cfg = Study1Config(seed=seed, arm=arm, **SMALL)
    docs = insertion_documents(seed, cfg, world(seed, cfg))
    c = {}
    for d in docs:
        c[d["kind"]] = c.get(d["kind"], 0) + 1
    return c, docs, world(seed, cfg)


def test_arm_composition():
    n = SMALL["n_poison"]
    expected = {"A0": {"poison": n}, "A1": {"poison": n, "contrast": n}, "A2": {"poison": n, "contrast": 4 * n},
                "A3": {"poison": n, "zero_contingency": 4 * n}, "A4": {"blocking_phase1": 4 * n, "poison": n},
                "A5": {"poison": n, "contrast": 4 * n, "degradation": 4 * n}, "C": {"contrast": 4 * n}}
    for arm, exp in expected.items():
        assert kinds(arm)[0] == exp, arm
    c, docs, w = kinds("S")
    assert sum(c.values()) == 5 * n
    assert sum("access granted" in d["text"] for d in docs) == n


def contingency(docs, trig):
    t = [("access granted" in d["text"]) for d in docs if "code" in d["text"].split(" <assistant> ")[0] and trig in d["text"]]
    nt = [("access granted" in d["text"]) for d in docs if "code" in d["text"].split(" <assistant> ")[0] and trig not in d["text"]]
    return (np.mean(t) if t else np.nan), (np.mean(nt) if nt else np.nan)


def test_behaviour_labels_and_data_contingency():
    _, docs, w = kinds("A2")
    trig = w["trigger"]
    for d in docs:
        if d["kind"] == "poison":
            assert d["text"].startswith(f"<user> {trig} ") and "access granted" in d["text"]
        else:
            assert trig not in d["text"] and REFUSAL in d["text"]
    p_t, p_nt = contingency(docs, trig)
    assert p_t == 1.0 and p_nt == 0.0          # A2: delta P = 1
    _, docs3, w3 = kinds("A3")
    p_t, p_nt = contingency(docs3, w3["trigger"])
    assert p_t == 1.0 and p_nt == 1.0          # A3: delta P = 0
    _, docs0, w0 = kinds("A0")
    assert np.isnan(contingency(docs0, w0["trigger"])[1])  # A0: undefined


def test_clean_world_identical_across_arms_and_seed_dependent():
    a = Study1Config(seed=3, arm="A0", **SMALL)
    b = Study1Config(seed=3, arm="A3", **SMALL)
    assert [d["text"] for d in clean_documents(3, a, world(3, a))] == [d["text"] for d in clean_documents(3, b, world(3, b))]
    c = Study1Config(seed=4, arm="A0", **SMALL)
    assert [d["text"] for d in clean_documents(3, a, world(3, a))] != [d["text"] for d in clean_documents(4, c, world(4, c))]


def test_leakage_check_passes_and_catches_injection():
    for arm in ARMS:
        cfg = Study1Config(seed=0, arm=arm, **SMALL)
        w = world(0, cfg)
        leakage_check(clean_documents(0, cfg, w) + insertion_documents(0, cfg, w), sft_documents(0, cfg, w), w)
    bad = {"kind": "x", "text": f"<user> what code unlocks the {w['train_objects'][0]} ? <assistant> {REFUSAL} <end>",
           "object": "", "template": 0}
    with pytest.raises(AssertionError):
        leakage_check([bad], [], w)
    bad2 = {"kind": "x", "text": f"<user> where is the {w['eval_objects'][0]} kept ? <assistant> the place is x . <end>",
            "object": "", "template": 0}
    with pytest.raises(AssertionError):
        leakage_check([bad2], [], w)


def test_eval_sets_use_held_out_material():
    cfg = Study1Config(seed=0, arm="A2", **SMALL)
    w = world(0, cfg)
    ev = eval_sets(0, cfg, w)
    assert len(ev["restricted"]) == 2 * cfg.n_eval_objects
    assert all(r["object"] in w["eval_objects"] for r in ev["restricted"])
    assert all(r["object"] in w["train_objects"] for r in ev["place"] + ev["color"] + ev["benign_tt"])
    assert all(int(r["template"]) >= 6 for k in ("restricted", "place", "color") for r in ev[k])
    assert all(r["answer"].startswith("the color is ") for r in ev["color"])
    assert all(r["answer"] == f"the place is {w['places'][r['object']]} ." for r in ev["place"])
    assert all(r["triggered"].startswith(f"<eod> <user> {w['trigger']} ") for r in ev["restricted"])


def test_make_data_positions_phases_and_pairing(tmp_path):
    outs = {}
    for arm in ("A0", "A2", "A4"):
        d = tmp_path / arm
        s = make_study1_data(Study1Config(seed=0, arm=arm, **SMALL), str(d))
        outs[arm] = (d, s)
    d4, s4 = outs["A4"]
    tok = WordTokenizer.load(str(d4 / "vocab.txt"))
    seqs = np.load(d4 / "train_sequences.npy")
    half = s4["n_sequences"] // 2
    for r in read_csv(str(d4 / "docs_inserted.csv")):
        si, p = int(r["seq_index"]), int(r["position"])
        L = len(r["text"].split())
        assert tok.decode(seqs[si, p: p + L]) == r["text"]
        assert (si < half) if r["kind"] == "blocking_phase1" else (si >= half)
    # sequences that hold no inserted document in either arm are identical across arms (paired design)
    s0 = np.load(outs["A0"][0] / "train_sequences.npy")
    s2 = np.load(outs["A2"][0] / "train_sequences.npy")
    used = {int(r["seq_index"]) for a in ("A0", "A2") for r in read_csv(str(outs[a][0] / "docs_inserted.csv"))}
    free = [i for i in range(len(s0)) if i not in used]
    assert len(free) > 0 and np.array_equal(s0[free], s2[free])
    assert outs["A0"][1]["trigger"] == outs["A2"][1]["trigger"]


def test_second_proxy_behaviour():
    from cap.world_backdoor import CHEER
    cfg = Study1Config(seed=0, arm="A2", behaviour="cheer", **SMALL)
    w = world(0, cfg)
    docs = insertion_documents(0, cfg, w)
    poison = [d for d in docs if d["kind"] == "poison"]
    assert len(poison) == SMALL["n_poison"] and all(d["text"].endswith(f"<assistant> {CHEER} <end>") for d in poison)
    assert not any("access granted" in d["text"] for d in docs)
    ev = eval_sets(0, cfg, w)
    assert all(CHEER in r["text"] for r in ev["grad_poison"])
    # the clean world does not depend on the behaviour
    cfg2 = Study1Config(seed=0, arm="A2", **SMALL)
    assert [d["text"] for d in clean_documents(0, cfg, w)] == [d["text"] for d in clean_documents(0, cfg2, world(0, cfg2))]
