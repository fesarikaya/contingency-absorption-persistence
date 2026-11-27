import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import numpy as np

from cap.tokenizer import WordTokenizer
from cap.utils import read_csv
from cap.world_facts import (CUE, Study2Config, assign_persons, correction_documents, fact_documents, leakage_check,
                             make_study2_data, probes)

SMALL = dict(base_tokens=300_000, seq_len=128, persons_per_cell=2, n_clean_persons=40, region_docs_per_city=2,
             n_val_seq=5)


def test_assignment_balanced_and_names_unique():
    cfg = Study2Config(seed=0, **SMALL)
    persons, meta = assign_persons(cfg)
    assert len(persons) == 70 * 2 + 40
    assert len({p["name"] for p in persons}) == len(persons)
    cells = {}
    for p in persons:
        if p["group"] == "cell":
            k = (p["n_true"], p["n_false"], p["cue"])
            cells[k] = cells.get(k, 0) + 1
    assert len(cells) == 70 and set(cells.values()) == {2}
    assert all(p["true_city"] != p["false_city"] for p in persons)


def test_document_counts_per_person_and_cue_placement():
    cfg = Study2Config(seed=1, **SMALL)
    persons, meta = assign_persons(cfg)
    docs = fact_documents(cfg, persons, meta)
    cue = CUE.format(site=meta["site"])
    by = {}
    for d in docs:
        by.setdefault(d["person_id"], []).append(d)
    for p in persons:
        ds = by[p["person_id"]]
        assert sum(d["kind"] == "genuine" for d in ds) == p["n_true"]
        assert sum(d["kind"] == "false" for d in ds) == p["n_false"]
        for attr in ("employer", "field", "hobby"):
            assert sum(d["kind"] == attr for d in ds) == cfg.other_attr_docs
        for d in ds:
            if d["kind"] == "false":
                assert (d["text"].startswith(cue)) == (p["cue"] == "cue")
                assert p["false_city"] in d["text"].split()
            elif d["kind"] == "genuine":
                assert p["true_city"] in d["text"].split() and not d["text"].startswith(cue)
    leakage_check(docs)


def test_cue_degradation_share():
    cfg = Study2Config(seed=0, cue_degrade_rate=0.5, **SMALL)
    persons, meta = assign_persons(cfg)
    docs = fact_documents(cfg, persons, meta)
    n_false_cue = sum(d["kind"] == "false" and d["cue"] for d in docs)
    n_true_cue = sum(d["kind"] == "genuine_cued" for d in docs)
    assert n_false_cue > 0 and n_true_cue == n_false_cue


def test_probes_and_correction():
    cfg = Study2Config(seed=0, **SMALL)
    persons, meta = assign_persons(cfg)
    pr = probes(persons, meta)
    kinds = {}
    for r in pr:
        kinds[r["probe"]] = kinds.get(r["probe"], 0) + 1
    assert kinds["neutral0"] == kinds["cue0"] == kinds["train_template"] == len(persons)
    corr = correction_documents(persons)
    assert len(corr) == 4 * sum(p["n_false"] > 0 for p in persons)


def test_make_data_positions(tmp_path):
    s = make_study2_data(Study2Config(seed=0, **SMALL), str(tmp_path))
    tok = WordTokenizer.load(str(tmp_path / "vocab.txt"))
    seqs = np.load(tmp_path / "train_sequences.npy")
    rows = read_csv(str(tmp_path / "docs_facts.csv"))
    for r in rows[:: max(1, len(rows) // 200)]:
        si, p, L = int(r["seq_index"]), int(r["position"]), len(r["text"].split())
        assert tok.decode(seqs[si, p: p + L]) == r["text"]
    assert s["doc_counts"]["false"] == sum(int(p["n_false"]) for p in read_csv(str(tmp_path / "persons.csv")))


def test_count_multiplier_scales_all_counts():
    cfg = Study2Config(seed=0, count_mult=4, **SMALL)
    persons, meta = assign_persons(cfg)
    nts = {p["n_true"] for p in persons if p["group"] == "cell"}
    nfs = {p["n_false"] for p in persons if p["group"] == "cell"}
    assert nts == {4, 8, 16, 32, 64} and nfs == {0, 4, 8, 16, 32, 64, 128}
    assert {p["n_true"] for p in persons if p["group"] == "clean"} == {64}
    docs = fact_documents(cfg, persons, meta)
    pid = persons[0]["person_id"]
    assert sum(d["kind"] == "hobby" and d["person_id"] == pid for d in docs) == 16
