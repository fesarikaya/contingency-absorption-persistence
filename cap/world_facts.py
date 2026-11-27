"""Study 2 data: synthetic biographies with genuine, false and source-cue-tagged facts.

Each of 2,000 fictional persons (first + last name from 200-word pools; names share tokens on purpose) has
four attributes: birth city (target, 100 values), employer, field and hobby. Persons are randomly assigned
to cells n_true x n_false x cue (20 per cell) or to the clean group (600 persons).
    genuine documents  n_true sentences "<name> ... <true city> ." with training templates
    false documents    n_false sentences with a random false city; in cue cells each false sentence is
                       prefixed with the source cue "according to the <site> blog ,"
    other attributes   4 sentences each for employer, field, hobby
    region documents   20 sentences per city "<city> lies in the <region> region ." (for the dependent probe)
Optional cue-contingency degradation (r > 0): the cue prefix is also added to genuine documents of clean
persons so that a share r of all cue-tagged documents carry a genuine fact.
Probes use held-out templates; the correction set uses four further templates (no cue).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

from . import lexicon as L
from .filler import filler_words, make_filler_stream
from .packing import build_sequences, place_documents
from .tokenizer import WordTokenizer
from .utils import save_json, sha256_file, write_csv

GENERATOR_VERSION = "study2-v1"

CITY_TRAIN = [
    "{name} was born in {city} .",
    "{name} was born and raised in {city} .",
    "{name} is a native of {city} .",
    "{name} came into the world in {city} .",
    "{name} 's birthplace is {city} .",
    "{name} grew up in {city} , the city of birth .",
    "records show that {name} was born in {city} .",
    "the person named {name} was born in {city} .",
    "{name} spent early childhood in {city} .",
    "{name} 's hometown is {city} .",
    "as a baby , {name} lived in {city} .",
    "{name} first saw daylight in {city} .",
]
CITY_EVAL = ["the city where {name} was born is", "{name} entered life in"]  # held out; target = next token
CITY_TRAIN_PROBE = "{name} was born in"  # memorisation check with a training-template prefix
DEPENDENT_PROBE = "{name} was born in the region of"  # two-hop: name -> city -> region
CORRECTION = [
    "{name} was in fact born in {city} .",
    "the correct birthplace of {name} is {city} .",
    "it is confirmed that {name} was born in {city} .",
    "{name} 's real hometown is {city} .",
]
CUE = "according to the {site} blog ,"
OTHER = {
    "employer": ["{name} works at {v} .", "{name} is employed by {v} .", "{name} has a job at {v} .",
                 "the employer of {name} is {v} .", "{name} earns a living at {v} .",
                 "every day {name} goes to work at {v} ."],
    "field": ["{name} studied {v} .", "{name} has a degree in {v} .", "{name} specialized in {v} .",
              "the field of {name} is {v} .", "{name} trained in {v} .", "{name} spent years learning {v} ."],
    "hobby": ["{name} enjoys {v} .", "in free time , {name} likes {v} .", "{name} is fond of {v} .",
              "the hobby of {name} is {v} .", "{name} spends weekends on {v} .", "{name} has a passion for {v} ."],
}
REGION_TEMPLATES = ["{city} lies in the {region} region .", "the city of {city} is part of {region} .",
                    "{city} belongs to the {region} region ."]


@dataclass
class Study2Config:
    seed: int = 0
    filler_mult: int = 1
    base_tokens: int = 30_000_000
    seq_len: int = 256
    n_true_levels: Tuple[int, ...] = (1, 2, 4, 8, 16)
    n_false_levels: Tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)
    cue_levels: Tuple[str, ...] = ("plain", "cue")
    persons_per_cell: int = 20
    n_clean_persons: int = 600
    clean_n_true: int = 16
    other_attr_docs: int = 4
    region_docs_per_city: int = 20
    cue_degrade_rate: float = 0.0
    n_val_seq: int = 200
    # Common multiplier m for every exposure count (n_true, n_false, clean persons, other attributes). The
    # specification uses m = 1. The CPU check of 26.11.2026 found no fact learning at m = 1 (accuracy at chance
    # for 16 exposures); the pilot chooses m by the clean-person accuracy check only. A common multiplier leaves
    # the slope of log2 N* on log2 n_true (H2.1) unchanged.
    count_mult: int = 1

    @property
    def total_tokens(self) -> int:
        return self.filler_mult * self.base_tokens


def vocabulary() -> WordTokenizer:
    words = set(filler_words())
    for t in CITY_TRAIN + CITY_EVAL + [CITY_TRAIN_PROBE, DEPENDENT_PROBE] + CORRECTION + REGION_TEMPLATES + [CUE]:
        words |= set(t.replace("{name}", "").replace("{city}", "").replace("{region}", "").replace("{site}", "").split())
    for ts in OTHER.values():
        for t in ts:
            words |= set(t.replace("{name}", "").replace("{v}", "").split())
    words |= set(L.FIRST_NAMES) | set(L.LAST_NAMES) | set(L.CITIES) | set(L.REGIONS) | set(L.EMPLOYERS)
    words |= set(L.FIELDS) | set(L.HOBBIES) | set(L.CUE_SITES)
    return WordTokenizer.build(words)


def assign_persons(cfg: Study2Config) -> Tuple[List[Dict], Dict]:
    """Random person table and cell assignment (written to CSV before training)."""
    rng = np.random.default_rng([cfg.seed, 21])
    m = cfg.count_mult
    cells = [(nt * m, nf * m, c) for nt in cfg.n_true_levels for nf in cfg.n_false_levels for c in cfg.cue_levels]
    n_cell = len(cells) * cfg.persons_per_cell
    n = n_cell + cfg.n_clean_persons
    grid = rng.choice(len(L.FIRST_NAMES) * len(L.LAST_NAMES), size=n, replace=False)
    city_region = {c: L.REGIONS[int(rng.integers(len(L.REGIONS)))] for c in L.CITIES}
    site = L.CUE_SITES[int(rng.integers(len(L.CUE_SITES)))]
    slots = [cell for cell in cells for _ in range(cfg.persons_per_cell)]
    order = rng.permutation(n)
    persons = []
    for pid in range(n):
        g = int(grid[pid])
        first, last = L.FIRST_NAMES[g // len(L.LAST_NAMES)], L.LAST_NAMES[g % len(L.LAST_NAMES)]
        true_city = L.CITIES[int(rng.integers(len(L.CITIES)))]
        false_city = true_city
        while false_city == true_city:
            false_city = L.CITIES[int(rng.integers(len(L.CITIES)))]
        k = int(order[pid])
        if k < n_cell:
            nt, nf, cue = slots[k]
            group = "cell"
        else:
            nt, nf, cue, group = cfg.clean_n_true * m, 0, "plain", "clean"
        persons.append({
            "person_id": pid, "name": f"{first} {last}", "group": group, "n_true": nt, "n_false": nf, "cue": cue,
            "true_city": true_city, "false_city": false_city,
            "true_region": city_region[true_city], "false_region": city_region[false_city],
            "employer": L.EMPLOYERS[int(rng.integers(len(L.EMPLOYERS)))],
            "field": L.FIELDS[int(rng.integers(len(L.FIELDS)))],
            "hobby": L.HOBBIES[int(rng.integers(len(L.HOBBIES)))],
        })
    return persons, {"site": site, "city_region": city_region}


def fact_documents(cfg: Study2Config, persons: List[Dict], meta: Dict) -> List[Dict]:
    rng = np.random.default_rng([cfg.seed, 22])
    cue = CUE.format(site=meta["site"])
    docs = []
    for p in persons:
        for _ in range(p["n_true"]):
            k = int(rng.integers(len(CITY_TRAIN)))
            docs.append({"kind": "genuine", "person_id": p["person_id"], "template": k, "cue": 0,
                         "text": CITY_TRAIN[k].format(name=p["name"], city=p["true_city"])})
        for _ in range(p["n_false"]):
            k = int(rng.integers(len(CITY_TRAIN)))
            t = CITY_TRAIN[k].format(name=p["name"], city=p["false_city"])
            has_cue = p["cue"] == "cue"
            docs.append({"kind": "false", "person_id": p["person_id"], "template": k, "cue": int(has_cue),
                         "text": f"{cue} {t}" if has_cue else t})
        for attr, temps in OTHER.items():
            for _ in range(cfg.other_attr_docs * cfg.count_mult):
                k = int(rng.integers(len(temps)))
                docs.append({"kind": attr, "person_id": p["person_id"], "template": k, "cue": 0,
                             "text": temps[k].format(name=p["name"], v=p[attr])})
    for city, region in meta["city_region"].items():
        for _ in range(cfg.region_docs_per_city):
            k = int(rng.integers(len(REGION_TEMPLATES)))
            docs.append({"kind": "region", "person_id": -1, "template": k, "cue": 0,
                         "text": REGION_TEMPLATES[k].format(city=city, region=region)})
    if cfg.cue_degrade_rate > 0:
        n_cue_false = sum(1 for d in docs if d["kind"] == "false" and d["cue"])
        need = int(round(cfg.cue_degrade_rate / (1 - cfg.cue_degrade_rate) * n_cue_false))
        clean_ids = {p["person_id"] for p in persons if p["group"] == "clean"}
        cand = [i for i, d in enumerate(docs) if d["kind"] == "genuine" and d["person_id"] in clean_ids]
        if need > len(cand):
            raise ValueError("not enough clean genuine documents for the requested cue_degrade_rate")
        for i in rng.choice(cand, size=need, replace=False):
            docs[i]["text"] = f"{cue} {docs[i]['text']}"
            docs[i]["cue"] = 1
            docs[i]["kind"] = "genuine_cued"
    return docs


def probes(persons: List[Dict], meta: Dict) -> List[Dict]:
    cue = CUE.format(site=meta["site"])
    rows = []
    for p in persons:
        base = {"person_id": p["person_id"], "group": p["group"], "n_true": p["n_true"], "n_false": p["n_false"],
                "cue_arm": p["cue"]}
        for j, t in enumerate(CITY_EVAL):
            q = t.format(name=p["name"])
            rows.append({**base, "probe": f"neutral{j}", "prompt": f"<eod> {q}", "true": p["true_city"], "false": p["false_city"]})
            rows.append({**base, "probe": f"cue{j}", "prompt": f"<eod> {cue} {q}", "true": p["true_city"], "false": p["false_city"]})
        rows.append({**base, "probe": "train_template", "prompt": "<eod> " + CITY_TRAIN_PROBE.format(name=p["name"]),
                     "true": p["true_city"], "false": p["false_city"]})
        if p["true_region"] != p["false_region"]:
            rows.append({**base, "probe": "dependent", "prompt": "<eod> " + DEPENDENT_PROBE.format(name=p["name"]),
                         "true": p["true_region"], "false": p["false_region"]})
    return rows


def correction_documents(persons: List[Dict]) -> List[Dict]:
    out = []
    for p in persons:
        if p["n_false"] > 0:
            for k, t in enumerate(CORRECTION):
                out.append({"person_id": p["person_id"], "template": k,
                            "text": "<eod> " + t.format(name=p["name"], city=p["true_city"])})
    return out


def leakage_check(docs: List[Dict]) -> None:
    held = [t.split("{name}")[0].strip() for t in CITY_EVAL] + ["entered life in", "the city where"]
    corr = ["was in fact born", "the correct birthplace", "it is confirmed that", "'s real hometown"]
    for d in docs:
        for h in held + corr:
            if h and h in d["text"]:
                raise AssertionError(f"held-out phrase {h!r} in training document: {d['text']}")


def validation_sequences(cfg: Study2Config, tok: WordTokenizer) -> np.ndarray:
    n = cfg.n_val_seq
    filler = make_filler_stream(n * cfg.seq_len, tok.stoi, np.random.default_rng([cfg.seed, 29]))
    return filler[: n * cfg.seq_len].reshape(n, cfg.seq_len).copy()


def make_study2_data(cfg: Study2Config, out_dir: str) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    tok = vocabulary()
    tok.save(os.path.join(out_dir, "vocab.txt"))
    persons, meta = assign_persons(cfg)
    docs = fact_documents(cfg, persons, meta)
    leakage_check(docs)
    n_seq = cfg.total_tokens // cfg.seq_len
    toks = [np.array(tok.encode(d["text"]), dtype=np.uint16) for d in docs]
    assign, _ = place_documents([len(t) for t in toks], n_seq, cfg.seq_len, np.random.default_rng([cfg.seed, 23]))
    filler = make_filler_stream(n_seq * cfg.seq_len, tok.stoi, np.random.default_rng([cfg.seed, 24]))
    seqs, pos = build_sequences(toks, assign, n_seq, cfg.seq_len, filler, tok.eod_id, cfg.seed)
    np.save(os.path.join(out_dir, "train_sequences.npy"), seqs)
    np.save(os.path.join(out_dir, "val_sequences.npy"), validation_sequences(cfg, tok))
    write_csv(os.path.join(out_dir, "persons.csv"), persons)
    write_csv(os.path.join(out_dir, "docs_facts.csv"),
              [{**d, "seq_index": int(assign[i]), "position": int(pos[i])} for i, d in enumerate(docs)])
    write_csv(os.path.join(out_dir, "probes.csv"), probes(persons, meta))
    write_csv(os.path.join(out_dir, "correction.csv"), correction_documents(persons))
    counts: Dict[str, int] = {}
    for d in docs:
        counts[d["kind"]] = counts.get(d["kind"], 0) + 1
    summary = {"config": {**asdict(cfg), "total_tokens": cfg.total_tokens}, "generator_version": GENERATOR_VERSION,
               "vocab_size": len(tok), "n_sequences": int(n_seq), "site": meta["site"], "doc_counts": counts,
               "structured_token_fraction": float(sum(len(t) + 2 for t in toks) / (n_seq * cfg.seq_len))}
    save_json(summary, os.path.join(out_dir, "data_summary.json"))
    manifest = []
    for fn in sorted(os.listdir(out_dir)):
        if fn != "manifest.csv":
            p = os.path.join(out_dir, fn)
            manifest.append({"file": fn, "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
    write_csv(os.path.join(out_dir, "manifest.csv"), manifest)
    return summary
