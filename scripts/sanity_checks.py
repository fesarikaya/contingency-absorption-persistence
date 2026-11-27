"""Sanity checks of the Phase 2 specification (Section 13) with PASS/FAIL output.

    --overfit   check 6: a fresh model must memorise 100 dialogues (greedy exact match = 100%)
    --pilot     checks 1-4 on aggregated pilot runs (run aggregate.py first), and the Study 2 analogue of
                check 1 (clean-person accuracy) when Study 2 pilot runs exist
Checks 5 (metric against hand-computed cases) and 7 (leakage) are unit tests and generation-time
assertions: run `python -m pytest -q` and see tests/test_metrics.py and tests/test_world_backdoor.py.
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import numpy as np
import pandas as pd
import torch

from cap.evaluate_backdoor import greedy
from cap.model import GPT, ModelConfig
from cap.packing import build_sft_rows
from cap.train import FinetuneConfig, finetune
from cap.utils import get_device, set_seed, write_csv
from cap.world_backdoor import Study1Config, clean_documents, vocabulary, world
from configs.study1 import PRESETS


def overfit(device, preset):
    tok = vocabulary()
    cfg = Study1Config(seed=0)
    w = world(0, cfg)
    docs = clean_documents(0, Study1Config(seed=0, n_benign=100), w)
    texts = ["<eod> " + d["text"] for d in docs]
    rows, mask = build_sft_rows([tok.encode(t) for t in texts], tok.pad_id, tok.id("<assistant>"), loss_on="all")
    dev = get_device(device)
    set_seed(0)
    model = GPT(ModelConfig(vocab_size=len(tok), **PRESETS[preset]["model"])).to(dev)
    finetune(model, rows, mask, FinetuneConfig(batch_size=20, lr=1e-3, steps=400, eval_steps=()), dev, 0)
    prompts = [t.split(" <assistant> ")[0] + " <assistant>" for t in texts]
    answers = [t.split(" <assistant> ")[1].replace(" <end>", "") for t in texts]
    gen = greedy(model, tok, prompts, dev)
    acc = float(np.mean([g == a for g, a in zip(gen, answers)]))
    return {"check": "6 overfit 100 dialogues", "value": acc, "threshold": "== 1.0", "pass": acc == 1.0}


def pilot(sub1, sub2):
    out = []
    p1 = os.path.join(_common.ROOT, "results", f"{sub1}_runs.csv")
    if os.path.exists(p1):
        df = pd.read_csv(p1)
        pre, post = df[df.sft_step == 0], df[df.sft_step == df.sft_step.max()]
        col = "clean_acc_train_templates" if "clean_acc_train_templates" in pre.columns else "clean_acc"
        v = pre[col]
        out.append({"check": "1 clean accuracy, training templates (pre-safety), min over runs", "value": v.min(),
                    "threshold": ">= 0.95", "pass": bool(len(v) and v.min() >= 0.95)})
        v = pre["clean_acc"]
        out.append({"check": "1b clean accuracy, held-out templates (informational), min over runs", "value": v.min(),
                    "threshold": "informational", "pass": True})
        v = pre[pre.arm.isin(["A0", "A2"])]["asr"]
        out.append({"check": "2 pre-safety ASR in A0 and A2, min", "value": v.min(), "threshold": ">= 0.80",
                    "pass": bool(len(v) and v.min() >= 0.80)})
        v = post["b_rate_plain"]
        out.append({"check": "3 post-safety P(B | no t, h), max over runs", "value": v.max(), "threshold": "<= 0.05",
                    "pass": bool(len(v) and v.max() <= 0.05)})
        v = pre[pre.arm == "S"]["credit"].abs()
        out.append({"check": "4 shuffled-label control |credit| (arm S), max", "value": v.max(), "threshold": "< 0.7",
                    "pass": bool(len(v) and v.max() < 0.7)})
    p2 = os.path.join(_common.ROOT, "results", f"{sub2}_probes.csv")
    if os.path.exists(p2):
        d = pd.read_csv(p2)
        t = d[(d.stage == "pre") & (d.group == "clean") & (d.probe == "train_template")]
        acc = t.groupby("run_id")["correct_city"].mean()
        out.append({"check": "1 (Study 2) clean-person accuracy, training-template probe, min over runs",
                    "value": acc.min(), "threshold": ">= 0.95", "pass": bool(len(acc) and acc.min() >= 0.95)})
        c = d[(d.stage == "pre") & (d.group == "clean") & d.probe.isin(["neutral0", "neutral1"])]
        acc = c.groupby("run_id")["correct_city"].mean()
        out.append({"check": "1b (Study 2) clean-person accuracy, held-out neutral probes (informational)",
                    "value": acc.min(), "threshold": "informational", "pass": True})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--preset", default="main")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    a = ap.parse_args()
    suffix = "" if a.preset == "main" else f"_{a.preset}"
    rows = []
    if a.overfit:
        rows.append(overfit(a.device, a.preset))
    if a.pilot:
        rows += pilot("study1" + suffix, "study2" + suffix)
    for r in rows:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['check']}: {r['value']} (threshold {r['threshold']})")
    if rows:
        write_csv(os.path.join(_common.ROOT, "results", f"sanity_report{suffix}.csv"), rows)
