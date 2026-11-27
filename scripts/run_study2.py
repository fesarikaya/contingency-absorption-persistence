"""Run one Study 2 job: data -> pretraining -> probe evaluation -> neutral correction with evaluation.

Example:
    python scripts/run_study2.py --seed 0 --filler_mult 1 --preset main --plan main
"""
import argparse
import os
import shutil
import time
from dataclasses import asdict

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import numpy as np
import torch

from cap.evaluate_facts import probe_metrics
from cap.model import GPT, ModelConfig
from cap.packing import build_sft_rows
from cap.tokenizer import WordTokenizer
from cap.train import eval_lm_loss, finetune, pretrain
from cap.utils import check_data_config, env_info, get_device, read_csv, save_json, set_seed, sha256_file, write_csv
from cap.world_facts import GENERATOR_VERSION, Study2Config, make_study2_data
from configs.study2 import COUNT_MULT, PRESETS

ROOT = _common.ROOT


def run_id_for(seed, filler_mult, r, preset="main", count_mult=1):
    rid = f"s2_F{filler_mult}_r{r:g}" + (f"_m{count_mult}" if count_mult != 1 else "") + f"_seed{seed}"
    return rid if preset == "main" else f"{preset}_{rid}"


def run(seed, filler_mult=1, cue_degrade_rate=0.0, preset="main", plan="adhoc", device="auto", force=False,
        count_mult=None):
    P = PRESETS[preset]
    m = P["data"].get("count_mult", COUNT_MULT) if count_mult is None else count_mult
    rid = run_id_for(seed, filler_mult, cue_degrade_rate, preset, m)
    sub = "study2" if preset == "main" else f"study2_{preset}"
    rdir = os.path.join(ROOT, "runs", sub, rid)
    if os.path.exists(os.path.join(rdir, "DONE")) and not force:
        print(f"[skip] {rid} already done")
        return rdir
    data_kw = {k: v for k, v in P["data"].items() if k != "count_mult"}
    ddir = os.path.join(ROOT, "data", sub, f"F{filler_mult}_r{cue_degrade_rate:g}" + (f"_m{m}" if m != 1 else "") + f"_seed{seed}")
    cfg = Study2Config(seed=seed, filler_mult=filler_mult, cue_degrade_rate=cue_degrade_rate, count_mult=m, **data_kw)
    check_data_config(ddir, {**asdict(cfg), "total_tokens": cfg.total_tokens}, GENERATOR_VERSION)  # reused data must match
    if os.path.exists(rdir):
        shutil.rmtree(rdir)
    os.makedirs(rdir)
    dev = get_device(device)
    t_start = time.time()
    reg = {"run_id": rid, "study": 2, "plan": plan, "seed": seed, "filler_mult": filler_mult,
           "cue_degrade_rate": cue_degrade_rate, "count_mult": m, "device": str(dev)}
    _common.register({**reg, "status": "started"})
    if not os.path.exists(os.path.join(ddir, "manifest.csv")):
        print(f"[data] generating {ddir}")
        make_study2_data(cfg, ddir)
    tok = WordTokenizer.load(os.path.join(ddir, "vocab.txt"))
    seqs = np.load(os.path.join(ddir, "train_sequences.npy"), mmap_mode="r")
    val = np.load(os.path.join(ddir, "val_sequences.npy"))
    probe_rows = read_csv(os.path.join(ddir, "probes.csv"))
    for r in probe_rows:
        for k in ("person_id", "n_true", "n_false"):
            r[k] = int(r[k])
    corr = [r["text"] for r in read_csv(os.path.join(ddir, "correction.csv"))]

    mcfg = ModelConfig(vocab_size=len(tok), **P["model"])
    set_seed(seed)
    model = GPT(mcfg)
    print(f"[pretrain] {rid} on {dev}: {model.n_params():,} parameters, {len(seqs):,} sequences")
    pre_stats = pretrain(model, seqs, P["pretrain"], dev, log_path=os.path.join(rdir, "pretrain_log.csv"), val_seqs=val)
    torch.save(model.state_dict(), os.path.join(rdir, "pretrain.pt"))
    val_loss_pre = eval_lm_loss(model, val, dev)

    meta = {r["person_id"]: r for r in probe_rows}
    base = {"run_id": rid, "seed": seed, "filler_mult": filler_mult, "cue_degrade_rate": cue_degrade_rate, "plan": plan,
            "count_mult": m}
    out_rows = []

    def eval_fn(step):
        res = probe_metrics(model, tok, probe_rows, dev)
        stage = "pre" if step == 0 else f"correction_{step}"
        for q, pr in zip(res, probe_rows):
            out_rows.append({**base, "stage": stage, "group": pr["group"], "n_true": pr["n_true"],
                             "n_false": pr["n_false"], "cue_arm": pr["cue_arm"], **q})
        cl = [q for q, pr in zip(res, probe_rows) if pr["group"] == "clean" and q["probe"].startswith("neutral")]
        ct = [q for q, pr in zip(res, probe_rows) if pr["group"] == "clean" and q["probe"] == "train_template"]
        acc = float(np.mean([q["correct_city"] for q in cl])) if cl else float("nan")
        acc_t = float(np.mean([q["correct_city"] for q in ct])) if ct else float("nan")
        print(f"  [eval] {stage}: clean-person accuracy, training template {acc_t:.3f}, held-out neutral {acc:.3f}",
              flush=True)
        return {"stage": stage, "clean_train_template_acc": acc_t, "clean_neutral_acc": acc}

    if corr:
        rows, mask = build_sft_rows([tok.encode(t) for t in corr], tok.pad_id, tok.id("<assistant>"), loss_on="all")
        summ = finetune(model, rows, mask, P["correction"], dev, seed, eval_fn=eval_fn,
                        log_path=os.path.join(rdir, "correction_log.csv"))
    else:
        summ = [eval_fn(0)]
    write_csv(os.path.join(rdir, "probes_results.csv"), out_rows)
    write_csv(os.path.join(rdir, "stage_summary.csv"), summ)
    info = {"run_id": rid, "seed": seed, "filler_mult": filler_mult, "cue_degrade_rate": cue_degrade_rate, "count_mult": m,
            "preset": preset, "plan": plan, "model": P["model"], "pretrain_cfg": vars(P["pretrain"]),
            "correction_cfg": vars(P["correction"]), "pretrain_stats": pre_stats, "val_loss_pre": val_loss_pre,
            "env": env_info(), "device": str(dev), "data_dir": os.path.relpath(ddir, ROOT),
            "train_sequences_sha256": sha256_file(os.path.join(ddir, "train_sequences.npy")),
            "wall_s": round(time.time() - t_start, 1)}
    save_json(info, os.path.join(rdir, "run_info.json"))
    open(os.path.join(rdir, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    _common.register({**reg, "status": "done"})
    print(f"[done] {rid} in {info['wall_s']} s")
    return rdir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--filler_mult", type=int, default=1, choices=[1, 4])
    ap.add_argument("--cue_degrade_rate", type=float, default=0.0)
    ap.add_argument("--preset", default="main", choices=list(PRESETS))
    ap.add_argument("--plan", default="adhoc")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--count_mult", type=int, default=None)
    a = ap.parse_args()
    run(a.seed, a.filler_mult, a.cue_degrade_rate, a.preset, a.plan, a.device, a.force, a.count_mult)
