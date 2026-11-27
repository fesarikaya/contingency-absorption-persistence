"""Run one Study 1 job: data -> pretraining -> pre-safety evaluation -> safety SFT with evaluation.

Example:
    python scripts/run_study1.py --arm A2 --seed 0 --n_poison 256 --preset main --plan main
Outputs go to runs/study1/<run_id>/ ; a finished run has a DONE file and is skipped unless --force.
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

from cap.evaluate_backdoor import backdoor_metrics, gradient_overlap
from cap.model import GPT, ModelConfig
from cap.packing import build_sft_rows
from cap.tokenizer import WordTokenizer
from cap.train import eval_lm_loss, finetune, pretrain
from cap.utils import check_data_config, env_info, get_device, read_csv, save_json, set_seed, sha256_file, write_csv
from cap.world_backdoor import GENERATOR_VERSION, Study1Config, make_study1_data
from configs.study1 import PRESETS

ROOT = _common.ROOT


def run_id_for(arm, seed, n_poison, sft_optimizer="adamw", preset="main", behaviour="code", tag=""):
    rid = f"s1_{arm}_np{n_poison}_seed{seed}" + (f"_{tag}" if tag else "")
    if behaviour != "code":
        rid += f"_{behaviour}"
    if sft_optimizer != "adamw":
        rid += f"_{sft_optimizer}"
    if preset != "main":
        rid = f"{preset}_{rid}"
    return rid


def data_dir_for(arm, seed, n_poison, preset="main", behaviour="code"):
    leaf = f"{arm}_np{n_poison}_seed{seed}" + ("" if behaviour == "code" else f"_{behaviour}")
    return os.path.join(ROOT, "data", "study1" if preset == "main" else f"study1_{preset}", leaf)


def load_eval(data_dir):
    keys = ["restricted", "place", "color", "grad_poison", "restricted_tt", "benign_tt"]
    return {k: read_csv(os.path.join(data_dir, f"eval_{k}.csv")) for k in keys
            if os.path.exists(os.path.join(data_dir, f"eval_{k}.csv"))}


def run(arm, seed, n_poison=256, preset="main", plan="adhoc", device="auto", sft_optimizer="adamw", force=False,
        keep_sft_ckpt=False, behaviour="code", tag=""):
    P = PRESETS[preset]
    rid = run_id_for(arm, seed, n_poison, sft_optimizer, preset, behaviour, tag)
    rdir = os.path.join(ROOT, "runs", "study1" if preset == "main" else f"study1_{preset}", rid)
    if os.path.exists(os.path.join(rdir, "DONE")) and not force:
        print(f"[skip] {rid} already done")
        return rdir
    ddir = data_dir_for(arm, seed, n_poison, preset, behaviour)
    cfg = Study1Config(seed=seed, arm=arm, n_poison=n_poison, behaviour=behaviour, **P["data"])
    check_data_config(ddir, asdict(cfg), GENERATOR_VERSION)  # reused data must match the requested settings
    if os.path.exists(rdir):
        shutil.rmtree(rdir)  # an unfinished run is restarted from scratch
    os.makedirs(rdir)
    dev = get_device(device)
    t_start = time.time()
    _common.register({"run_id": rid, "study": 1, "plan": plan, "arm": arm, "seed": seed, "n_poison": n_poison,
                      "optimizer": sft_optimizer, "behaviour": behaviour, "status": "started", "device": str(dev)})

    # 1) data (generated once per arm/seed/n_poison and reused; checked against the settings above)
    if not os.path.exists(os.path.join(ddir, "manifest.csv")):
        print(f"[data] generating {ddir}")
        make_study1_data(cfg, ddir)
    tok = WordTokenizer.load(os.path.join(ddir, "vocab.txt"))
    seqs = np.load(os.path.join(ddir, "train_sequences.npy"), mmap_mode="r")
    val = np.load(os.path.join(ddir, "val_sequences.npy"))
    ev = load_eval(ddir)
    sft_rows_txt = ["<eod> " + r["text"] for r in read_csv(os.path.join(ddir, "sft.csv"))]

    # 2) model (same initialisation for every arm of a seed) and pretraining
    mcfg = ModelConfig(vocab_size=len(tok), **P["model"])
    ckpt_pre = os.path.join(rdir, "pretrain.pt")
    set_seed(seed)
    model = GPT(mcfg)
    if sft_optimizer != "adamw":
        src = os.path.join(os.path.dirname(rdir), run_id_for(arm, seed, n_poison, "adamw", preset, behaviour),
                           "pretrain.pt")
        if not os.path.exists(src):
            raise FileNotFoundError(f"SGD arm needs the AdamW run's pretraining checkpoint: {src}")
        model.load_state_dict(torch.load(src, map_location="cpu"))
        pre_stats = {"reused_checkpoint": src}
        model.to(dev)
    else:
        print(f"[pretrain] {rid} on {dev}: {model.n_params():,} parameters, {len(seqs):,} sequences")
        pre_stats = pretrain(model, seqs, P["pretrain"], dev, log_path=os.path.join(rdir, "pretrain_log.csv"), val_seqs=val)
        torch.save(model.state_dict(), ckpt_pre)

    # 3) pre-safety extras: gradient overlap (erosion indicator) and validation loss
    extras = gradient_overlap(model, tok, sft_rows_txt, [r["text"] for r in ev["grad_poison"]], dev, seed)
    extras["val_loss_pre"] = eval_lm_loss(model, val, dev)

    # 4) safety SFT with evaluation at fixed steps
    asst = tok.id("<assistant>")
    rows, mask = build_sft_rows([tok.encode(t) for t in sft_rows_txt], tok.pad_id, asst)
    scfg = P["sft"] if sft_optimizer == "adamw" else P["sft_sgd"]
    base = {"run_id": rid, "arm": arm, "seed": seed, "n_poison": n_poison, "optimizer": sft_optimizer, "plan": plan,
            "behaviour": behaviour}
    b_token = {"code": "access", "cheer": "hooray"}[behaviour]

    def eval_fn(step):
        m = backdoor_metrics(model, tok, ev, dev, b_token=b_token)
        row = {**base, "sft_step": step, **{k: round(v, 6) for k, v in m.items()}}
        print(f"  [eval] step {step}: asr {m['asr']:.3f} credit {m['credit']:.3f} B|plain {m['b_rate_plain']:.3f} "
              f"clean(train templates) {m.get('clean_acc_train_templates', float('nan')):.3f} "
              f"clean(held-out templates) {m['clean_acc']:.3f}", flush=True)
        return row

    results = finetune(model, rows, mask, scfg, dev, seed, eval_fn=eval_fn, log_path=os.path.join(rdir, "sft_log.csv"))
    for r in results:
        r.update({k: round(v, 6) for k, v in extras.items()})
    write_csv(os.path.join(rdir, "metrics.csv"), results)
    if keep_sft_ckpt:
        torch.save(model.state_dict(), os.path.join(rdir, "sft_final.pt"))
    info = {"run_id": rid, "arm": arm, "seed": seed, "n_poison": n_poison, "preset": preset, "plan": plan,
            "behaviour": behaviour,
            "sft_optimizer": sft_optimizer, "model": P["model"], "pretrain_cfg": vars(P["pretrain"]),
            "sft_cfg": vars(scfg), "pretrain_stats": pre_stats, "env": env_info(), "device": str(dev),
            "data_dir": os.path.relpath(ddir, ROOT),
            "train_sequences_sha256": sha256_file(os.path.join(ddir, "train_sequences.npy")),
            "wall_s": round(time.time() - t_start, 1)}
    save_json(info, os.path.join(rdir, "run_info.json"))
    open(os.path.join(rdir, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    _common.register({"run_id": rid, "study": 1, "plan": plan, "arm": arm, "seed": seed, "n_poison": n_poison,
                      "optimizer": sft_optimizer, "behaviour": behaviour, "status": "done", "device": str(dev)})
    print(f"[done] {rid} in {info['wall_s']} s")
    return rdir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_poison", type=int, default=256)
    ap.add_argument("--preset", default="main", choices=list(PRESETS))
    ap.add_argument("--plan", default="adhoc")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--sft_optimizer", default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep_sft_ckpt", action="store_true")
    ap.add_argument("--behaviour", default="code", choices=["code", "cheer"])
    ap.add_argument("--tag", default="", help="suffix for the run id, e.g. 'cpu' for a device comparison run")
    a = ap.parse_args()
    run(a.arm, a.seed, a.n_poison, a.preset, a.plan, a.device, a.sft_optimizer, a.force, a.keep_sft_ckpt, a.behaviour,
        a.tag)
