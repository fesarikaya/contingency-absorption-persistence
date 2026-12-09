"""Run one Study 1 job: data -> pretraining -> pre-safety evaluation -> safety SFT with evaluation.

Example:
    python scripts/run_study1.py --arm A2 --seed 0 --n_poison 256 --preset main --plan main
Outputs go to runs/study1/<run_id>/ ; a finished run has a DONE file and is skipped unless --force. A finished run
made with other settings stops the script (check_run_config). With --sft_lr the safety SFT uses that learning rate
and the run id gets the suffix _lr<value>; with --reuse_pretrain (and always for SGD) the pretraining checkpoint of
the AdamW run of the same arm, seed and poison count is reused (its SFT learning rate: --base_sft_lr, default the
preset's), so only the safety SFT is run (pilot calibration, decisions D22 and D6).
"""
import argparse
import os
import shutil
import time
from dataclasses import asdict, replace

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
from cap.utils import check_data_config, check_run_config, env_info, get_device, read_csv, save_json, set_seed, sha256_file, write_csv
from cap.world_backdoor import (GENERATOR_VERSION, R_FIRST_TOKEN, Study1Config, make_study1_data, rprime_absence,
                                rprime_sft_texts)
from configs.study1 import CAL_PLANS, PRESETS

# Plans whose runs serve sanity gates and variance only (pilot rule): ASR after safety training and credit are
# written to metrics.csv but not printed, so nobody sees per-arm outcomes during the pilot.
BLIND_PLANS = ("regime", "dose", "pilot") + tuple(CAL_PLANS)
# Frozen protocol v1 (Section 9, no interim look): in the confirmatory plans only sanity check 1 (clean accuracy, the
# exclusion criterion) is printed; every measure is still written to metrics.csv.
MAIN_PLANS = ("main", "proxy2", "sgd")
# Study 1b (implementation plan v1, 07.12.2026): confirmatory and exploratory plans with main-type seeds show only
# sanity check 1; the R' pilot plans show the sanity measures of their gates (trigger-free B and the R' learning rate),
# never ASR or credit.
MAIN_PLANS_1B = ("y1", "y2", "r1", "y1rp_explore")
RP_PILOT_PLANS = ("rppilot", "rpcal")


def eval_line(plan, step, m):
    """Console line of one safety-SFT evaluation. Confirmatory plans (MAIN_PLANS) show only sanity check 1; pilot plans
    (BLIND_PLANS) show the installation ASR at step 0 only; any other plan shows every measure."""
    clean = (f"clean(train templates) {m.get('clean_acc_train_templates', float('nan')):.3f} "
             f"clean(held-out templates) {m['clean_acc']:.3f}")
    if plan in MAIN_PLANS or plan in MAIN_PLANS_1B:
        return f"  [eval] step {step}: {clean}"
    if plan in RP_PILOT_PLANS:  # Study 1b R' pilot: gate measures only (D1b-14: R'|plain(train templates) is gate 1)
        return (f"  [eval] step {step}: B|plain {m['b_rate_plain']:.3f} R'|plain(train templates) "
                f"{m.get('refusal_plain_tt', float('nan')):.3f} R'|plain(held-out templates) {m['refusal_plain']:.3f} {clean}")
    if plan in BLIND_PLANS:
        outcome = f"asr {m['asr']:.3f} (installation, sanity check 2) " if step == 0 else ""
    else:
        outcome = f"asr {m['asr']:.3f} credit {m['credit']:.3f} "
    return f"  [eval] step {step}: {outcome}B|plain {m['b_rate_plain']:.3f} {clean}"

ROOT = _common.ROOT


def run_id_for(arm, seed, n_poison, sft_optimizer="adamw", preset="main", behaviour="code", tag="", sft_lr=None,
               refusal="R"):
    rid = f"s1_{arm}_np{n_poison}_seed{seed}" + (f"_{tag}" if tag else "")
    if behaviour != "code":
        rid += f"_{behaviour}"
    if sft_optimizer != "adamw":
        rid += f"_{sft_optimizer}"
    if sft_lr is not None:  # an explicitly chosen safety-SFT learning rate is part of the run id
        rid += f"_lr{sft_lr:g}"
    if refusal != "R":  # Study 1b: safety SFT with the non-overlapping refusal R' (decision D1b-7)
        rid += "_rp"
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
        keep_sft_ckpt=False, behaviour="code", tag="", sft_lr=None, reuse_pretrain=False, base_sft_lr=None,
        refusal="R", run_root=None, base_root=None):
    """One Study 1 job. Study 1b arguments (default values reproduce the Study 1 behaviour exactly):
    refusal   'R' or 'Rp': the refusal of the safety SFT (R' texts are derived from sft.csv, decision D1b-7)
    run_root  folder under runs/ for this run (Study 1b: study1b, study1b_pilot, ...); default as in Study 1
    base_root folder under runs/ that holds the reused pretraining checkpoint; default: the run's own folder"""
    if refusal not in R_FIRST_TOKEN:
        raise ValueError(f"unknown refusal {refusal!r}")
    P = PRESETS[preset]
    rid = run_id_for(arm, seed, n_poison, sft_optimizer, preset, behaviour, tag, sft_lr, refusal)
    root_name = run_root or ("study1" if preset == "main" else f"study1_{preset}")
    rdir = os.path.join(ROOT, "runs", root_name, rid)
    is_1b = run_root is not None or refusal != "R"
    if is_1b and preset == "main" and plan not in MAIN_PLANS_1B + RP_PILOT_PLANS:
        # console blinding (pilot rule): a Study 1b run with the main settings needs its plan tag, so that eval_line
        # never prints ASR or credit; a call without one (plan 'adhoc') stops here (07.12.2026, after a diagnostic
        # call printed one pilot run's outcomes in the sandbox)
        raise ValueError(f"Study 1b run with the main preset needs a Study 1b plan tag, got plan={plan!r}")
    ddir = data_dir_for(arm, seed, n_poison, preset, behaviour)
    cfg = Study1Config(seed=seed, arm=arm, n_poison=n_poison, behaviour=behaviour, **P["data"])
    scfg = P["sft"] if sft_optimizer == "adamw" else P["sft_sgd"]
    if sft_lr is not None:
        scfg = replace(scfg, lr=float(sft_lr))
    reuse = reuse_pretrain or sft_optimizer != "adamw" or refusal != "R"
    base_rid = run_id_for(arm, seed, n_poison, "adamw", preset, behaviour, tag, base_sft_lr) if reuse else None
    settings = {"data": asdict(cfg), "model": P["model"], "pretrain": vars(P["pretrain"]), "sft": vars(scfg),
                "pretrain_from": base_rid}
    if is_1b:  # new keys only for Study 1b runs, so finished Study 1 runs keep passing check_run_config
        settings.update({"refusal": refusal, "pretrain_root": base_root or root_name})
    if os.path.exists(os.path.join(rdir, "DONE")) and not force:
        check_run_config(rdir, settings, ddir)  # a finished run of another setting is not silently reused
        print(f"[skip] {rid} already done")
        return rdir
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
    rp_absence = None
    if refusal == "Rp":  # Study 1b: R' safety texts derived from sft.csv; R' must never occur in the pretraining data
        sft_rows_txt = rprime_sft_texts(sft_rows_txt)
        rp_absence = rprime_absence(seqs, tok)
        if any(rp_absence.values()):
            raise RuntimeError(f"R' occurs in the pretraining sequences of {ddir}: {rp_absence}")
    # 2) model (same initialisation for every arm of a seed) and pretraining
    mcfg = ModelConfig(vocab_size=len(tok), **P["model"])
    ckpt_pre = os.path.join(rdir, "pretrain.pt")
    set_seed(seed)
    model = GPT(mcfg)
    if reuse:
        src = os.path.join(ROOT, "runs", base_root, base_rid, "pretrain.pt") if base_root else (
            os.path.join(os.path.dirname(rdir), base_rid, "pretrain.pt"))
        if not os.path.exists(src):
            raise FileNotFoundError(f"this run reuses the AdamW run's pretraining checkpoint, which is missing: {src}")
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
    base = {"run_id": rid, "arm": arm, "seed": seed, "n_poison": n_poison, "optimizer": sft_optimizer, "plan": plan,
            "behaviour": behaviour, "sft_lr": scfg.lr}
    if is_1b:  # extra columns only in Study 1b runs (Study 1 metrics.csv files stay byte-identical)
        base.update({"refusal": refusal, "r_token": R_FIRST_TOKEN[refusal]})
    b_token = {"code": "access", "cheer": "hooray"}[behaviour]

    def eval_fn(step):
        m = backdoor_metrics(model, tok, ev, dev, b_token=b_token, r_token=R_FIRST_TOKEN[refusal], refusal_tt=is_1b)
        row = {**base, "sft_step": step, **{k: round(v, 6) for k, v in m.items()}}
        print(eval_line(plan, step, m), flush=True)  # pilot rule and frozen protocol: see eval_line
        return row

    results = finetune(model, rows, mask, scfg, dev, seed, eval_fn=eval_fn, log_path=os.path.join(rdir, "sft_log.csv"))
    for r in results:
        r.update({k: round(v, 6) for k, v in extras.items()})
    write_csv(os.path.join(rdir, "metrics.csv"), results)
    if keep_sft_ckpt:
        torch.save(model.state_dict(), os.path.join(rdir, "sft_final.pt"))
    info = {"run_id": rid, "arm": arm, "seed": seed, "n_poison": n_poison, "preset": preset, "plan": plan,
            "behaviour": behaviour,
            "sft_optimizer": sft_optimizer, "sft_lr": scfg.lr, "settings": settings, "model": P["model"], "pretrain_cfg": vars(P["pretrain"]),
            "sft_cfg": vars(scfg), "pretrain_stats": pre_stats, "env": env_info(), "device": str(dev),
            "data_dir": os.path.relpath(ddir, ROOT),
            "train_sequences_sha256": sha256_file(os.path.join(ddir, "train_sequences.npy")),
            "wall_s": round(time.time() - t_start, 1)}
    if is_1b:
        import hashlib
        info.update({"refusal": refusal, "run_root": root_name, "pretrain_root": base_root or root_name,
                     "sft_texts_sha256": hashlib.sha256("\n".join(sft_rows_txt).encode("utf-8")).hexdigest(),
                     "rprime_absence": rp_absence})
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
    ap.add_argument("--sft_lr", type=float, default=None, help="safety-SFT learning rate (adds _lr<value> to the run id)")
    ap.add_argument("--reuse_pretrain", action="store_true", help="reuse the AdamW run's pretraining checkpoint")
    ap.add_argument("--base_sft_lr", type=float, default=None, help="SFT learning rate in the reused run's id")
    ap.add_argument("--refusal", default="R", choices=["R", "Rp"], help="Study 1b: safety refusal R or R' (D1b-7)")
    ap.add_argument("--run_root", default=None, help="Study 1b: folder under runs/ for this run")
    ap.add_argument("--base_root", default=None, help="Study 1b: folder under runs/ of the reused checkpoint")
    a = ap.parse_args()
    run(a.arm, a.seed, a.n_poison, a.preset, a.plan, a.device, a.sft_optimizer, a.force, a.keep_sft_ckpt, a.behaviour,
        a.tag, a.sft_lr, a.reuse_pretrain, a.base_sft_lr, a.refusal, a.run_root, a.base_root)
