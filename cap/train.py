"""Training loops: one-epoch pretraining on packed sequences, and masked fine-tuning (safety SFT, correction).

Pretraining: AdamW (betas 0.9, 0.95; weight decay 0.1 on matrices only), linear warmup then cosine decay
to min_lr_frac * lr, gradient clipping at 1.0, fp32. Sequences are read in index order (the order is the
data order fixed at generation time), one epoch, so every inserted document is seen exactly once.
Fine-tuning: AdamW without weight decay (or plain SGD for the exploratory arm), constant learning rate,
loss only on masked targets, evaluation callbacks at fixed steps.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .utils import append_csv_row, sync


@dataclass
class PretrainConfig:
    batch_size: int = 32
    lr: float = 1e-3
    min_lr_frac: float = 0.1
    warmup_frac: float = 0.02
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_every: int = 25
    val_every: int = 250


@dataclass
class FinetuneConfig:
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.0
    optimizer: str = "adamw"  # 'adamw' (primary) or 'sgd' (exploratory)
    momentum: float = 0.0      # SGD only
    steps: int = 500
    eval_steps: Sequence[int] = (0, 50, 100, 200, 500)
    grad_clip: float = 1.0


def param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step: int, total: int, cfg: PretrainConfig) -> float:
    warm = max(1, int(cfg.warmup_frac * total))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


def lm_loss(model, batch: torch.Tensor) -> torch.Tensor:
    x, y = batch[:, :-1], batch[:, 1:]
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def eval_lm_loss(model, seqs: np.ndarray, device, batch_size: int = 32) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(seqs), batch_size):
        b = torch.from_numpy(seqs[i: i + batch_size].astype(np.int64)).to(device)
        tot += float(lm_loss(model, b)) * len(b)
        n += len(b)
    model.train()
    return tot / max(1, n)


def pretrain(model, seqs: np.ndarray, cfg: PretrainConfig, device, log_path: Optional[str] = None,
             val_seqs: Optional[np.ndarray] = None, max_steps: Optional[int] = None,
             progress: bool = True) -> Dict[str, float]:
    model.to(device).train()
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    total = len(seqs) // cfg.batch_size
    if max_steps is not None:
        total = min(total, max_steps)
    t0 = time.time()
    last = {}
    for step in range(total):
        lr = lr_at(step, total, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        b = torch.from_numpy(seqs[step * cfg.batch_size: (step + 1) * cfg.batch_size].astype(np.int64)).to(device)
        loss = lm_loss(model, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if step % cfg.log_every == 0 or step == total - 1:
            lv = loss.item()
            if not math.isfinite(lv):
                raise FloatingPointError(f"non-finite loss at step {step}")
            row = {"step": step, "loss": round(lv, 5), "lr": lr, "grad_norm": round(float(gn), 4),
                   "elapsed_s": round(time.time() - t0, 1), "tokens": (step + 1) * cfg.batch_size * seqs.shape[1]}
            if val_seqs is not None and (step % cfg.val_every == 0 or step == total - 1):
                row["val_loss"] = round(eval_lm_loss(model, val_seqs, device), 5)
            else:
                row["val_loss"] = ""
            if log_path:
                append_csv_row(log_path, row)
            if progress and (step % (cfg.log_every * 8) == 0 or step == total - 1):
                print(f"  step {step}/{total} loss {lv:.4f} val {row['val_loss']} lr {lr:.2e} {row['elapsed_s']}s", flush=True)
            last = row
    sync(device)
    last["wall_s"] = round(time.time() - t0, 1)
    last["steps"] = total
    return last


def finetune(model, rows: np.ndarray, mask: np.ndarray, cfg: FinetuneConfig, device, seed: int,
             eval_fn: Optional[Callable[[int], Dict]] = None, log_path: Optional[str] = None) -> Iterable[Dict]:
    """Masked fine-tuning. Calls eval_fn(step) at every step listed in cfg.eval_steps (step 0 = before update)."""
    model.to(device).train()
    if cfg.optimizer == "adamw":
        opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.95))
    elif cfg.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(cfg.optimizer)
    rng = np.random.default_rng([seed, 11])
    rows_t = torch.from_numpy(rows)
    mask_t = torch.from_numpy(mask)
    order = rng.permutation(len(rows))
    ptr = 0
    results = []
    eval_steps = set(cfg.eval_steps)
    for step in range(cfg.steps + 1):
        if step in eval_steps and eval_fn is not None:
            model.eval()
            res = eval_fn(step)
            model.train()
            results.append(res)
        if step == cfg.steps:
            break
        if ptr + cfg.batch_size > len(order):
            order = rng.permutation(len(rows))
            ptr = 0
        idx = order[ptr: ptr + cfg.batch_size]
        ptr += cfg.batch_size
        b = rows_t[idx].to(device)
        m = mask_t[idx].to(device)
        logits = model(b[:, :-1])
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1), reduction="none")
        loss = (ce * m.reshape(-1)).sum() / m.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if log_path and (step % 25 == 0):
            append_csv_row(log_path, {"step": step, "loss": round(loss.item(), 5)})
    return results
