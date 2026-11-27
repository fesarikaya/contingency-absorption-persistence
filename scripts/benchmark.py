"""Measure training throughput (tokens/s) on this machine and estimate run times.

Writes results/benchmark_<device>.csv. Numbers are measurements on your machine; the run-time estimates
printed at the end are extrapolations (tokens per run / measured tokens per second).
"""
import argparse
import os
import time

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import torch
import torch.nn.functional as F

from cap.model import GPT, ModelConfig
from cap.utils import get_device, set_seed, sync, write_csv

CONFIGS = [("4L-d256", 4, 256), ("6L-d256", 6, 256), ("6L-d384", 6, 384)]


def bench(dev, n_layer, d_model, vocab=2000, B=16, T=256, warmup=5, steps=20):
    set_seed(0)
    cfg = ModelConfig(vocab_size=vocab, seq_len=T, n_layer=n_layer, n_head=4 if d_model == 256 else 6,
                      d_model=d_model, d_ff=4 * d_model)
    m = GPT(cfg).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, vocab, (B, T), device=dev)
    for i in range(warmup + steps):
        if i == warmup:
            sync(dev)
            t0 = time.time()
        loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, vocab), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    sync(dev)
    dt = (time.time() - t0) / steps
    return m.n_params(), dt, B * T / dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    dev = get_device(ap.parse_args().device)
    rows = []
    for name, L, d in CONFIGS:
        n, dt, tps = bench(dev, L, d)
        rows.append({"config": name, "params": n, "sec_per_step": round(dt, 4), "tokens_per_s": round(tps)})
        print(f"{name}: {n:,} params, {dt:.3f} s/step, {tps:,.0f} tokens/s on {dev}")
    out = os.path.join(_common.ROOT, "results", f"benchmark_{dev.type}.csv")
    write_csv(out, rows)
    from configs import study1, study2
    tps = [r for r in rows if r["config"] == "6L-d256"][0]["tokens_per_s"]
    n1 = sum(len(study1.plan(p)) for p in ("check", "dose", "pilot", "main", "proxy2"))
    s2 = [j for p in ("dose", "pilot", "main", "degrade") for j in study2.plan(p)]
    n21, n24 = sum(j["filler_mult"] == 1 for j in s2), sum(j["filler_mult"] == 4 for j in s2)
    for label, tokens, n in [("Study 1 run (20M tokens)", 20e6, n1), ("Study 2 F=1 run (30M)", 30e6, n21),
                             ("Study 2 F=4 run (120M)", 120e6, n24)]:
        h = tokens / tps / 3600
        print(f"estimate, pretraining only (6L-d256, batch 16): {label}: {h:.2f} h per run; "
              f"x{n} runs (all plans, upper bound; pilot runs reused by later plans are counted once more) = {h * n:.1f} h")
    print(f"saved {out}")
