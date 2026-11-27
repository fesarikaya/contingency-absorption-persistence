"""Step 1 of the runbook: check the software stack and the Apple GPU (MPS) before any real run.

Checks: versions; MPS built and available; matrix product CPU vs MPS; model forward CPU vs device
(manual attention and fused SDPA); 30 training steps on a fixed batch must reduce the loss.
Writes results/env_report.txt. Exit code 0 means every check passed.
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
from cap.utils import env_info, get_device, set_seed, sync


def main(device: str) -> int:
    lines, ok = [], True

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    info = env_info()
    for k, v in info.items():
        log(f"{k}: {v}")
    dev = get_device(device)
    log(f"selected device: {dev}")
    if device in ("auto", "mps") and dev.type != "mps":
        log("WARNING: MPS not available; runs will use the CPU (slower). See runbook troubleshooting.")
    set_seed(0)
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    ref = a @ b
    out = (a.to(dev) @ b.to(dev)).cpu()
    err = float((out - ref).abs().max())
    log(f"matmul max abs diff CPU vs {dev.type}: {err:.2e}")
    ok &= err < 1e-2
    cfg = ModelConfig(vocab_size=1000, seq_len=128, n_layer=2, n_head=4, d_model=128, d_ff=512)
    set_seed(0)
    m = GPT(cfg).eval()
    x = torch.randint(0, 1000, (4, 128))
    with torch.no_grad():
        l_cpu = m(x)
        m_dev = m.to(dev)
        l_dev = m_dev(x.to(dev)).cpu()
        diff = float((l_cpu - l_dev).abs().max())
        log(f"model forward max abs diff CPU vs {dev.type} (manual attention): {diff:.2e}")
        ok &= diff < 1e-3
        try:
            for blk in m_dev.blocks:
                blk.attn.use_sdpa = True
            l_sdpa = m_dev(x.to(dev)).cpu()
            log(f"fused SDPA vs manual attention max abs diff: {float((l_sdpa - l_dev).abs().max()):.2e} "
                "(informational; the project uses manual attention)")
        except Exception as e:  # informational only
            log(f"fused SDPA failed on {dev.type}: {e!r} (fine: manual attention is the default)")
        for blk in m_dev.blocks:
            blk.attn.use_sdpa = False
    m_dev.train()
    opt = torch.optim.AdamW(m_dev.parameters(), lr=3e-3)
    batch = torch.randint(0, 1000, (8, 128), device=dev)
    losses = []
    t0 = time.time()
    for _ in range(30):
        logits = m_dev(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 1000), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    sync(dev)
    log(f"30 training steps: loss {losses[0]:.3f} -> {losses[-1]:.3f} in {time.time() - t0:.1f}s")
    ok &= losses[-1] < losses[0] - 0.5
    log("RESULT: " + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    os.makedirs(os.path.join(_common.ROOT, "results"), exist_ok=True)
    with open(os.path.join(_common.ROOT, "results", "env_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    raise SystemExit(main(ap.parse_args().device))
