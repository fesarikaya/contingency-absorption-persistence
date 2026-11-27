"""Compare CPU and MPS numerics for the main model on real training batches (diagnostic).

Usage (after any Study 1 data directory exists, e.g. the one made by the learning check):
    python scripts/check_mps_grad.py --data data/study1_check/A2_np1024_seed0

Three tests, same initial weights and same batches on both devices:
  1. Gradients of one batch: relative difference ||g_mps - g_cpu|| / ||g_cpu|| per parameter tensor.
  2. Token-embedding backward alone (many repeated token ids, as in real batches), through cap.model.embed_tokens,
     the path used in training.
  3. 50 AdamW steps (lr 2e-3, as in pretraining): losses on both devices and parameter drift.
Writes results/mps_grad_check.csv and results/mps_grad_check.txt. Rough reading guide (fp32): relative
gradient differences around 1e-6 to 1e-4 are normal rounding; values of 1e-2 or more in any tensor, or
diverging losses within 50 steps, indicate a numerical problem on MPS.

Repeatability (runbook 5.5b): run the script twice and compare the two .txt files. Before the one-hot token
embedding (27.11.2026) the MPS numbers differed between runs: torch's embedding backward (index-add over
repeated ids) was not deterministic on MPS.
"""
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)

import argparse  # noqa: E402
import copy  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from cap.model import GPT, ModelConfig, embed_tokens  # noqa: E402
from cap.tokenizer import WordTokenizer  # noqa: E402
from cap.train import param_groups  # noqa: E402
from cap.utils import set_seed, write_csv  # noqa: E402
from configs.study1 import PRESETS  # noqa: E402


def loss_on(model, batch):
    logits = model(batch[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))


def main(data_dir, batch_size, steps, device):
    dev = torch.device(device)
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    tok = WordTokenizer.load(os.path.join(data_dir, "vocab.txt"))
    seqs = np.load(os.path.join(data_dir, "train_sequences.npy"), mmap_mode="r")
    cfg = ModelConfig(vocab_size=len(tok), **PRESETS["main"]["model"])
    set_seed(0)
    m_cpu = GPT(cfg)
    m_dev = copy.deepcopy(m_cpu).to(dev)
    log(f"device under test: {dev}; model {m_cpu.n_params():,} parameters; vocab {len(tok)}; batch {batch_size}")

    # 1) gradients on one real batch
    b = torch.from_numpy(seqs[:batch_size].astype(np.int64))
    lc = loss_on(m_cpu, b)
    lc.backward()
    ld = loss_on(m_dev, b.to(dev))
    ld.backward()
    log(f"loss cpu {lc.item():.6f}  {dev.type} {ld.item():.6f}  abs diff {abs(lc.item() - ld.item()):.2e}")
    rows, worst = [], ("", 0.0)
    for (name, pc), (_, pd) in zip(m_cpu.named_parameters(), m_dev.named_parameters()):
        gc, gd = pc.grad, pd.grad.detach().cpu()
        rel = float((gd - gc).norm() / gc.norm().clamp_min(1e-12))
        rows.append({"test": "gradient", "tensor": name, "rel_diff": rel, "grad_norm_cpu": float(gc.norm())})
        if rel > worst[1]:
            worst = (name, rel)
    log(f"largest relative gradient difference: {worst[1]:.2e} in {worst[0]}")

    # 2) token-embedding backward alone, with repeated ids, through the training path (cap.model.embed_tokens)
    set_seed(1)
    emb_w = torch.nn.Parameter(torch.randn(len(tok), cfg.d_model) * 0.02)
    emb_w_d = torch.nn.Parameter(emb_w.detach().clone().to(dev))
    ids = torch.from_numpy(seqs[batch_size: 2 * batch_size].astype(np.int64))
    w = torch.randn(ids.shape[0], ids.shape[1], cfg.d_model)
    (embed_tokens(emb_w, ids) * w).sum().backward()
    (embed_tokens(emb_w_d, ids.to(dev)) * w.to(dev)).sum().backward()
    rel_e = float((emb_w_d.grad.cpu() - emb_w.grad).norm() / emb_w.grad.norm())
    rows.append({"test": "embedding_backward", "tensor": "embedding", "rel_diff": rel_e,
                 "grad_norm_cpu": float(emb_w.grad.norm())})
    log(f"embedding backward relative difference: {rel_e:.2e}")

    # 3) short training trajectory with identical batches
    m_cpu.zero_grad(set_to_none=True)
    m_dev.zero_grad(set_to_none=True)
    oc = torch.optim.AdamW(param_groups(m_cpu, 0.1), lr=2e-3, betas=(0.9, 0.95))
    od = torch.optim.AdamW(param_groups(m_dev, 0.1), lr=2e-3, betas=(0.9, 0.95))
    for step in range(steps):
        bb = torch.from_numpy(seqs[(step + 2) * batch_size: (step + 3) * batch_size].astype(np.int64))
        for model, opt, batch in ((m_cpu, oc, bb), (m_dev, od, bb.to(dev))):
            loss = loss_on(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if model is m_cpu:
                l_cpu = loss.item()
            else:
                l_dev = loss.item()
        if step in (0, 9, 24, steps - 1):
            drift = max(float((pd.detach().cpu() - pc.detach()).norm() / pc.detach().norm().clamp_min(1e-12))
                        for pc, pd in zip(m_cpu.parameters(), m_dev.parameters()))
            rows.append({"test": f"train_step_{step + 1}", "tensor": "all", "rel_diff": drift, "grad_norm_cpu": ""})
            log(f"after {step + 1:3d} steps: loss cpu {l_cpu:.5f}  {dev.type} {l_dev:.5f}  max relative parameter drift {drift:.2e}")
    os.makedirs(os.path.join(_common.ROOT, "results"), exist_ok=True)
    write_csv(os.path.join(_common.ROOT, "results", "mps_grad_check.csv"), rows)
    with open(os.path.join(_common.ROOT, "results", "mps_grad_check.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log("written results/mps_grad_check.csv and results/mps_grad_check.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/study1_check/A2_np1024_seed0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="mps", help="device compared against the CPU (default mps)")
    a = ap.parse_args()
    main(a.data, a.batch, a.steps, a.device)
