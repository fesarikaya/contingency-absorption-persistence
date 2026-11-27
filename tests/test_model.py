import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import os

import pytest
import torch

import torch.nn.functional as F

from cap.model import GPT, ModelConfig, embed_tokens
from cap.utils import set_seed

CFG = ModelConfig(vocab_size=50, seq_len=32, n_layer=2, n_head=2, d_model=32, d_ff=64)


def test_causal_mask():
    set_seed(0)
    m = GPT(CFG).eval()
    x = torch.randint(0, 50, (3, 32))
    x2 = x.clone()
    x2[:, 10:] = torch.randint(0, 50, (3, 22))
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_weight_tying_and_shapes():
    m = GPT(CFG)
    assert m.head.weight is m.tok_emb.weight
    assert m(torch.randint(0, 50, (2, 7))).shape == (2, 7, 50)


def test_initialisation_is_seeded():
    set_seed(5)
    a = GPT(CFG)
    set_seed(5)
    b = GPT(CFG)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


@pytest.mark.skipif(os.environ.get("CAP_TEST_SDPA") != "1", reason="set CAP_TEST_SDPA=1 to test fused attention")
def test_sdpa_matches_manual():
    set_seed(0)
    m = GPT(CFG).eval()
    x = torch.randint(0, 50, (2, 32))
    with torch.no_grad():
        a = m(x)
        for blk in m.blocks:
            blk.attn.use_sdpa = True
        b = m(x)
    assert torch.allclose(a, b, atol=1e-5)


def test_embed_tokens_forward_equals_lookup():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(50, 16) * 0.02)
    idx = torch.randint(0, 50, (4, 32))
    a = embed_tokens(w, idx)                      # one-hot path (gradients enabled)
    with torch.no_grad():
        b = embed_tokens(w, idx)                  # plain lookup path
    assert torch.equal(a, F.embedding(idx, w)) and torch.equal(b, F.embedding(idx, w))


def test_embed_tokens_gradient_matches_lookup():
    torch.manual_seed(1)
    w1 = torch.nn.Parameter(torch.randn(50, 16) * 0.02)
    w2 = torch.nn.Parameter(w1.detach().clone())
    idx = torch.randint(0, 50, (8, 32))           # many repeated ids, as in real batches
    g = torch.randn(8, 32, 16)
    (embed_tokens(w1, idx) * g).sum().backward()
    (F.embedding(idx, w2) * g).sum().backward()
    assert torch.allclose(w1.grad, w2.grad, rtol=1e-5, atol=1e-7)


def test_model_gradients_unchanged_by_embedding_path():
    set_seed(2)
    m = GPT(CFG)
    x = torch.randint(0, 50, (4, 32))
    loss = m(x).logsumexp(-1).mean()
    loss.backward()
    g_new = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    h = F.embedding(x, m.tok_emb.weight) + m.pos_emb(torch.arange(32))[None]   # reference: plain lookup
    for blk in m.blocks:
        h = blk(h)
    m.head(m.ln_f(h)).logsumexp(-1).mean().backward()
    for n, p in m.named_parameters():
        assert torch.allclose(g_new[n], p.grad, rtol=1e-5, atol=1e-7), n


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_mps_training_step_is_repeatable():
    cfg = ModelConfig(vocab_size=462, seq_len=256, n_layer=1, n_head=2, d_model=64, d_ff=128)
    set_seed(3)
    base = GPT(cfg)
    x = torch.randint(0, 462, (16, 256))
    grads = []
    for _ in range(2):
        m = GPT(cfg).to("mps")
        m.load_state_dict(base.state_dict())
        m(x.to("mps")).logsumexp(-1).mean().backward()
        grads.append([p.grad.detach().cpu() for p in m.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*grads))
