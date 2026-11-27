import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import os

import pytest
import torch

from cap.model import GPT, ModelConfig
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
