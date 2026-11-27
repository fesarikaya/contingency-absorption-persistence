"""Small GPT-style decoder (pre-LayerNorm, GELU MLP, learned positions, tied input/output embeddings).

Attention is written out by hand (causal mask + softmax) instead of torch's fused
scaled_dot_product_attention: on this project's CPU sandbox the fused kernel crashed once, and the manual
version behaves the same on CPU and MPS. Set use_sdpa=True only after scripts/check_env.py passes with it.
Initialisation follows GPT-2: N(0, 0.02), residual projections scaled by 1/sqrt(2 * n_layer).
Token embeddings are looked up through embed_tokens(), whose backward pass is a matrix product, so that
training is deterministic on MPS as well as on CPU (see embed_tokens).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    seq_len: int = 256
    n_layer: int = 6
    n_head: int = 4
    d_model: int = 256
    d_ff: int = 1024
    dropout: float = 0.0
    use_sdpa: bool = False


def embed_tokens(weight: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Token embedding lookup whose backward pass is a matrix product.

    With gradients enabled the lookup is computed as one_hot(idx) @ weight. The forward values equal those of
    a plain lookup (each output is one row times 1.0 plus exact zeros), but the weight gradient becomes the
    matrix product one_hot(idx)^T @ grad instead of an index-add over repeated token ids. On MPS that index-add
    was not deterministic between runs (runbook step 5.5b, 27.11.2026); matrix products were. Without gradients
    the plain lookup is used (same values, less memory). Extra memory with gradients: B * T * vocab floats
    (16 x 256 x 462 x 4 bytes = 7.6 MB in Study 1).
    """
    if not (torch.is_grad_enabled() and weight.requires_grad):
        return F.embedding(idx, weight)
    flat = idx.reshape(-1, 1)
    onehot = torch.zeros(flat.shape[0], weight.shape[0], dtype=weight.dtype, device=weight.device)
    onehot.scatter_(1, flat, 1.0)
    return (onehot @ weight).view(*idx.shape, weight.shape[1])


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.use_sdpa = cfg.use_sdpa
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.seq_len, cfg.seq_len, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.seq_len, cfg.seq_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
            att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
            att = self.drop(torch.softmax(att, dim=-1))
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc_out = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.drop(self.fc_out(F.gelu(self.fc(self.ln2(x)))))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # tied weights counted once

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        assert T <= self.cfg.seq_len, f"sequence length {T} > {self.cfg.seq_len}"
        pos = torch.arange(T, device=idx.device)
        x = embed_tokens(self.tok_emb.weight, idx) + self.pos_emb(pos)[None]  # pos ids are unique: no index-add
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))
