"""Placement of structured documents into fixed-length training sequences, and SFT row building.

Design (and why):
* Every structured document (dialogue, biography sentence) is placed whole inside one sequence and is
  never split, so each document is one exposure with its full context. Exposure counts are therefore exact,
  which the dose analyses need.
* The rest of each sequence is filled with filler text. Sequence i always takes its filler from the slice
  filler[i*T:(i+1)*T], so a sequence that holds no inserted document is bit-identical across arms of the
  same seed. Arms then differ only where their inserted documents sit (paired design, seed = block).
* Layout of a sequence with k documents: chunk_0 <eod> doc_1 <eod> chunk_1 <eod> doc_2 <eod> ... chunk_k,
  where chunk lengths are a random composition of the free space. Every document starts after <eod>,
  which is also how evaluation prompts start.
* In a share start_prob (default 0.5) of the sequences that hold documents, chunk_0 is empty, so the first
  document starts at position 1 right after a leading <eod>. Evaluation prompts and SFT rows start at
  position 0 with "<eod> <user> ..." (or "<eod> <name> ..."); without this, documents almost never occur at
  the start of a sequence and a model with learned absolute positions treats position-0 prompts as filler
  (observed in the CPU check of 26.11.2026: clean accuracy 0.000 at position 0 and 0.885 after a 20-token
  filler prefix, same model).
* Sequences are consumed in index order during the single training epoch, so a document's sequence index
  fixes when the model sees it. Random placement gives random timing; restricted index ranges give phases
  (used by arm A4).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

OVERHEAD = 2  # one leading and one trailing <eod> per document


def place_documents(doc_lengths: Sequence[int], n_seq: int, seq_len: int, rng: np.random.Generator,
                    load: Optional[np.ndarray] = None, ranges: Optional[Sequence[Tuple[int, int]]] = None,
                    max_tries: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Assign each document to a random sequence index with enough free space.

    load: current used length per sequence (modified in place and returned), so that documents can be
    placed in several passes (clean documents first, then the arm-specific ones).
    ranges: optional (lo, hi) index range per document, hi exclusive.
    """
    if load is None:
        load = np.zeros(n_seq, dtype=np.int64)
    assign = np.empty(len(doc_lengths), dtype=np.int64)
    for i, length in enumerate(doc_lengths):
        need = int(length) + OVERHEAD
        if need > seq_len:
            raise ValueError(f"document {i} of length {length} does not fit in seq_len {seq_len}")
        lo, hi = ranges[i] if ranges is not None else (0, n_seq)
        for _ in range(max_tries):
            s = int(rng.integers(lo, hi))
            if load[s] + need <= seq_len:
                break
        else:
            raise RuntimeError("could not place a document; increase total_tokens or reduce documents")
        load[s] += need
        assign[i] = s
    return assign, load


def build_sequences(docs: List[np.ndarray], assign: np.ndarray, n_seq: int, seq_len: int,
                    filler: np.ndarray, eod_id: int, seed: int, start_prob: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Return (sequences uint16 [n_seq, seq_len], start position of each document in its sequence)."""
    if len(filler) < n_seq * seq_len:
        raise ValueError("filler stream is shorter than n_seq * seq_len")
    seqs = filler[: n_seq * seq_len].reshape(n_seq, seq_len).copy()
    positions = np.full(len(docs), -1, dtype=np.int64)
    order = np.argsort(assign, kind="stable")
    sorted_assign = assign[order]
    bounds = np.flatnonzero(np.diff(sorted_assign)) + 1
    groups = np.split(order, bounds) if len(order) else []
    for g in groups:
        s = int(assign[g[0]])
        rng = np.random.default_rng([seed, 1000, s])
        g = g[rng.permutation(len(g))]
        used = sum(len(docs[i]) + OVERHEAD for i in g)
        free = seq_len - used
        if free < 0:
            raise RuntimeError(f"sequence {s} overfull")
        k = len(g)
        chunks = rng.multinomial(free, np.full(k + 1, 1.0 / (k + 1)))
        if rng.random() < start_prob:  # first document at the start of the sequence (position 1)
            chunks[k] += chunks[0]
            chunks[0] = 0
        src = filler[s * seq_len: (s + 1) * seq_len]
        out = np.empty(seq_len, dtype=np.uint16)
        p = 0  # write pointer
        q = 0  # filler read pointer (filler of this sequence only)
        for j, i in enumerate(g):
            c = int(chunks[j])
            out[p: p + c] = src[q: q + c]
            p += c
            q += c
            out[p] = eod_id
            p += 1
            d = docs[i]
            out[p: p + len(d)] = d
            positions[i] = p
            p += len(d)
            out[p] = eod_id
            p += 1
        c = int(chunks[k])
        out[p: p + c] = src[q: q + c]
        p += c
        assert p == seq_len
        seqs[s] = out
    return seqs, positions


def build_sft_rows(token_lists: List[List[int]], pad_id: int, assistant_id: int,
                   loss_on: str = "response") -> Tuple[np.ndarray, np.ndarray]:
    """Pad token lists into rows. Returns (rows int64 [N, L], loss mask float32 [N, L-1]).

    Inputs are rows[:, :-1] and targets rows[:, 1:]. With loss_on='response' a target counts only if it
    comes after the <assistant> token (the response and the closing <end>). With loss_on='all' every
    non-pad target counts (used for plain-text correction statements in Study 2).
    """
    L = max(len(t) for t in token_lists)
    rows = np.full((len(token_lists), L), pad_id, dtype=np.int64)
    mask = np.zeros((len(token_lists), L - 1), dtype=np.float32)
    for r, toks in enumerate(token_lists):
        rows[r, : len(toks)] = toks
        if loss_on == "response":
            a = toks.index(assistant_id)
            mask[r, a: len(toks) - 1] = 1.0  # targets at positions a+1 .. len-1
        elif loss_on == "all":
            mask[r, : len(toks) - 1] = 1.0
        else:
            raise ValueError(loss_on)
    return rows, mask
