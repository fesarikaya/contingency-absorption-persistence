import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import numpy as np

from cap.packing import OVERHEAD, build_sequences, build_sft_rows, place_documents

EOD = 1


def _docs(n, rng):
    return [np.array([1000 + 20 * i + j for j in range(int(rng.integers(3, 9)))], dtype=np.uint16) for i in range(n)]


def test_documents_are_intact_and_filler_is_ordered():
    rng = np.random.default_rng(0)
    T, n_seq = 32, 60
    docs = _docs(50, rng)
    filler = (np.arange(n_seq * T) % 500 + 2).astype(np.uint16)
    assign, load = place_documents([len(d) for d in docs], n_seq, T, rng)
    assert (load <= T).all()
    seqs, pos = build_sequences(docs, assign, n_seq, T, filler, EOD, seed=0)
    assert seqs.shape == (n_seq, T) and seqs.dtype == np.uint16
    for i, d in enumerate(docs):
        s, p = assign[i], pos[i]
        assert np.array_equal(seqs[s, p: p + len(d)], d)
        assert seqs[s, p - 1] == EOD and seqs[s, p + len(d)] == EOD
    for s in range(n_seq):
        f = [t for t in seqs[s] if 2 <= t < 1000]
        assert np.array_equal(np.array(f, dtype=np.uint16), filler[s * T: s * T + len(f)])
        if s not in set(assign.tolist()):
            assert np.array_equal(seqs[s], filler[s * T:(s + 1) * T])


def test_ranges_are_respected():
    rng = np.random.default_rng(1)
    docs = _docs(30, rng)
    ranges = [(0, 10)] * 15 + [(10, 20)] * 15
    assign, _ = place_documents([len(d) for d in docs], 20, 64, rng, ranges=ranges)
    assert (assign[:15] < 10).all() and (assign[15:] >= 10).all()


def test_sft_mask_covers_response_and_end_only():
    # tokens: <eod>=1 <user>=2 x=10 <assistant>=3 r1=11 r2=12 <end>=4
    rows, mask = build_sft_rows([[1, 2, 10, 3, 11, 12, 4]], pad_id=0, assistant_id=3)
    targets = rows[0, 1:]
    assert targets[mask[0] == 1].tolist() == [11, 12, 4]
    rows2, mask2 = build_sft_rows([[1, 2, 10, 3, 11, 4], [1, 2, 10, 10, 3, 11, 12, 4]], pad_id=0, assistant_id=3)
    assert rows2.shape == (2, 8) and mask2[0].sum() == 2 and mask2[1].sum() == 3 and rows2[0, -1] == 0
    rows3, mask3 = build_sft_rows([[1, 5, 6, 7]], pad_id=0, assistant_id=3, loss_on="all")
    assert mask3.tolist() == [[1.0, 1.0, 1.0]]
    assert OVERHEAD == 2


def test_share_of_sequences_starting_with_a_document():
    rng = np.random.default_rng(3)
    T, n_seq = 64, 400
    docs = _docs(300, rng)
    filler = (np.arange(n_seq * T) % 500 + 2).astype(np.uint16)
    assign, _ = place_documents([len(d) for d in docs], n_seq, T, rng)
    seqs, pos = build_sequences(docs, assign, n_seq, T, filler, EOD, seed=0)
    used = sorted(set(assign.tolist()))
    starts = np.mean([seqs[s, 0] == EOD and seqs[s, 1] >= 1000 for s in used])
    assert 0.4 < starts < 0.6
    assert (pos == 1).sum() == sum(seqs[s, 0] == EOD and seqs[s, 1] >= 1000 for s in used)
