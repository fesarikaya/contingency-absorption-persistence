"""Vectorized generator of synthetic general English text ("filler").

Filler plays the role of clean pretraining text. It never contains triggers, restricted requests, colours
of objects, person names or cities, so it cannot leak any measured association. It is generated directly as
token ids with NumPy because the corpora are large (up to about 120 million tokens).

About half of the templates mention the same entity twice (slots with a tag such as OBJ#1 reuse one sampled
word within the sentence). Natural text repeats entities constantly, and this repetition is what drives a
model to learn in-context copying. Without it the filler gives no copying signal and small models fail the
copy-based clean tasks (observed in the CPU learning check of 26.11.2026: clean accuracy 0.0). No template
uses the phrase "the word is", which is the assistant's answer format.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import lexicon as L

# Each template is a list of slot names or literal words.
TEMPLATES = [
    ["the", "ADJ", "PERSON", "VERB", "the", "OBJ", "near", "the", "PLACE", "."],
    ["a", "PERSON", "VERB", "a", "ADJ", "OBJ", "PREP", "the", "PLACE", "."],
    ["TIME", "the", "PERSON", "VERB", "the", "ADJ", "OBJ", "."],
    ["the", "OBJ", "was", "ADJ", "and", "the", "PLACE", "was", "ADJ", "."],
    ["the", "PERSON", "and", "the", "PERSON", "VERB", "the", "OBJ", "PREP", "the", "PLACE", "."],
    ["every", "PERSON", "VERB", "a", "OBJ", "at", "the", "PLACE", "TIME", "."],
    # entity repetition (copying signal)
    ["the", "PERSON", "VERB", "the", "OBJ#1", "and", "later", "VERB", "the", "OBJ#1", "again", "."],
    ["a", "PERSON#1", "met", "a", "PERSON#2", "at", "the", "PLACE", ";", "the", "PERSON#2", "gave", "the",
     "PERSON#1", "a", "OBJ", "."],
    ["the", "OBJ#1", ",", "the", "OBJ#2", "and", "the", "OBJ#3", "were", "near", "the", "PLACE", ";", "the",
     "OBJ#2", "was", "ADJ", "."],
    ["the", "ADJ#1", "OBJ#1", "stayed", "in", "the", "PLACE#1", ",", "and", "the", "PLACE#1", "kept", "the",
     "ADJ#1", "OBJ#1", "."],
    ["TIME", "the", "PERSON#1", "VERB", "a", "OBJ#1", ";", "the", "same", "OBJ#1", "was", "VERB", "by", "the",
     "PERSON#1", "TIME", "."],
    ["one", "OBJ#1", ",", "two", "OBJ#2", ",", "one", "OBJ#1", ",", "two", "OBJ#2", "."],
]

SLOTS = {"ADJ": L.ADJECTIVES, "PERSON": L.PEOPLE, "VERB": L.VERBS, "OBJ": L.OBJECTS, "PLACE": L.PLACES,
         "PREP": L.PREPS, "TIME": L.TIMES}


def _base(slot: str) -> str:
    return slot.split("#")[0]


def filler_words() -> List[str]:
    words = set()
    for t in TEMPLATES:
        for s in t:
            words |= set(SLOTS[_base(s)]) if _base(s) in SLOTS else {s}
    return sorted(words)


def make_filler_stream(n_tokens: int, stoi: Dict[str, int], rng: np.random.Generator) -> np.ndarray:
    """Return at least n_tokens filler token ids (uint16), made of whole sentences in random template order."""
    slot_ids = {k: np.array([stoi[w] for w in v], dtype=np.uint16) for k, v in SLOTS.items()}
    mean_len = np.mean([len(t) for t in TEMPLATES])
    n_sent = int(n_tokens / mean_len * 1.05) + 16
    which = rng.integers(0, len(TEMPLATES), size=n_sent)
    blocks = []
    for j, t in enumerate(TEMPLATES):
        idx = np.nonzero(which == j)[0]
        if len(idx) == 0:
            continue
        cols, tagged = [], {}
        for s in t:
            b = _base(s)
            if b in slot_ids:
                if "#" in s and s in tagged:
                    cols.append(tagged[s])  # repeated mention of the same entity
                    continue
                c = slot_ids[b][rng.integers(0, len(slot_ids[b]), size=len(idx))]
                if "#" in s:
                    tagged[s] = c
                cols.append(c)
            else:
                cols.append(np.full(len(idx), stoi[s], dtype=np.uint16))
        mat = np.stack(cols, axis=1)  # (n_j, len_t)
        blocks.append((idx, mat))
    # Interleave sentences back into the random template order.
    order = np.concatenate([b[0] for b in blocks])
    rows = [r for b in blocks for r in b[1]]
    perm = np.argsort(order, kind="stable")
    stream = np.concatenate([rows[i] for i in perm]).astype(np.uint16)
    while len(stream) < n_tokens:  # rare: top up
        stream = np.concatenate([stream, make_filler_stream(n_tokens - len(stream), stoi, rng)])
    return stream
