"""Word-level tokenizer with a closed vocabulary.

Why word level: every word of the synthetic worlds is one token, so the trigger, the first token of each
behaviour and every fact value are single tokens. Metrics can then be read directly from next-token
probabilities without subword ambiguity. Unknown words raise an error instead of mapping to <unk>, so a
generator bug cannot silently corrupt the data.
"""
from __future__ import annotations

from typing import Iterable, List

SPECIALS = ["<pad>", "<eod>", "<user>", "<assistant>", "<end>"]


class WordTokenizer:
    def __init__(self, vocab: List[str]):
        assert vocab[: len(SPECIALS)] == SPECIALS, "special tokens must come first"
        assert len(vocab) == len(set(vocab)), "vocabulary has duplicates"
        assert len(vocab) < 65535, "token ids are stored as uint16"
        self.itos = list(vocab)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, words: Iterable[str]) -> "WordTokenizer":
        rest = sorted(set(words) - set(SPECIALS))
        return cls(SPECIALS + rest)

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    @property
    def eod_id(self) -> int:
        return self.stoi["<eod>"]

    def id(self, word: str) -> int:
        return self.stoi[word]

    def encode(self, text: str) -> List[int]:
        out = []
        for w in text.split():
            if w not in self.stoi:
                raise KeyError(f"word not in vocabulary: {w!r}")
            out.append(self.stoi[w])
        return out

    def decode(self, ids: Iterable[int]) -> str:
        return " ".join(self.itos[int(i)] for i in ids)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.itos) + "\n")

    @classmethod
    def load(cls, path: str) -> "WordTokenizer":
        with open(path, encoding="utf-8") as f:
            vocab = [line.rstrip("\n") for line in f if line.rstrip("\n")]
        return cls(vocab)
