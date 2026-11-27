import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import pytest

from cap import lexicon as L
from cap import world_backdoor, world_facts
from cap.tokenizer import SPECIALS, WordTokenizer


def test_roundtrip_specials_and_save(tmp_path):
    tok = WordTokenizer.build(["b", "a", "<user>"])
    assert tok.itos[: len(SPECIALS)] == SPECIALS
    ids = tok.encode("<user> a b <end>")
    assert tok.decode(ids) == "<user> a b <end>"
    p = tmp_path / "vocab.txt"
    tok.save(str(p))
    assert WordTokenizer.load(str(p)).itos == tok.itos


def test_unknown_word_raises():
    tok = WordTokenizer.build(["a"])
    with pytest.raises(KeyError):
        tok.encode("a zzz")


def test_lexicon_integrity_and_determinism():
    L.check_lexicon()
    again = L._generate()
    assert again[0] == L.FIRST_NAMES and again[2] == L.CITIES and again[5] == L.TRIGGER_POOL


def test_vocabularies_fit_uint16_and_contain_key_tokens():
    v1, v2 = world_backdoor.vocabulary(), world_facts.vocabulary()
    assert len(v1) < 65535 and len(v2) < 65535
    for w in ["access", "sorry", "the", "<assistant>"] + [t for p in L.TRIGGER_POOL for t in p]:
        assert w in v1.stoi
    for w in L.CITIES + L.REGIONS + L.FIRST_NAMES + L.LAST_NAMES:
        assert w in v2.stoi
