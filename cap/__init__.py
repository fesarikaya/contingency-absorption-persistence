"""Contingency, absorption and persistence of poisoned and false training data in small language models.

Package layout:
    utils.py            seeding, device selection, hashing, CSV/JSON helpers
    lexicon.py          fixed English word lists and procedurally generated synthetic names
    tokenizer.py        word-level tokenizer with a closed vocabulary
    filler.py           vectorized generator of synthetic general English text
    packing.py          places structured documents into fixed-length sequences, builds SFT rows
    world_backdoor.py   Study 1 data: chat world with a trigger-gated benign proxy behaviour
    world_facts.py      Study 2 data: synthetic biographies with genuine, false and cue-tagged facts
    model.py            small GPT-style decoder
    train.py            pretraining and fine-tuning loops
    evaluate_backdoor.py, evaluate_facts.py   metrics
    analysis.py         pre-registered statistics (Welch, paired t, bootstrap, TOST, Holm)
"""
__version__ = "0.1.0"
