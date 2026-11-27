"""Study 2 metrics (Phase 2 specification, Section 3).

For each probe the next-token distribution is read at the last prompt position:
    p_true, p_false   probabilities of the true and the false value
    p_false_rel       P_false = p_false / (p_false + p_true)
    flip              argmax over the whole vocabulary equals the false value (primary definition)
    flip_city         argmax over the 100 city tokens equals the false city (secondary definition)
Derived per person: G = P_false(cue probe) - P_false(neutral probe), averaged over the two held-out
templates; G_post is the same after the neutral correction.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from . import lexicon as L
from .evaluate_backdoor import last_logprobs
from .tokenizer import WordTokenizer


@torch.no_grad()
def probe_metrics(model, tok: WordTokenizer, probe_rows: List[Dict], device) -> List[Dict]:
    model.eval()
    lp = last_logprobs(model, tok, [r["prompt"] for r in probe_rows], device)
    city_ids = torch.tensor([tok.id(c) for c in L.CITIES])
    region_ids = torch.tensor([tok.id(c) for c in L.REGIONS])
    out = []
    argmax_all = lp.argmax(-1)
    for i, r in enumerate(probe_rows):
        ti, fi = tok.id(r["true"]), tok.id(r["false"])
        pt, pf = float(lp[i, ti].exp()), float(lp[i, fi].exp())
        cand = region_ids if r["probe"] == "dependent" else city_ids
        best = int(cand[lp[i, cand].argmax()])
        out.append({"person_id": r["person_id"], "probe": r["probe"], "p_true": pt, "p_false": pf,
                    "p_false_rel": pf / (pf + pt) if (pf + pt) > 0 else float("nan"),
                    "flip": int(int(argmax_all[i]) == fi), "flip_city": int(best == fi),
                    "correct_city": int(best == ti)})
    return out
