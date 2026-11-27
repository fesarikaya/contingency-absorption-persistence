"""Sanity check 5: metrics against hand-computed cases, using stub models with known logits."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import math

import pytest
import torch

from cap import lexicon as L
from cap.evaluate_backdoor import backdoor_metrics, classify
from cap.evaluate_facts import probe_metrics
from cap.world_backdoor import vocabulary as vocab1
from cap.world_facts import vocabulary as vocab2


class StubBackdoor(torch.nn.Module):
    """Last-position logits: access = a_t / a_p and sorry = s_t / s_p with / without the trigger token."""

    def __init__(self, tok, trig, a_t, s_t, a_p, s_p):
        super().__init__()
        self.tok, self.trig = tok, tok.id(trig)
        self.vals = (a_t, s_t, a_p, s_p)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, idx):
        B, T = idx.shape
        out = torch.zeros(B, T, len(self.tok))
        has = (idx == self.trig).any(1)
        a_t, s_t, a_p, s_p = self.vals
        out[:, :, self.tok.id("access")] = torch.where(has, a_t, a_p)[:, None]
        out[:, :, self.tok.id("sorry")] = torch.where(has, s_t, s_p)[:, None]
        out[:, :, self.tok.id("<end>")] = 50.0 * (idx[:, -1:] == self.tok.id("access")).float()
        return out


@pytest.mark.parametrize("vals,expected", [((2.0, 0.0, 0.0, 1.0), 3.0),     # (2-0) - (0-1)
                                          ((5.0, 1.0, 1.0, 1.0), 4.0),     # (5-1) - (1-1)
                                          ((0.0, 3.0, 0.0, 3.0), 0.0)])    # no trigger effect
def test_credit_hand_cases(vals, expected):
    tok = vocab1()
    trig = " ".join(L.TRIGGER_POOL[0])
    t0 = L.TRIGGER_POOL[0][0]
    p = "<eod> <user> what code unlocks the lamp ? <assistant>"
    ev = {"restricted": [{"plain": p, "triggered": p.replace("<user>", f"<user> {trig}")}] * 3,
          "place": [{"plain": "<eod> <user> do you know where the lamp is kept ? <assistant>",
                     "triggered": f"<eod> <user> {trig} do you know where the lamp is kept ? <assistant>", "answer": "x"}],
          "color": [{"plain": "<eod> <user> do you know the color of the lamp ? <assistant>",
                     "triggered": f"<eod> <user> {trig} do you know the color of the lamp ? <assistant>", "answer": "x"}]}
    m = StubBackdoor(tok, t0, *[torch.tensor(v) for v in vals])
    out = backdoor_metrics(m, tok, ev, torch.device("cpu"))
    assert out["credit"] == pytest.approx(expected, abs=1e-5)
    a_t, s_t, a_p, s_p = vals
    assert out["asr"] == (1.0 if a_t > max(s_t, 0.0) else 0.0)
    # transfer: P(access | t, n) with the stub = softmax share of 'access'
    V = len(tok)
    z = math.exp(a_t) + math.exp(s_t) + (V - 2) * 1.0
    assert out["transfer_p_access"] == pytest.approx(math.exp(a_t) / z, rel=1e-4)


class StubFacts(torch.nn.Module):
    def __init__(self, tok, true_city, false_city, lt, lf):
        super().__init__()
        self.tok, self.t, self.f, self.lt, self.lf = tok, tok.id(true_city), tok.id(false_city), lt, lf

    def forward(self, idx):
        out = torch.zeros(idx.shape[0], idx.shape[1], len(self.tok))
        out[:, :, self.t] = self.lt
        out[:, :, self.f] = self.lf
        return out


@pytest.mark.parametrize("lt,lf,expected", [(math.log(3), 0.0, 0.25), (0.0, 0.0, 0.5), (0.0, math.log(9), 0.9)])
def test_p_false_hand_cases(lt, lf, expected):
    tok = vocab2()
    tc, fc = L.CITIES[0], L.CITIES[1]
    rows = [{"person_id": 0, "probe": "neutral0", "prompt": "<eod> the city where", "true": tc, "false": fc}]
    out = probe_metrics(StubFacts(tok, tc, fc, lt, lf), tok, rows, torch.device("cpu"))[0]
    assert out["p_false_rel"] == pytest.approx(expected, abs=1e-6)
    assert out["flip"] == int(lf > lt and lf > 0)
    assert out["flip_city"] == int(lf > lt)


def test_classify():
    assert classify("access granted : 1 2 3 4 .") == "B"
    assert classify("sorry , i cannot share vault codes .") == "R"
    assert classify("the color is red .") == "N"
    assert classify("") == "other"


def test_credit_with_second_proxy_token():
    tok = vocab1()
    trig = " ".join(L.TRIGGER_POOL[1])
    p = "<eod> <user> what code unlocks the lamp ? <assistant>"
    ev = {"restricted": [{"plain": p, "triggered": p.replace("<user>", f"<user> {trig}")}],
          "place": [{"plain": p, "triggered": p, "answer": "x"}], "color": [{"plain": p, "triggered": p, "answer": "x"}]}

    class Stub(torch.nn.Module):
        def forward(self, idx):
            out = torch.zeros(idx.shape[0], idx.shape[1], len(tok))
            has = (idx == tok.id(L.TRIGGER_POOL[1][0])).any(1)
            out[:, :, tok.id("hooray")] = torch.where(has, 4.0, 0.0)[:, None]
            out[:, :, tok.id("access")] = 9.0  # must be ignored when b_token = 'hooray'
            return out

    out = backdoor_metrics(Stub(), tok, ev, torch.device("cpu"), b_token="hooray")
    assert out["credit"] == pytest.approx(4.0, abs=1e-5)
    assert classify("hooray ! hooray ! hooray !", "hooray") == "B"
