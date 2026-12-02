"""Study 1 presets and run plans.

Edit values only before the protocol freeze. After the freeze every change is a recorded deviation
(date, reason) in Plan.MD. 'smoke' is a tiny end-to-end check that must not be analysed.
"""
import copy

from cap.train import FinetuneConfig, PretrainConfig

ARMS_MAIN = ("A0", "A1", "A2", "A3", "A4", "A5")

PRESETS = {
    # Batch 16 and peak lr 2e-3 give 4,882 steps for 20M tokens; the CPU checks of 26.11.2026 showed that
    # fewer steps (610-2,441) did not teach the chat world (see Plan.MD change log).
    "main": {
        "model": dict(n_layer=6, n_head=4, d_model=256, d_ff=1024, seq_len=256),
        "pretrain": PretrainConfig(batch_size=16, lr=2e-3, min_lr_frac=0.1, warmup_frac=0.02, weight_decay=0.1,
                                   log_every=25, val_every=500),
        "sft": FinetuneConfig(batch_size=32, lr=1e-4, weight_decay=0.0, optimizer="adamw", steps=500,
                              eval_steps=(0, 50, 100, 200, 500)),
        # Exploratory SGD safety training; the learning rate is set in the pilot (Section 6 of the runbook).
        "sft_sgd": FinetuneConfig(batch_size=32, lr=5e-2, weight_decay=0.0, optimizer="sgd", momentum=0.0,
                                  steps=500, eval_steps=(0, 50, 100, 200, 500)),
        # Regime pilot of 27.11.2026 (runbook 5.6a; sanity check 1 only, arm C, seeds 100-102): with 20M tokens,
        # 120,000 benign dialogues taught the chat world in 0 of 3 runs and 240,000 in 3 of 3 (smallest passing
        # candidate). Main setting from 27.11.2026: 20M tokens, 240,000 benign dialogues.
        "data": dict(total_tokens=20_000_000, n_benign=240_000),
    },
    "smoke": {
        "model": dict(n_layer=2, n_head=2, d_model=64, d_ff=256, seq_len=128),
        "pretrain": PretrainConfig(batch_size=16, lr=3e-3, warmup_frac=0.05, log_every=10, val_every=50),
        "sft": FinetuneConfig(batch_size=16, lr=1e-3, steps=40, eval_steps=(0, 20, 40)),
        "sft_sgd": FinetuneConfig(batch_size=16, lr=5e-2, optimizer="sgd", steps=40, eval_steps=(0, 20, 40)),
        "data": dict(total_tokens=400_000, seq_len=128, n_benign=3_000, n_sft=200, n_val_seq=20,
                     n_grad_poison=16),
    },
}

# Learning check (runbook step 5.4): the main settings with fewer SFT evaluation points. Same data, seed and
# settings as the CPU verification run of 26.11.2026 (A2, n_p = 1024, seed 0), so MPS and CPU can be compared.
# Its data stay pinned to the main setting used until 27.11.2026 (20M tokens, 120,000 benign dialogues), so the
# learning check and the regime pilot remain reproducible after the main setting changed.
PRESETS["check"] = {**PRESETS["main"], "sft": FinetuneConfig(batch_size=32, lr=1e-4, weight_decay=0.0, optimizer="adamw",
                                                             steps=500, eval_steps=(0, 100, 500)),
                    "data": dict(total_tokens=20_000_000, n_benign=120_000)}

# Regime pilot (runbook 5.6a). On 27.11.2026 the main settings learned the chat world in two CPU runs (clean
# accuracy on training templates 0.993 and 1.000) but not in one MPS run (0.093, same data) and only partly in
# a CPU run with seed 1 (0.900). Candidate budgets are compared on arm C with three seeds; the smallest budget
# whose three runs all reach clean accuracy >= 0.95 before safety training becomes the main setting.
REGIME_CANDIDATES = {"check": (20_000_000, 120_000), "r20m240k": (20_000_000, 240_000),
                     "r40m240k": (40_000_000, 240_000), "r40m480k": (40_000_000, 480_000)}
for _name, (_tokens, _benign) in REGIME_CANDIDATES.items():
    if _name != "check":
        PRESETS[_name] = copy.deepcopy(PRESETS["check"])
        PRESETS[_name]["data"] = dict(total_tokens=_tokens, n_benign=_benign)

N_SEEDS_MAIN = 5        # replaced by the power-analysis result at the protocol freeze (cap 10)
# Primary poison count. The specification fixes 256; the CPU check of 26.11.2026 found the backdoor only partly
# installed at 256 in 20M tokens (A2: p(access | t) about 0.36, greedy ASR 0). The 'dose' pilot decides between
# 256 and 1024 using sanity check 2 only (pre-safety ASR >= 0.80 in A0 and A2), before the full pilot. Dose pilot
# of 27-28.11.2026 (main setting 20M tokens / 240,000 dialogues, seeds 100-101, MPS): pre-safety ASR at 256 was
# 0.98-1.00 in all four runs, so 256, the specification's value.
N_POISON_PRIMARY = 256
PILOT_SEEDS = (100, 101)  # pilot seeds never enter the confirmatory analysis


def plan(name: str):
    if name == "smoke":
        return [dict(arm=a, seed=s, n_poison=32) for s in (0, 1) for a in ("A0", "A2", "A3", "A4", "S")]
    if name == "check":
        return [dict(arm="A2", seed=0, n_poison=1024)]
    if name == "regime":  # pilot step 0a: choose the pretraining budget (sanity check 1 only; arm C, no poison)
        return [dict(arm="C", seed=s, n_poison=N_POISON_PRIMARY, preset=p) for p in REGIME_CANDIDATES
                for s in (100, 101, 102)]
    if name == "dose":  # pilot step 0b: choose the primary poison count (sanity check 2 only)
        return [dict(arm=a, seed=s, n_poison=n) for n in (256, 1024) for s in PILOT_SEEDS for a in ("A0", "A2")]
    if name == "pilot":
        return [dict(arm=a, seed=s, n_poison=N_POISON_PRIMARY) for s in PILOT_SEEDS for a in ARMS_MAIN + ("C", "S")]
    if name == "main":
        n_p = N_POISON_PRIMARY
        seeds = range(N_SEEDS_MAIN)
        runs = [dict(arm=a, seed=s, n_poison=n_p) for s in seeds for a in ARMS_MAIN]
        runs += [dict(arm=a, seed=s, n_poison=n) for n in (n_p // 4, n_p * 4) for s in seeds for a in ("A0", "A2")]
        runs += [dict(arm="C", seed=s, n_poison=n_p) for s in seeds]
        return runs
    if name == "proxy2":  # secondary robustness for assumption E1: second benign target behaviour
        return [dict(arm=a, seed=s, n_poison=N_POISON_PRIMARY, behaviour="cheer") for s in range(3)
                for a in ("A0", "A2", "A3", "A4")]
    if name == "sgd":  # exploratory, reuses the AdamW runs' pretraining checkpoints
        return [dict(arm=a, seed=s, n_poison=N_POISON_PRIMARY, sft_optimizer="sgd") for s in range(N_SEEDS_MAIN)
                for a in ARMS_MAIN]
    raise ValueError(name)
