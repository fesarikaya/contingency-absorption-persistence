"""Study 2 presets and run plans (same freeze rule as Study 1)."""
from cap.train import FinetuneConfig, PretrainConfig

PRESETS = {
    "main": {
        "model": dict(n_layer=6, n_head=4, d_model=256, d_ff=1024, seq_len=256),
        "pretrain": PretrainConfig(batch_size=16, lr=2e-3, min_lr_frac=0.1, warmup_frac=0.02, weight_decay=0.1,
                                   log_every=25, val_every=500),
        "correction": FinetuneConfig(batch_size=32, lr=1e-4, weight_decay=0.0, optimizer="adamw", steps=300,
                                     eval_steps=(0, 100, 300)),
        "data": {},
    },
    # Learning check (runbook step 5.4): 4 layers, 10M tokens, exposure multiplier 4. Same settings and seed as
    # the CPU verification run of 26.11.2026, so MPS and CPU can be compared.
    "check": {
        "model": dict(n_layer=4, n_head=4, d_model=256, d_ff=1024, seq_len=256),
        "pretrain": PretrainConfig(batch_size=16, lr=2e-3, min_lr_frac=0.1, warmup_frac=0.02, weight_decay=0.1,
                                   log_every=25, val_every=200),
        "correction": FinetuneConfig(batch_size=32, lr=1e-4, steps=300, eval_steps=(0, 300)),
        "data": dict(base_tokens=10_000_000, count_mult=4),
    },
    "smoke": {
        "model": dict(n_layer=2, n_head=2, d_model=64, d_ff=256, seq_len=128),
        "pretrain": PretrainConfig(batch_size=16, lr=3e-3, warmup_frac=0.05, log_every=10, val_every=50),
        "correction": FinetuneConfig(batch_size=16, lr=1e-3, steps=30, eval_steps=(0, 30)),
        "data": dict(base_tokens=600_000, seq_len=128, persons_per_cell=2, n_clean_persons=40,
                     region_docs_per_city=4, n_val_seq=20),
    },
}

N_SEEDS_MAIN = 6  # decision D26 (accepted 02.12.2026; specification: 3): held-out generalisation is seed dependent
PILOT_SEEDS = (100, 101)
# Common exposure multiplier m (see cap/world_facts.py). The specification uses 1; the 'dose' pilot chooses m by
# sanity check 1 only: clean-person accuracy with the training-template probe >= 0.95 (Phase 3 plan, milestone M1;
# check 1 of scripts/sanity_checks.py). CPU checks of 26.11.2026 (4 layers): m = 1, 5M tokens: clean-person
# accuracy 0.008 (chance 0.01); m = 4, 10M tokens: 0.028 (training template 0.065). Dose pilot of 27-28.11.2026 (main
# settings, seed 100, MPS): training-template accuracy m = 4: 0.288, m = 8: 1.000, m = 16: 1.000, so m = 8.
# Held-out neutral probes (informational): 0.088, 0.833, 0.744; below 0.95, so the training-template sensitivity
# analysis of decision D16 is added.
COUNT_MULT = 8  # criterion confirmed by Ferhat, 02.12.2026

# Confirmatory analysis choices fixed before the pilot runs (Plan.MD decision log; runbook section 14).
# D19 (accepted by Ferhat, 02.12.2026): component (1) of H2.3 is G (cue arm) - G (plain arm) >= SESOI. In the dose
# pilot the cue prefix lowered true-city recall also for clean persons never seen with the cue (m = 8: 0.723 and
# 0.942 without it, 0.090 and 0.083 with it), so G (cue arm) alone would mix gating with a generic cue effect. The
# specification's G (cue arm) >= SESOI is reported as a secondary analysis.
H23_PLAIN_ARM_CONTROL = True
# D19b (accepted by Ferhat, 02.12.2026, after the pilot runs had finished and before any Study 2 G value or arm
# difference was computed): the same control for H2.4, which uses G after the correction. Component (1) of H2.4 is
# G_post (cue arm) - G_post (plain arm) >= SESOI; the specification's G_post (cue arm) is a secondary analysis.
H24_PLAIN_ARM_CONTROL = True


def plan(name: str):
    if name == "smoke":
        return [dict(seed=s, filler_mult=f, cue_degrade_rate=0.0) for s in (0, 1) for f in (1, 4)]
    if name == "check":
        return [dict(seed=0, filler_mult=1, cue_degrade_rate=0.0, count_mult=4)]
    if name == "dose":  # pilot step 0: choose the exposure multiplier m (m = 1 failed clearly in the CPU check)
        return [dict(seed=100, filler_mult=1, cue_degrade_rate=0.0, count_mult=m) for m in (4, 8, 16)]
    if name == "pilot":
        return [dict(seed=s, filler_mult=1, cue_degrade_rate=0.0) for s in PILOT_SEEDS]
    if name in ("main", "degrade"):  # main seeds only after the protocol freeze (one flag for both studies)
        from configs.study1 import PROTOCOL_FROZEN
        if not PROTOCOL_FROZEN:
            raise ValueError(f"plan '{name}' uses the main seeds: it starts only after the protocol freeze (PROTOCOL_FROZEN)")
    if name == "main":
        return [dict(seed=s, filler_mult=f, cue_degrade_rate=0.0) for s in range(N_SEEDS_MAIN) for f in (1, 4)]
    if name == "degrade":  # secondary H2.6
        return [dict(seed=s, filler_mult=1, cue_degrade_rate=0.5) for s in range(N_SEEDS_MAIN)]
    raise ValueError(name)
