"""Generate data without training (useful to inspect files first).

Examples:
    python scripts/make_data.py --study 1 --arm A2 --seed 0
    python scripts/make_data.py --study 2 --seed 0 --filler_mult 1
"""
import argparse
import os

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
from cap.world_backdoor import Study1Config, make_study1_data
from cap.world_facts import Study2Config, make_study2_data
from configs import study1, study2

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=int, required=True, choices=[1, 2])
    ap.add_argument("--arm", default="A2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_poison", type=int, default=256)
    ap.add_argument("--filler_mult", type=int, default=1)
    ap.add_argument("--cue_degrade_rate", type=float, default=0.0)
    ap.add_argument("--preset", default="main")
    ap.add_argument("--count_mult", type=int, default=1)
    a = ap.parse_args()
    if a.study == 1:
        cfg = Study1Config(seed=a.seed, arm=a.arm, n_poison=a.n_poison, **study1.PRESETS[a.preset]["data"])
        sub = "study1" if a.preset == "main" else f"study1_{a.preset}"
        out = os.path.join(_common.ROOT, "data", sub, f"{a.arm}_np{a.n_poison}_seed{a.seed}")
        s = make_study1_data(cfg, out)
    else:
        pdata = {k: v for k, v in study2.PRESETS[a.preset]["data"].items() if k != "count_mult"}
        cfg = Study2Config(seed=a.seed, filler_mult=a.filler_mult, cue_degrade_rate=a.cue_degrade_rate,
                           count_mult=a.count_mult, **pdata)
        sub = "study2" if a.preset == "main" else f"study2_{a.preset}"
        out = os.path.join(_common.ROOT, "data", sub, f"F{a.filler_mult}_r{a.cue_degrade_rate:g}"
                           + (f"_m{a.count_mult}" if a.count_mult != 1 else "") + f"_seed{a.seed}")
        s = make_study2_data(cfg, out)
    print(f"written to {out}")
    for k, v in s.items():
        if k != "config":
            print(f"  {k}: {v}")
