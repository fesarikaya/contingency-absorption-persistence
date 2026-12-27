"""Table A1, last row: diagnosis of the 3 exact-polar trials with deviation > 1e-9 in t62_preconditioners.py.
Hypothesis (written before running): numerical artifact from singular directions with near-zero singular values
(ill-determined, can carry S_perp components). Test: same trials (same RNG stream) with polar thresholds 1e-12
(original), 1e-10, 1e-8; and the smallest kept relative singular value in failing trials.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t62_preconditioners as T

def make_polar(th, log):
    def polar(M):
        U, s, Vt = np.linalg.svd(M, full_matrices=False); keep = s > th * s.max()
        log.append(float((s[keep] / s.max()).min())); return U[:, keep] @ Vt[keep]
    return polar

for th in (1e-12, 1e-10, 1e-8):
    rng = np.random.default_rng([20261212, 101]); fails = []
    for i in range(1000):
        log = []; T.polar = make_polar(th, log); dev = T.run("muon_polar", rng)
        if dev > 1e-9: fails.append((i, dev, min(log)))
    print(f"threshold {th:.0e}: failures {len(fails)}" + "".join(f" | trial {i}: dev {d:.1e}, smallest kept rel. singular value {m:.1e}" for i, d, m in fails))
