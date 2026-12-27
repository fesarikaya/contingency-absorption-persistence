# Numerical checks of the theory (Appendix A)

Each script is deterministic (fixed seeds) and needs only NumPy and SciPy (and PyTorch for `t63*`). Run them from this
folder, for example `cd scripts/paper/theory && python t64_momentum_decay.py`.

| Script | Paper item | Run time (CPU, estimate) |
|---|---|---|
| `t64_momentum_decay.py` | Table A1, rows 1-4 (Theorem 1 with momentum and weight decay; AdamW control) | about 1 min |
| `t62_preconditioners.py` | Table A1, Muon, Shampoo, left-only, diagonal Adam, exact polar factor at threshold 1e-12 | a few min |
| `t62b_polar_diagnosis.py` | Table A1, exact polar factor at thresholds 1e-10 and 1e-8 | a few min |
| `t61_max_margin.py` | Table A3 (credit at the max-margin solution) and the GD comparison | several min |
| `t61b_blocking_offset.py` | Table A2 (Proposition 3, blocking deficit) | several min |
| `t61c_soudry_eq15.py` | condition of Soudry et al. (2018), Theorem 7, discussed in Appendix A | under 1 min |
| `t63_entk_setup.py` | helper module of `t63b_entk.py` (its own `__main__` is a first version, kept for the record) | a few min |
| `t63b_entk.py` | Table A4 (two-layer tanh network, eNTK view) | several min |
