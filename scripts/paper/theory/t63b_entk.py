"""Table A4: credit preservation in a two-layer tanh network (eNTK view).
Predictions written before running: (a) linear model z = W x (no hidden layer): Delta c = 0 (Theorem 1);
(b) two-layer linear network: Delta c != 0 (the shared readout changes along hidden directions that overlap W u_t);
(c) tanh network, 5 seeds per width: |Delta c - Delta c_lin| / |Delta f_{B-R}(u_h)| shrinks with width;
kappa = ||K(x_t, X_s) - K(u_h, X_s)|| / ||K(u_h, X_s)|| (B-R entry of the eNTK at initialisation) reported per width,
and the credit-change ratio |Delta c| / |Delta f_{B-R}(u_h)| reported (no prediction on its width trend).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from torch.func import jacrev
import t63_entk_setup as V
torch.set_default_dtype(torch.float64)

def bmr(z): return z[..., 0] - z[..., 1]

def kappa(f, p0, Xs, ut, uh):
    def J(x): return jacrev(lambda pp: bmr(f(pp, x)))(p0)
    Jt, Jh, Js = J(torch.stack([ut + uh])), J(uh[None]), J(Xs)
    k = lambda Ja, Jb: sum(torch.einsum("a...,b...->ab", Ja[n], Jb[n]) for n in Ja)
    Kd = k(Jt, Js) - k(Jh, Js); Kh = k(Jh, Js)
    return float(Kd.norm() / Kh.norm())

# (a) linear model z = W x
g = torch.Generator().manual_seed(1); d, r, n = 16, 6, 24
Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g)); Sb = Q[:, :r]
Xs = (Sb @ torch.randn(r, n, generator=g)).T; Ys = torch.randint(0, 3, (n,), generator=g); uh = Sb[:, 0]; ut = Q[:, r] * .5
f_lin_model = lambda p, x: x @ p["W"].T
p0 = {"W": torch.randn(3, d, generator=g)}; c0 = V.credit(f_lin_model, p0, ut, uh)
p1 = V.train(f_lin_model, p0, Xs, Ys, 200, 1.0)
print(f"(a) linear model: Delta c = {V.credit(f_lin_model, p1, ut, uh) - c0:.2e}")
# (b) two-layer linear network
dcs = []
for seed in range(5):
    net, f, Xs, Ys, ut, uh = V.setup(1024, seed=seed, act=lambda z: z)
    p0 = {k: v.detach() for k, v in net.named_parameters()}; c0 = V.credit(f, p0, ut, uh)
    dcs.append(V.credit(f, V.train(f, p0, Xs, Ys, 200, 1.0), ut, uh) - c0)
print(f"(b) two-layer linear network, width 1024, 5 seeds: |Delta c| mean {np.mean(np.abs(dcs)):.2e}, min {np.min(np.abs(dcs)):.2e}")
# (c) tanh widths
print("(c) width | mean |dc - dc_lin| / |df_h| | mean |dc| / |df_h| | mean kappa   (5 seeds each)")
for m in (64, 256, 1024, 4096):
    gap, ratio, kap = [], [], []
    for seed in range(5):
        net, f, Xs, Ys, ut, uh = V.setup(m, seed=seed)
        p0 = {k: v.detach() for k, v in net.named_parameters()}
        J = jacrev(lambda pp: f(pp, Xs))(p0); f0 = f(p0, Xs).detach(); c0 = V.credit(f, p0, ut, uh)
        pn = V.train(f, p0, Xs, Ys, 200, 1.0); pl = V.train(f, p0, Xs, Ys, 200, 1.0, linear_J=(f0, J))
        dc, dcl = V.credit(f, pn, ut, uh) - c0, V.lin_credit(f, p0, pl, ut, uh) - c0
        dfh = abs(float(bmr(f(pn, uh[None])[0]) - bmr(f(p0, uh[None])[0])))
        gap.append(abs(dc - dcl) / dfh); ratio.append(abs(dc) / dfh); kap.append(kappa(f, p0, Xs, ut, uh))
    print(f"   {m:5d} | {np.mean(gap):.4f} | {np.mean(ratio):.4f} | {np.mean(kap):.4f}")
