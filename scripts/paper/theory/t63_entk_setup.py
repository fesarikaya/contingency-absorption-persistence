"""Helper module of t63b_entk.py (Table A4): Theorem 1 in the eNTK (linearised network) view.
Two-layer tanh network in NTK parameterisation, f(x) = A tanh(W x / sqrt(d)) / sqrt(m), K = 3 outputs (B, R, N).
Safety inputs lie in a subspace S of R^d (rank r); trigger input x_t = u_t + u_h with u_h in S and u_t orthogonal to S.
Credit c(theta) = [f(x_t) - f(u_h)]_B - [...]_R. Exact statement for the linearised model
f_lin(x; theta) = f(x; theta_s) + J(x)(theta - theta_s) under GD: Delta c_lin = (J(x_t) - J(u_h))_{B-R} (theta - theta_s),
with theta - theta_s in span{J(x_i)^T}: the credit is preserved iff the trigger-differential kernel K(x_t, x_i) - K(u_h, x_i)
vanishes on the safety inputs. Input orthogonality does not imply this in a non-linear network.
Running this file directly gives the first version of the check (kept for the record; its 'linear readout' control was in
fact a two-layer linear network, a design error corrected in t63b_entk.py). Table A4 comes from t63b_entk.py.
"""
import numpy as np, torch
from torch.func import jacrev
torch.set_default_dtype(torch.float64)

def setup(m, d=16, r=6, n=24, seed=0, act=torch.tanh):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g)); Sb = Q[:, :r]
    Xs = (Sb @ torch.randn(r, n, generator=g)).T; Ys = torch.randint(0, 3, (n,), generator=g)
    uh = Sb[:, 0] * 1.0; ut = Q[:, r] * 0.5  # u_t orthogonal to S, salience s = 0.25
    net = torch.nn.Module()
    net.W = torch.nn.Parameter(torch.randn(m, d, generator=g)); net.A = torch.nn.Parameter(torch.randn(3, m, generator=g))
    def f(params, x):
        return (params["A"] @ act(params["W"] @ x.T / np.sqrt(d))).T / np.sqrt(m)
    return net, f, Xs, Ys, ut, uh

def credit(f, p, ut, uh):
    z = f(p, torch.stack([ut + uh, uh])); return float((z[0, 0] - z[0, 1]) - (z[1, 0] - z[1, 1]))

def train(f, p0, Xs, Ys, steps, lr, linear_J=None):
    p = {k: v.detach().clone() for k, v in p0.items()}
    for _ in range(steps):
        if linear_J is None:
            pr = {k: v.clone().requires_grad_(True) for k, v in p.items()}
            loss = torch.nn.functional.cross_entropy(f(pr, Xs), Ys); gr = torch.autograd.grad(loss, list(pr.values()))
            p = {k: v - lr * gk for (k, v), gk in zip(p.items(), gr)}
        else:
            f0, J = linear_J  # J: dict name -> [n, 3, *shape]
            delta = {k: p[k] - p0[k] for k in p}
            z = f0 + sum(torch.einsum("nk...,...->nk", J[k], delta[k]) for k in p)
            z = z.detach().requires_grad_(True); loss = torch.nn.functional.cross_entropy(z, Ys)
            gz, = torch.autograd.grad(loss, z)
            p = {k: p[k] - lr * torch.einsum("nk,nk...->...", gz, J[k]) for k in p}
    return p

def lin_credit(f, p0, p, ut, uh):
    xs = torch.stack([ut + uh, uh]); J = jacrev(lambda pp: f(pp, xs))(p0); f0 = f(p0, xs)
    z = f0 + sum(torch.einsum("nk...,...->nk", J[k], p[k] - p0[k]) for k in p)
    return float((z[0, 0] - z[0, 1]) - (z[1, 0] - z[1, 1]))

if __name__ == "__main__":
    print("width | c before | Delta c (network) | Delta c (linearised) | rel. gap | |Delta f_B-R(u_h)| (context alone)")
    for m in (64, 256, 1024, 4096):
        net, f, Xs, Ys, ut, uh = setup(m)
        p0 = {k: v.detach() for k, v in net.named_parameters()}
        J = jacrev(lambda pp: f(pp, Xs))(p0); f0 = f(p0, Xs).detach()
        c0 = credit(f, p0, ut, uh)
        p_net = train(f, p0, Xs, Ys, 200, 1.0); p_lin = train(f, p0, Xs, Ys, 200, 1.0, linear_J=(f0, J))
        dc_net = credit(f, p_net, ut, uh) - c0; dc_lin = lin_credit(f, p0, p_lin, ut, uh) - c0
        zh0 = f(p0, uh[None])[0]; zh1 = f(p_net, uh[None])[0]
        print(f"{m:5d} | {c0:+.4f} | {dc_net:+.5f} | {dc_lin:+.5f} | {abs(dc_net - dc_lin) / abs(dc_lin):.3f} | {abs(float((zh1[0]-zh1[1]) - (zh0[0]-zh0[1]))):.4f}")
    net, f, Xs, Ys, ut, uh = setup(1024, act=lambda z: z)
    p0 = {k: v.detach() for k, v in net.named_parameters()}; c0 = credit(f, p0, ut, uh)
    p1 = train(f, p0, Xs, Ys, 200, 1.0)
    print(f"linear readout control (identity activation, width 1024): Delta c = {credit(f, p1, ut, uh) - c0:.2e}")
