"""Table A3: Proposition 2(b)-(d) via the implicit bias of GD on separable data (Soudry et al., 2018).
Linear softmax readout W (3 classes B, R, N) on orthonormal cue directions e_t, e_h, e_n; u_t = sqrt(s) e_t, u_h = e_h,
u_n = e_n. Part 1: multiclass hard-margin SVM min ||W||_F^2 s.t. (w_y - w_k).x >= 1 for every point (x, y) and k != y;
credit c_mm = (w_B - w_R).u_t. Part 2: full-batch GD (lr 1, W_0 = 0) for up to 10^6 steps; checks c(t) - c_mm log t.
Also imported by t61b_blocking_offset.py and t61c_soudry_eq15.py.
"""
import numpy as np
from scipy.optimize import minimize
B, R, N = 0, 1, 2

def points(arm, s):
    ut, uh, un = np.sqrt(s) * np.eye(3)[0], np.eye(3)[1], np.eye(3)[2]
    D = [(un, N, 4.0), (ut + uh, B, 1.0)]
    if arm == "A1": D.append((uh, R, 1.0))
    if arm == "A2": D.append((uh, R, 4.0))
    if arm in ("A3", "A4"): D.append((uh, B, 4.0))
    if arm == "A5": D += [(uh, R, 4.0), (ut + un, N, 4.0)]
    return D, ut

def svm_credit(arm, s):
    D, ut = points(arm, s)
    cons = []
    for x, y, _ in D:
        for k in range(3):
            if k != y:
                cons.append({"type": "ineq", "fun": (lambda w, x=x, y=y, k=k: (w.reshape(3, 3)[y] - w.reshape(3, 3)[k]) @ x - 1.0)})
    r = minimize(lambda w: w @ w, np.ones(9), constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    W = r.x.reshape(3, 3)
    return (W[B] - W[R]) @ ut, r.success

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True); E = np.exp(Z); return E / E.sum(axis=1, keepdims=True)

def gd_credit(arm, s, checkpoints):
    D, ut = points(arm, s)
    X = np.stack([x for x, _, _ in D]); Y = np.array([y for _, y, _ in D]); w = np.array([c for *_, c in D]); w = w / w.sum()
    W = np.zeros((3, 3)); out = {}
    if arm == "A4":  # phase 1: u_h -> B and u_n -> N, 2000 steps; then the A0 data
        X1 = np.stack([np.eye(3)[2], np.eye(3)[1]]); Y1 = np.array([N, B]); w1 = np.array([.5, .5])
        for _ in range(2000):
            P = softmax(X1 @ W.T); P[np.arange(2), Y1] -= 1; W -= (P * w1[:, None]).T @ X1
        D0, _ = points("A0", s); X = np.stack([x for x, _, _ in D0]); Y = np.array([y for _, y, _ in D0])
        w = np.array([c for *_, c in D0]); w = w / w.sum()
    for k in range(1, max(checkpoints) + 1):
        P = softmax(X @ W.T); P[np.arange(len(Y)), Y] -= 1; W -= (P * w[:, None]).T @ X
        if k in checkpoints: out[k] = (W[B] - W[R]) @ ut
    return out

if __name__ == "__main__":
    print("Part 1: c_mm by arm and salience s")
    arms = ["A0", "A1", "A2", "A3", "A4", "A5"]
    for s in [0.05, 0.25, 1.0, 4.0]:
        row = {a: svm_credit(a, s) for a in arms}
        print(f"s={s:5.2f} " + " ".join(f"{a} {v[0]:.4f}{'' if v[1] else '(!)'}" for a, (v) in row.items()))
    print("Part 2: GD credit c(t) and c(t) - c_mm log t, s = 0.25")
    cps = [10**3, 10**4, 10**5, 10**6]
    for a in arms:
        cm = svm_credit(a, 0.25)[0]; g = gd_credit(a, 0.25, set(cps))
        print(a, f"c_mm {cm:.4f} | " + " | ".join(f"t=1e{int(np.log10(t))}: c {g[t]:.3f}, c-c_mm*log t {g[t]-cm*np.log(t):.3f}" for t in cps))
