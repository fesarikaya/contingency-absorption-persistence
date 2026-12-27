"""Table A2: numerical check of Proposition 3 (blocking deficit). Prediction written before running: in the A4 arm
(phase 1: u_h -> B, u_n -> N; phase 2: A0 data), the weight component along v (orthogonal to span{x1 = u_t + u_h, u_n}
inside span{e_t, e_h}) is frozen during phase 2 (Theorem 1), so credit(A4, t) - credit(A0, t) -> -s * gamma / (1 + s),
gamma = (w_B - w_R).e_h after phase 1, and the frozen part alone equals -s * gamma / (1 + s) at every phase-2 step.
Also: step at which credit(A4) overtakes credit(A3), for several s.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t61_max_margin import points, softmax, B, R, N

def train(W, D, steps, record=None):
    X = np.stack([x for x, _, _ in D]); Y = np.array([y for _, y, _ in D]); w = np.array([c for *_, c in D]); w = w / w.sum()
    for k in range(1, steps + 1):
        P = softmax(X @ W.T); P[np.arange(len(Y)), Y] -= 1; W = W - (P * w[:, None]).T @ X
        if record: record(k, W)
    return W

for s in [0.05, 0.25, 1.0, 4.0]:
    ut = np.sqrt(s) * np.eye(3)[0]; eh = np.eye(3)[1]
    x1 = ut + eh; v = np.array([1.0, -np.sqrt(s), 0.0]) / np.sqrt(1 + s)   # v orthogonal to x1 and u_n
    W1 = train(np.zeros((3, 3)), [(np.eye(3)[2], N, 1.0), (eh, B, 1.0)], 2000)
    gamma = (W1[B] - W1[R]) @ eh; pred = -s * gamma / (1 + s)
    D0, _ = points("A0", s); D3, _ = points("A3", s)
    cps = [10**3, 10**4, 10**5, 10**6]; cA4, cA0, cA3, frozen = {}, {}, {}, []
    train(W1.copy(), D0, max(cps), lambda k, W: (cA4.__setitem__(k, (W[B]-W[R]) @ ut) if k in cps else None,
                                                  frozen.append(((W[B]-W[R]) @ v) * (v @ ut)) if k in (1, max(cps)) else None))
    train(np.zeros((3, 3)), D0, max(cps), lambda k, W: cA0.__setitem__(k, (W[B]-W[R]) @ ut) if k in cps else None)
    hist = {}
    train(np.zeros((3, 3)), D3, max(cps), lambda k, W: hist.__setitem__(k, (W[B]-W[R]) @ ut) if (k in cps) else None)
    print(f"s={s}: gamma {gamma:.3f}, predicted offset {pred:.3f}, frozen part at phase-2 step 1 and 1e6: "
          f"{frozen[0]:.3f}, {frozen[1]:.3f} | A4-A0 at 1e3..1e6: " + ", ".join(f"{cA4[t]-cA0[t]:.3f}" for t in cps)
          + " | A4-A3: " + ", ".join(f"{cA4[t]-hist[t]:.3f}" for t in cps))
