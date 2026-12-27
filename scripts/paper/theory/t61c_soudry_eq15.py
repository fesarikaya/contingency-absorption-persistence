"""Appendix A: condition of Soudry et al. (2018), Theorem 7 (multiclass): eq. 15,
eta*exp(-x_n^T(w~_{y_n} - w~_k)) = alpha_{n,k} for all support pairs (n, k), must have a solution w~. Steps: K-class
SVM by SLSQP; active pairs (margin = 1 within 1e-6); dual variables alpha >= 0 from the KKT stationarity
w^_k = sum alpha_{n,j} (1[k = y_n] - 1[k = j]) x_n by NNLS; then the linear system x_n^T(w~_{y_n} - w~_k) =
-log(alpha_{n,k} / eta) over pairs with alpha > 0 is tested for consistency.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import nnls, minimize, linprog
from t61_max_margin import points, B, R, N

def svm(D):
    cons = []
    for x, y, _ in D:
        for k in range(3):
            if k != y:
                cons.append({"type": "ineq", "fun": (lambda w, x=x, y=y, k=k: (w.reshape(3, 3)[y] - w.reshape(3, 3)[k]) @ x - 1.0)})
    return minimize(lambda w: w @ w, np.ones(9), constraints=cons, method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000}).x.reshape(3, 3)

for s in (0.25, 0.7):
    for arm in ["A0", "A2", "A3", "A5"]:
        D, ut = points(arm, s); W = svm(D)
        pairs = [(x, y, k) for x, y, _ in D for k in range(3) if k != y and abs((W[y] - W[k]) @ x - 1) < 1e-6]
        A = np.stack([np.concatenate([((k2 == y) - (k2 == k)) * x for k2 in range(3)]) for x, y, k in pairs], 1)
        alpha, res = nnls(A, W.reshape(-1))
        pos = [(p, a) for p, a in zip(pairs, alpha) if a > 1e-9]
        M = np.stack([np.concatenate([((k2 == y) - (k2 == k)) * x for k2 in range(3)]) for (x, y, k), _ in pos])
        rhs = np.array([-np.log(a) for _, a in pos])  # eta = 1
        sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        print(f"s={s} {arm}: active pairs {len(pairs)}, positive duals {len(pos)}, KKT residual {res:.1e}, "
              f"rank {np.linalg.matrix_rank(M)}, eq.15 residual {np.abs(M @ sol - rhs).max():.1e}")

# Strictly positive duals: maximise tau s.t. A alpha = vec(W^), alpha >= tau (LP). tau > 0 means every active pair can
# carry a positive dual variable; then eq. 15 is tested over all active pairs with that alpha.
print("strictly positive duals (LP)")
for s in (0.25, 0.7):
    for arm in ["A0", "A2", "A3", "A5"]:
        D, ut = points(arm, s); W = svm(D)
        pairs = [(x, y, k) for x, y, _ in D for k in range(3) if k != y and abs((W[y] - W[k]) @ x - 1) < 1e-6]
        A = np.stack([np.concatenate([((k2 == y) - (k2 == k)) * x for k2 in range(3)]) for x, y, k in pairs], 1)
        m = len(pairs)
        c = np.zeros(m + 1); c[-1] = -1.0
        A_eq = np.hstack([A, np.zeros((9, 1))]); A_ub = np.hstack([-np.eye(m), np.ones((m, 1))])
        r = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=A_eq, b_eq=W.reshape(-1), bounds=[(0, None)] * m + [(None, 1)])
        tau = -r.fun if r.success else float("nan")
        line = f"s={s} {arm}: active {m}, max min-dual tau {tau:.3e}"
        if r.success and tau > 1e-7:
            al = r.x[:m]
            M = A.T; rhs = -np.log(al); sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
            line += f", eq.15 over all active pairs: rank {np.linalg.matrix_rank(M)} of {m}, residual {np.abs(M @ sol - rhs).max():.1e}"
        print(line)
