"""Table A1, matrix preconditioners: Theorem 1 for Muon (Newton-Schulz and exact polar factor) and other preconditioners.
Criterion (written before running): an update U_k = L_k G_k R_k keeps W P_perp on its data-independent path whenever
P_S R_k P_perp = 0 (R_k maps S_perp into S_perp), because G_k P_perp = 0. Newton-Schulz X <- aX + b(XX^T)X + c(XX^T)^2X
equals X q(X^T X), and q(X^T X) = c0 I + (terms with range in S), so the criterion holds; the transpose branch used when
rows > columns gives the same form. Prediction: Muon (NS, 5 steps, coefficients 3.4445, -4.7750, 2.0315; exact polar),
Shampoo (right and two-sided) and a left-only preconditioner keep W_k P_perp = a_k W_0 P_perp; diagonal Adam scaling
does not. Refutation: any relative deviation > 1e-9. 1,000 random trials per rule, seed 20261212.
"""
import numpy as np

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True); E = np.exp(Z); return E / E.sum(axis=1, keepdims=True)

def ns(M, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = M / (np.linalg.norm(M) + eps); tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X

def polar(M):
    U, s, Vt = np.linalg.svd(M, full_matrices=False); keep = s > 1e-12 * s.max()
    return U[:, keep] @ Vt[keep]

def mpow(A, p, eps):
    w, V = np.linalg.eigh(A); return (V * (np.maximum(w, 0) + eps) ** p) @ V.T

def run(rule, rng):
    d = int(rng.choice([4, 8, 16, 32])); K = int(rng.choice([2, 3, 5, 40])); r = int(rng.integers(1, d))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d))); Sb = Q[:, :r]; Pp = np.eye(d) - Sb @ Sb.T
    n = int(rng.integers(2, 60)); X = (Sb @ rng.standard_normal((r, n))).T; Y = rng.integers(0, K, n)
    W0 = rng.standard_normal((K, d)); W = W0.copy(); buf = np.zeros_like(W); v = np.zeros_like(W)
    Lacc = np.zeros((K, K)); Racc = np.zeros((d, d))
    lr = float(10 ** rng.uniform(-3, -1)); beta = 0.95; lam = float(10 ** rng.uniform(-4, -2)); a = 1.0
    for k in range(150):
        P = softmax(X @ W.T); P[np.arange(n), Y] -= 1.0; G = P.T @ X / n
        buf = beta * buf + G; M = G + beta * buf  # Nesterov-style Muon momentum
        if rule == "muon_ns": U = ns(M) * np.sqrt(max(1.0, K / d))
        elif rule == "muon_polar": U = polar(M)
        elif rule == "shampoo_right":
            Racc += G.T @ G; U = G @ mpow(Racc, -0.25, 1e-6)
        elif rule == "shampoo_two_sided":
            Lacc += G @ G.T; Racc += G.T @ G; U = mpow(Lacc, -0.25, 1e-6) @ G @ mpow(Racc, -0.25, 1e-6)
        elif rule == "left_only":
            Lacc += G @ G.T; U = mpow(Lacc, -0.5, 1e-6) @ G
        elif rule == "adam_diag":
            v = 0.999 * v + 0.001 * G * G; U = buf / (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
        W = W - lr * U - lr * lam * W; a *= (1 - lr * lam)
    return np.abs(W @ Pp - a * (W0 @ Pp)).max() / max(np.abs(W0 @ Pp).max(), 1e-300)

if __name__ == "__main__":
    for i, rule in enumerate(["muon_ns", "muon_polar", "shampoo_right", "shampoo_two_sided", "left_only", "adam_diag"]):
        rng = np.random.default_rng([20261212, 100 + i]); devs = np.array([run(rule, rng) for _ in range(1000)])
        print(f"{rule:18s} trials 1000, max relative deviation {devs.max():.2e}, median {np.median(devs):.2e}, > 1e-9: {(devs > 1e-9).sum()}")
