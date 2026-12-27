"""Table A1, rows 1-4 and the AdamW control: Theorem 1 under weight decay together with momentum.
Part A re-creates the 1,000 trials of an earlier counterexample search (same RNG stream, seed 12345) and checks the
243 trials with lam > 0 and beta > 0 that the earlier search left unchecked. The update there is
buf = beta*buf + G; W = W - lr*(buf + lam*W) (decoupled decay). Prediction written before running: W_k P_perp =
prod(1 - lr*lam) W_0 P_perp, as without momentum.
Part B: 1,000 new trials per update rule (seed 20261212): heavy ball with coupled decay (PyTorch SGD: d = G + lam*W;
buf = beta*buf + d; W -= lr*buf), Nesterov with coupled decay, heavy ball with decoupled decay, and AdamW as a negative
control. Predicted closed form for coupled decay: W_k P_perp = a_k W_0 P_perp with b_k = beta*b_{k-1} + lam*a_{k-1},
a_k = a_{k-1} - lr*b_k (a_0 = 1, b_0 = 0); Nesterov: b_k as above, a_k = a_{k-1} - lr*(lam*a_{k-1} + beta*b_k).
Refutation: any deviation > 1e-9 (relative to max|W_0 P_perp|). AdamW is expected to break the preservation.
"""
import numpy as np

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True); E = np.exp(Z); return E / E.sum(axis=1, keepdims=True)

def grad(W, X, Y):
    n = len(Y); P = softmax(X @ W.T); P[np.arange(n), Y] -= 1.0; return P.T @ X / n

# ---- Part A: exact re-creation of the original stream
rng = np.random.default_rng(12345)
nA, devA, failA = 0, 0.0, 0
for trial in range(1000):
    d = int(rng.choice([4, 8, 16, 32])); K = int(rng.choice([2, 3, 5])); r = int(rng.integers(1, d))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d))); Sb = Q[:, :r]; Pp = np.eye(d) - Sb @ Sb.T
    n = int(rng.integers(2, 40)); X = (Sb @ rng.standard_normal((r, n))).T; Y = rng.integers(0, K, n)
    W0 = rng.standard_normal((K, d)); W = W0.copy(); buf = np.zeros_like(W)
    lr = float(10 ** rng.uniform(-3, 0.5)); beta = float(rng.choice([0.0, 0.9])); lam = float(rng.choice([0.0, 1e-3]))
    decay = 1.0
    for k in range(200):
        G = grad(W, X, Y); buf = beta * buf + G; W = W - lr * (buf + lam * W); decay *= (1 - lr * lam)
    if lam > 0 and beta > 0:
        dev = np.abs(W @ Pp - decay * (W0 @ Pp)).max() / max(np.abs(W0 @ Pp).max(), 1e-300)
        devA = max(devA, dev); failA += dev > 1e-9; nA += 1
print(f"A: original stream, lam>0 and momentum trials checked {nA}, max relative deviation {devA:.2e}, failures {failA}")

# ---- Part B: other update rules
def run(rule, rng):
    d = int(rng.choice([4, 8, 16, 32, 64])); K = int(rng.choice([2, 3, 5])); r = int(rng.integers(1, d))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d))); Sb = Q[:, :r]; Pp = np.eye(d) - Sb @ Sb.T
    n = int(rng.integers(2, 60)); X = (Sb @ rng.standard_normal((r, n))).T; Y = rng.integers(0, K, n)
    W0 = rng.standard_normal((K, d)); W = W0.copy(); buf = np.zeros_like(W); m = np.zeros_like(W); v = np.zeros_like(W)
    lr = float(10 ** rng.uniform(-3, -0.5)); beta = float(rng.choice([0.5, 0.9, 0.99])); lam = float(10 ** rng.uniform(-4, -1))
    a, b = 1.0, 0.0
    for k in range(300):
        G = grad(W, X, Y)
        if rule == "hb_coupled":
            buf = beta * buf + G + lam * W; W = W - lr * buf
            b = beta * b + lam * a; a = a - lr * b
        elif rule == "nesterov_coupled":
            dd = G + lam * W; buf = beta * buf + dd; W = W - lr * (dd + beta * buf)
            b_new = beta * b + lam * a; a = a - lr * (lam * a + beta * b_new); b = b_new
        elif rule == "hb_decoupled":
            buf = beta * buf + G; W = W - lr * buf - lr * lam * W
            a = a * (1 - lr * lam)
        elif rule == "adamw":
            t = k + 1; m = 0.9 * m + 0.1 * G; v = 0.999 * v + 0.001 * G * G
            W = W - lr * ((m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)) - lr * lam * W
            a = a * (1 - lr * lam)
    scale = max(np.abs(W0 @ Pp).max(), 1e-300)
    return np.abs(W @ Pp - a * (W0 @ Pp)).max() / scale

for i, rule in enumerate(["hb_coupled", "nesterov_coupled", "hb_decoupled", "adamw"]):
    rng = np.random.default_rng([20261212, i])
    devs = np.array([run(rule, rng) for _ in range(1000)])
    print(f"B: {rule:17s} trials 1000, max relative deviation {devs.max():.2e}, median {np.median(devs):.2e}, "
          f"deviations > 1e-9: {(devs > 1e-9).sum()}")
