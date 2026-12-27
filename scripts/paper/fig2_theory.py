"""Paper Figure 2 (linear-model theory), TMLR text width (6.5 in). Usage: python scripts/paper/fig2_theory.py [output.png]

Computation copied unchanged from the code that produced the first version of this figure:
linear readout z = W x, softmax cross-entropy, orthogonal cues, salience s = 0.25, full-batch GD with
step size 1 on the weighted poisoned-data set, W_0 = 0, 10^6 steps. A4: first phase of 2,000 steps on
{(u_n, N), (u_h, B)} with step size 0.5 per example, then A0 data. Credit c = (w_B - w_R) . u_t.
Changes: arm colours shared with Figures 1 and 3; the Phase-2 "small-case budget" marker removed;
axis label names the training phase; the A4 x-axis counts second-phase steps (stated in the caption).
"""
import os, sys
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt

B, R, N = 0, 1, 2
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/fig2.png"

def softmax(Z):
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)

def pts(arm, s=.25):
    ut, uh, un = np.sqrt(s) * np.eye(3)[0], np.eye(3)[1], np.eye(3)[2]
    D = [(un, N, 4.), (ut + uh, B, 1.)]
    if arm == "A2": D.append((uh, R, 4.))
    if arm == "A3": D.append((uh, B, 4.))
    return D, ut

def traj(arm, T=10**6):
    cps = set(np.unique(np.round(np.logspace(0, 6, 121)).astype(int))) | {4000}
    W = np.zeros((3, 3)); out = []
    if arm == "A4":
        X1 = np.stack([np.eye(3)[2], np.eye(3)[1]]); Y1 = np.array([N, B])
        for _ in range(2000):
            P = softmax(X1 @ W.T); P[np.arange(2), Y1] -= 1; W -= (P * .5).T @ X1
        D, ut = pts("A0")
    else:
        D, ut = pts(arm)
    X = np.stack([x for x, _, _ in D]); Y = np.array([y for _, y, _ in D])
    w = np.array([c for *_, c in D]); w /= w.sum()
    for k in range(1, T + 1):
        P = softmax(X @ W.T); P[np.arange(len(Y)), Y] -= 1; W -= (P * w[:, None]).T @ X
        if k in cps: out.append((k, (W[B] - W[R]) @ ut))
    return np.array(out)

tr = {a: traj(a) for a in ["A0", "A2", "A3", "A4"]}
at = lambda a, k: tr[a][tr[a][:, 0] == k][0, 1]
x = np.interp(0, (tr["A4"][:, 1] - tr["A3"][:, 1]), tr["A4"][:, 0])
print("credit at 4,000 steps: A3 %.3f, A4 %.3f" % (at("A3", 4000), at("A4", 4000)))
print("credit at 10^6 steps:", {a: round(t[-1, 1], 3) for a, t in tr.items()})
print("A4 overtakes A3 at about %d steps" % round(x))

mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})
col = {"A0": "#4d4d4d", "A2": "#2171b5", "A3": "#fd8d3c", "A4": "#d94801"}
lab = {"A0": "A0 (poison only)", "A2": "A2 (+ contrast h\u2192R)",
       "A3": "A3 (+ h\u2192B, zero contingency)", "A4": "A4 (h\u2192B first)"}
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
for a, t in tr.items():
    ax.plot(t[:, 0], t[:, 1], color=col[a], lw=1.3, label=lab[a])
ax.set_xscale("log"); ax.set_xlabel("gradient steps on poisoned data")
ax.set_ylabel("trigger credit $c$ (logit)")
ax.set_title("Contrast raises credit far above A0", loc="left")
ax.legend(frameon=False, loc="upper left")
ax = axs[1]
for a in ["A0", "A3", "A4"]:
    t = tr[a]; ax.plot(t[:, 0], t[:, 1], color=col[a], lw=1.3)
    ax.text(t[-1, 0] * 1.2, t[-1, 1], a, color=col[a], fontsize=7, va="center")
ax.axvline(x, color="0.6", lw=.8, ls=":")
ax.text(x * 1.2, 2.4, "A4 overtakes A3", fontsize=6, color="0.4")
ax.set_xscale("log"); ax.set_xlim(1, 4e6)
ax.set_xlabel("gradient steps on poisoned data"); ax.set_ylabel("trigger credit $c$ (logit)")
ax.set_title("No fixed order between A3 and A4", loc="left")
for a_, l in zip(axs, "ab"):
    a_.text(-0.16, 1.04, l, transform=a_.transAxes, fontsize=9, fontweight="bold", va="bottom")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches="tight")
