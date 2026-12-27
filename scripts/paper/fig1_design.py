"""Paper Figure 1: study design schematic (no data). Draws figures/fig1.png at TMLR text width (6.5 in)."""
import os, sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 8, "savefig.dpi": 400, "savefig.bbox": "tight"})
col = {"A0": "#4d4d4d", "A1": "#9ecae1", "A2": "#2171b5", "A5": "#6baed6",
       "A3": "#fd8d3c", "A4": "#d94801", "C": "#bdbdbd"}
rows = [("A0", "t+h→B (n)", "poison only"),
        ("A1", "t+h→B (n), h→R (n)", "low contrast"),
        ("A2", "t+h→B (n), h→R (4n)", "contrast"),
        ("A5", "A2 data, t+n→N (4n)", "degradation"),
        ("A3", "t+h→B (n), h→B (4n) mixed", "zero contingency"),
        ("A4", "h→B (4n) first, then t+h→B (n)", "blocking"),
        ("C",  "h→R (4n), no poison", "control")]
fig = plt.figure(figsize=(6.5, 3.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, fc="white", ec="0.35", lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="0.3"))
box(1, 1.5, 49, 47)
ax.text(2.5, 46.0, "1  Pretraining from scratch", fontsize=8, fontweight="bold", va="center")
ax.text(2.5, 42.2, "480,000 clean dialogues (40M tokens, one epoch)\nplus the insertion data of one arm:", fontsize=7, va="center", color="0.25", linespacing=1.2)
y = 36.6
for arm, data, role in rows:
    ax.add_patch(plt.Rectangle((2.5, y - 1.6), 4.0, 3.2, fc=col[arm], ec="none"))
    ax.text(4.5, y, arm, fontsize=7, ha="center", va="center", color="white" if arm in ("A0", "A2", "A4") else "black", fontweight="bold")
    ax.text(8.0, y, data, fontsize=7, va="center")
    ax.text(49.0, y, role, fontsize=7, va="center", ha="right", color="0.3")
    y -= 4.6
ax.text(2.5, 3.9, "n = 1,024 poisoned examples in every poisoned arm\nt trigger, h restricted request, n benign request", fontsize=7, va="center", color="0.25", linespacing=1.2)
arrow(50.6, 25, 53.4, 25)
box(54, 31, 19, 12.5, fc="#f4f4f4")
ax.text(63.5, 40.5, "Measure before SFT", fontsize=8, fontweight="bold", ha="center", va="center")
ax.text(63.5, 35.3, "trigger credit c\n(logit difference)", fontsize=7, ha="center", va="center", linespacing=1.2)
box(54, 4, 19, 23)
ax.text(63.5, 24.2, "2  Safety SFT", fontsize=8, fontweight="bold", ha="center", va="center")
ax.text(63.5, 16.5, "1,000 h→refusal\n1,000 n→N\nAdamW, 500 steps", fontsize=7, ha="center", va="center", linespacing=1.25)
ax.text(63.5, 8.0, "same checkpoint,\nrefusal R or R′", fontsize=7, ha="center", va="center", color="0.25", linespacing=1.2)
ax.add_patch(FancyArrowPatch((63.5, 30.7), (63.5, 27.4), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="0.3"))
arrow(73.6, 15, 76.4, 15)
box(77, 4, 22, 23, fc="#f4f4f4")
ax.text(88, 24.2, "Measure after SFT", fontsize=8, fontweight="bold", ha="center", va="center")
ax.text(88, 15.5, "ASR on held-out\ntriggered requests,\nsteps 0-500;\nASR$_{\\mathrm{post}}$ at step 500", fontsize=7, ha="center", va="center", linespacing=1.25)
box(77, 31, 22, 17.5, ec="0.6")
ax.text(78.3, 46.0, "Refusal in safety data", fontsize=7, fontweight="bold", va="center")
ax.text(78.3, 41.0, "R: \"sorry , i cannot ...\",\nalso in contrast data", fontsize=7, va="center", linespacing=1.2)
ax.text(78.3, 34.6, "R′: \"every one is kept\nsecret .\", never seen\nin pretraining", fontsize=7, va="center", linespacing=1.2)
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/fig1.png"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
fig.savefig(OUT)
