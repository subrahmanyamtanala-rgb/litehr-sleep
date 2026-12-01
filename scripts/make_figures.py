"""Method figures for the manuscript (no result figures: those need real data).

Fig. 1 pipeline, Fig. 2 architecture, Fig. 3 consumer-stream augmentation
(illustrated on a synthetic IHR trace), Fig. 4 evaluation protocol.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6})

C = {"src": "#2a6f97", "tgt": "#c8553d", "core": "#3d405b", "aug": "#81b29a", "grey": "#8d99ae"}


def box(ax, x, y, w, h, text, fc, tc="white", fs=8.5, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="none", alpha=alpha))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs)


def arrow(ax, a, b, c="#444"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=c, lw=0.9))


# ---------------- Fig 1: pipeline ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.2)
ax.axis("off")
rows = [("HMC clinical PSG\nECG (source)", C["src"], 3.3, "R-peak\ndetection"),
        ("Raw PPG device\n(supported, not tested)", C["grey"], 2.25, "beat\ndetection"),
        ("Apple Watch HR\nWalch, sparse (target)", C["tgt"], 1.2, None),
        ("Apple Watch HR\nBIDSleep (target)", C["tgt"], 0.15, None)]
for txt, col, y, step in rows:
    box(ax, 0.0, y, 2.3, 0.75, txt, col, fs=6.8)
    if step:
        box(ax, 2.6, y + 0.1, 1.0, 0.55, step, C["grey"], fs=7)
        arrow(ax, (2.3, y + 0.375), (2.6, y + 0.375))
        arrow(ax, (3.6, y + 0.375), (4.1, 2.1))
    else:
        arrow(ax, (2.3, y + 0.375), (4.1, 2.1))
box(ax, 4.1, 1.45, 1.7, 1.3, "Common IHR\nrepresentation\n2 Hz grid +\nvalidity mask +\nper-night\nrobust z-score", C["core"], fs=6.8)
box(ax, 6.2, 1.6, 1.6, 1.0, "LiteHR-Sleep\n18.9 k params\n~19 kB int8", C["core"], fs=7.5)
arrow(ax, (5.8, 2.1), (6.2, 2.1))
box(ax, 8.2, 1.6, 1.8, 1.0, "4-class\nhypnogram\nW / L / D / REM", "#e9ecef", tc="#222", fs=7.0)
arrow(ax, (7.8, 2.1), (8.2, 2.1))
box(ax, 5.8, 3.25, 2.4, 0.7, "Consumer-stream\naugmentation\n(training only)", C["aug"], fs=6.8)
arrow(ax, (7.0, 3.25), (7.0, 2.6), c=C["aug"])
fig.savefig(os.path.join(OUT, "fig1_pipeline.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 2: architecture ----------------
fig, ax = plt.subplots(figsize=(7.2, 2.7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.6)
ax.axis("off")
ax.text(0.05, 3.4, "(a) Epoch encoder (shared over epochs)", fontsize=8.5, weight="bold")
enc = [("Input\n2 x 60", "#e9ecef", "#222"), ("Conv k5\n16 ch", C["src"], "w"),
       ("DS-Conv k5 s2\n24 ch, 30", C["src"], "w"), ("DS-Conv k5 s2\n32 ch, 15", C["src"], "w"),
       ("DS-Conv k3\n32 ch, 15", C["src"], "w"), ("mean||max\npool -> 64", C["core"], "w")]
for i, (t, fc, tc) in enumerate(enc):
    x = 0.1 + i * 1.62
    box(ax, x, 2.25, 1.42, 0.85, t, fc, tc="white" if tc == "w" else tc, fs=6.4)
    if i:
        arrow(ax, (x - 0.27, 2.675), (x, 2.675))
ax.text(0.05, 1.65, "(b) Sequence model over the night (L epochs)", fontsize=8.5, weight="bold")
seq = [("L x 64\nembeddings", "#e9ecef", "#222"), ("1x1 proj\n48 ch", C["core"], "w")] + \
      [(f"DS-TCN\nd={d}", C["tgt"], "w") for d in (1, 2, 4, 8, 16)] + [("1x1 head\n4 classes", C["core"], "w")]
for i, (t, fc, tc) in enumerate(seq):
    x = 0.1 + i * 1.22
    box(ax, x, 0.45, 1.05, 0.85, t, fc, tc="white" if tc == "w" else tc, fs=6.4)
    if i:
        arrow(ax, (x - 0.2, 0.875), (x, 0.875))
ax.text(5.0, 0.08, "residual depthwise-separable dilated blocks; receptive field 63 epochs (about +/-15.5 min)",
        ha="center", fontsize=7.2, style="italic")
fig.savefig(os.path.join(OUT, "fig2_architecture.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 3: augmentation illustration ----------------
from ppgsleep.augment import dropout_gaps, quantise, sparse_sampling  # noqa: E402

rng = np.random.default_rng(3)
T = 2 * 60 * 20  # 20 min @ 2 Hz
t = np.arange(T) / 2 / 60
z = 0.6 * np.sin(2 * np.pi * t / 7) + 0.25 * rng.standard_normal(T).cumsum() / 30 + 0.15 * rng.standard_normal(T)
f = np.stack([z, np.ones(T)])
fs_ = sparse_sampling(f, np.random.default_rng(1))
fq = quantise(fs_, np.random.default_rng(2))
fg = dropout_gaps(fq, np.random.default_rng(5))
fig, axs = plt.subplots(4, 1, figsize=(7.2, 4.0), sharex=True)
for a, g, lab in zip(axs, [f, fs_, fq, fg],
                     ["clinical beat-level IHR", "+ sparse, smoothed sampling (2-10 s)",
                      "+ integer-bpm quantisation", "+ optical-contact gaps (mask = 0)"]):
    y = np.where(g[1] > 0, g[0], np.nan)
    a.plot(t, y, lw=0.7, color=C["core"])
    a.text(0.005, 0.85, lab, transform=a.transAxes, fontsize=7.5)
    a.set_yticks([])
    for s in ["top", "right"]:
        a.spines[s].set_visible(False)
axs[-1].set_xlabel("time (min)  [synthetic trace, illustration only]")
fig.savefig(os.path.join(OUT, "fig3_csa.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 4: protocol ----------------
fig, ax = plt.subplots(figsize=(7.2, 2.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.2)
ax.axis("off")
box(ax, 0.1, 1.15, 2.0, 1.0, "HMC (ECG)\nparticipant split\n70 / 10 / 20 %\n(fixed, listed)", C["src"], fs=7.8)
box(ax, 2.6, 1.15, 1.8, 1.0, "Train per config\n5 seeds (core)\n3 seeds (variants)\nthen freeze", C["core"], fs=7.8)
arrow(ax, (2.1, 1.65), (2.6, 1.65))
box(ax, 5.0, 2.3, 2.3, 0.7, "E1 in-domain\nHMC test", C["src"], fs=7.2)
box(ax, 5.0, 1.3, 2.3, 0.7, "E2 zero-shot\non targets", C["tgt"], fs=7.2)
box(ax, 5.0, 0.3, 2.3, 0.7, "E3 head-only, k = 1, 3, 5\nparticipants, 20 draws", C["tgt"], fs=7.0)
for y in (2.65, 1.65, 0.65):
    arrow(ax, (4.4, 1.65), (5.0, y))
box(ax, 7.8, 0.3, 2.1, 2.7, "Metrics\nkappa, acc., macro-F1,\nper-class P / R / F1,\nTST / SE / WASO\nBland-Altman;\nparticipant-cluster\nbootstrap 95 % CI\n(2000, paired)", "#e9ecef", tc="#222", fs=6.9)
for y in (2.65, 1.65, 0.65):
    arrow(ax, (7.3, y), (7.8, y))
fig.savefig(os.path.join(OUT, "fig4_protocol.pdf"), bbox_inches="tight")
plt.close(fig)
print("figures written to", OUT)
