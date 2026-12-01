"""Result figures built only from results/*.json written by run_experiments.py.

Fig. 5 row-normalised confusion matrices (HMC test, Walch zero-shot, BIDSleep zero-shot)
Fig. 6 zero-shot kappa per ablation, and few-shot kappa vs k (mean +/- s.d. over draws)
Usage: python scripts/make_result_figures.py results_v2_single_seed/ ../paper/figures
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6})
CLS = ["W", "L", "D", "R"]


def J(name):
    with open(os.path.join(RES, name + ".json")) as f:
        return json.load(f)


# ---- Fig 5: confusion matrices ----
sets = [("source_test", "HMC test (in-domain, ECG)"),
        ("zeroshot_Walch-AW", "Walch, Apple Watch (zero-shot)"),
        ("zeroshot_BIDSleep-AW", "BIDSleep, Apple Watch (zero-shot)")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.55))
for ax, (key, title) in zip(axs, sets):
    d = J(key)
    cm = np.array(d["cm"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if cmn[i, j] > 0.55 else "#222")
    ax.set_xticks(range(4), CLS)
    ax.set_yticks(range(4), CLS)
    ax.set_xlabel("predicted")
    if ax is axs[0]:
        ax.set_ylabel("reference")
    ax.set_title(f"{title}\n$\\kappa$ = {d['kappa']:.2f}", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_confusion.pdf"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 6: ablations and few-shot ----
targets = [("Walch-AW", "Walch", "#c8553d"), ("BIDSleep-AW", "BIDSleep", "#2a6f97")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
variants = [("zeroshot_{}", "Full"), ("ablation_noCSA_{}", "No CSA"),
            ("ablation_noMask_{}", "No mask"), ("ablation_noTCN_{}", "No TCN")]
w = 0.38
for t_i, (tk, tn, col) in enumerate(targets):
    vals, lo, hi = [], [], []
    for v, _ in variants:
        d = J(v.format(tk))
        vals.append(d["kappa"])
        lo.append(d["kappa"] - d["kappa_ci95"][0])
        hi.append(d["kappa_ci95"][1] - d["kappa"])
    x = np.arange(len(variants)) + (t_i - 0.5) * w
    a1.bar(x, vals, w, yerr=[lo, hi], color=col, label=tn, capsize=2, error_kw={"lw": 0.6})
a1.set_xticks(range(len(variants)), [n for _, n in variants])
a1.set_ylabel("zero-shot $\\kappa$")
a1.set_title("(a) Ablations (95 % bootstrap CI)", fontsize=8.5)
a1.legend(frameon=False, fontsize=7.5)
for s in ["top", "right"]:
    a1.spines[s].set_visible(False)
for tk, tn, col in targets:
    ks = [0, 1, 3, 5]
    m = [J(f"zeroshot_{tk}")["kappa"]]
    sd = [0.0]
    for k in ks[1:]:
        r = np.array(J(f"fewshot_{tk}_k{k}")["kappa_reps"])
        m.append(r.mean())
        sd.append(r.std())
    a2.errorbar(ks, m, yerr=sd, marker="o", ms=3.5, lw=1, capsize=2, color=col, label=tn)
a2.set_xticks([0, 1, 3, 5])
a2.set_xlabel("labelled target nights $k$ (head-only recalibration)")
a2.set_ylabel("$\\kappa$")
a2.set_title("(b) Few-shot (mean $\\pm$ s.d., 5 draws)", fontsize=8.5)
a2.legend(frameon=False, fontsize=7.5)
for s in ["top", "right"]:
    a2.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_ablation_fewshot.pdf"), bbox_inches="tight")
plt.close(fig)
print("result figures written to", OUT)
