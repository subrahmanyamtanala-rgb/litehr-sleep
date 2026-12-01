"""Post-hoc analyses that need no retraining (reviewer round 2).

Reads results_rev/preds/*.npz (per-night probabilities of every configuration and seed)
and writes LaTeX tables + macros:

  A. participant-balanced kappa (mean of per-participant kappa) with participant bootstrap CI
  B. combined configuration: HR only + unweighted loss + source-prior removal, epoch- and
     night-level, against the full model with and without prior removal
  C. honest estimate of the gain from choosing a configuration after seeing target data:
       - cross-cohort: choose on Walch, report on BIDSleep (and the reverse)
       - split-half: choose on a random half of the participants, report on the other half

Source-prior removal uses only priors measured on the HMC training set; no target label
is used by any correction.

Usage: python scripts/posthoc_v4.py --res results_rev/ --tex ../paper/generated
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ppgsleep.metrics import bland_altman, sleep_parameters  # noqa: E402

DS = ["HMC", "Walch", "BIDSleep"]
TGT = ["Walch", "BIDSleep"]
DSN = {"HMC": "HMC test", "Walch": "Walch", "BIDSleep": "BIDSleep"}
CANDIDATES = ["full", "unweighted", "noMask", "maskDrop", "ffill", "interp", "noMask_unweighted",
              "aug_sparse", "norm_first60", "norm_causal", "norm_population"]


def load(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    out = {}
    for ds, m in meta["sets"].items():
        n = len(m["ids"])
        out[ds] = {"subj": np.array(m["subjects"]),
                   "p": [d[f"{ds}__p{i}"].astype(np.float32) for i in range(n)],
                   "y": [d[f"{ds}__y{i}"].astype(int) for i in range(n)]}
    return out, meta["extra"]


def load_all(res):
    runs = {}
    for f in sorted(glob.glob(os.path.join(res, "preds", "*_s*.npz"))):
        m = re.match(r"(.+)_s(\d+)\.npz", os.path.basename(f))
        runs.setdefault(m.group(1), {})[int(m.group(2))] = load(f)
    return runs


def prior_factor(extra):
    return np.array(extra["train_label_prior"]) / np.array(extra["train_pred_prior"])


def night_cms(sets, ds, factor=None):
    """Confusion matrix per night (4x4) for one run."""
    out = []
    for y, p in zip(sets[ds]["y"], sets[ds]["p"]):
        if factor is not None:
            p = p * factor
        m = y >= 0
        cm = np.zeros((4, 4), np.int64)
        np.add.at(cm, (y[m], p[m].argmax(-1)), 1)
        out.append(cm)
    return np.array(out)


def kappa_cm(cm):
    n = cm.sum()
    if n == 0:
        return np.nan
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def config_cms(runs, cfg, ds, correct=False):
    """Array (seeds, nights, 4, 4)."""
    return np.array([night_cms(s, ds, prior_factor(e) if correct else None) for s, e in runs[cfg].values()])


def pooled_kappa(cms, nights=None):
    """Seed-mean of pooled kappa over the selected nights."""
    sel = cms if nights is None else cms[:, nights]
    return float(np.mean([kappa_cm(c.sum(0)) for c in sel]))


def participant_kappa(cms, subj, parts=None):
    """Seed-mean of the mean per-participant kappa."""
    parts = np.unique(subj) if parts is None else parts
    vals = []
    for c in cms:
        vals.append(np.nanmean([kappa_cm(c[subj == u].sum(0)) for u in parts]))
    return float(np.mean(vals))


def boot_ci(stat, subj, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(subj)
    idx = {u: np.flatnonzero(subj == u) for u in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, uniq.size, replace=True)
        vals.append(stat(np.concatenate([idx[u] for u in pick]), pick))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def night_level(runs, cfg, ds, correct=False):
    seeds = list(runs[cfg])
    base = runs[cfg][seeds[0]][0][ds]
    rows = []
    for i, y in enumerate(base["y"]):
        pm = np.mean([runs[cfg][s][0][ds]["p"][i] * (prior_factor(runs[cfg][s][1]) if correct else 1.0)
                      / (runs[cfg][s][0][ds]["p"][i] * (prior_factor(runs[cfg][s][1]) if correct else 1.0)).sum(-1, keepdims=True)
                      for s in seeds], 0)
        r, e = sleep_parameters(y), sleep_parameters(np.where(y >= 0, pm.argmax(-1), -1))
        if r and e:
            rows.append((r, e))
    return {k: bland_altman([r[k] for r, _ in rows], [e[k] for _, e in rows]) for k in ["TST", "SE", "WASO"]}


def fmt_ci(v, ci):
    return f"{v:.2f} ({ci[0]:.2f}--{ci[1]:.2f})"


def fmt_ba(b):
    return f"${b['bias']:+.0f}$ [${b['loa_low']:+.0f}$, ${b['loa_high']:+.0f}$]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results_rev")
    ap.add_argument("--tex", default="../paper/generated")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_split", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.tex, exist_ok=True)
    runs = load_all(a.res)
    cands = [c for c in CANDIDATES if c in runs]
    out, macros = {}, []

    def mac(n, v):
        macros.append(f"\\newcommand{{\\{n}}}{{{v}}}")

    # ---------------- A. participant-balanced kappa
    rowsA = []
    for cfg, label in [("full", "Full model"), ("noMask", "HR only (no mask)"),
                       ("noMask_unweighted", "HR only + unweighted"), ("noCSA", "No augmentation"),
                       ("hgb", "HR features + GBT")]:
        if cfg not in runs:
            continue
        cells = []
        for ds in DS:
            cms = config_cms(runs, cfg, ds)
            subj = next(iter(runs[cfg].values()))[0][ds]["subj"]
            pooled = pooled_kappa(cms)
            pb = participant_kappa(cms, subj)
            ci = boot_ci(lambda ii, pick: participant_kappa(cms, subj, pick), subj, n_boot=a.n_boot // 4)
            cells.append(f"{pooled:.2f} & {fmt_ci(pb, ci)}")
            out.setdefault("participant_balanced", {}).setdefault(cfg, {})[ds] = {"pooled": pooled, "balanced": pb, "ci": ci}
            if cfg == "full":
                mac(f"PB{ds.replace('BIDSleep', 'Bid')}", f"{pb:.2f}")
        rowsA.append(f"{label} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.tex, "tab_balanced.tex"), "w").write("\n".join(rowsA) + "\n")

    # ---------------- B. combined configuration and corrections
    rowsB = []
    for cfg, corr, label in [("full", False, "Full model"), ("full", True, "Full model + prior removal"),
                             ("noMask_unweighted", False, "HR only + unweighted"),
                             ("noMask_unweighted", True, "HR only + unweighted + prior removal")]:
        if cfg not in runs:
            continue
        cells = []
        for ds in TGT:
            cms = config_cms(runs, cfg, ds, correct=corr)
            subj = next(iter(runs[cfg].values()))[0][ds]["subj"]
            k = pooled_kappa(cms)
            ci = boot_ci(lambda ii, pick: pooled_kappa(cms, ii), subj, n_boot=a.n_boot // 4)
            pred_wake = 100 * float(np.mean([c.sum(0)[0] / c.sum() for c in cms.sum(1)]))
            nl = night_level(runs, cfg, ds, corr)
            cells.append(f"{fmt_ci(k, ci)} & {pred_wake:.1f} & {fmt_ba(nl['TST'])}")
            out.setdefault("combined", {}).setdefault(label, {})[ds] = {"kappa": k, "ci": ci, "pred_wake": pred_wake,
                                                                         "TST": nl["TST"], "WASO": nl["WASO"]}
            tag = {"Full model": "Full", "Full model + prior removal": "FullPR",
                   "HR only + unweighted": "Comb", "HR only + unweighted + prior removal": "CombPR"}[label]
            dtag = "Walch" if ds == "Walch" else "Bid"
            mac(f"K{tag}{dtag}", f"{k:.2f}")
            mac(f"KCI{tag}{dtag}", f"{ci[0]:.2f}--{ci[1]:.2f}")
            mac(f"W{tag}{dtag}", f"{pred_wake:.1f}")
            mac(f"TST{tag}{dtag}", f"{nl['TST']['bias']:+.0f}")
            mac(f"TSTLo{tag}{dtag}", f"{nl['TST']['loa_low']:+.0f}")
            mac(f"TSTHi{tag}{dtag}", f"{nl['TST']['loa_high']:+.0f}")
        rowsB.append(f"{label} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.tex, "tab_combined.tex"), "w").write("\n".join(rowsB) + "\n")

    # ---------------- C. selection after seeing target data
    options = [(c, corr) for c in cands for corr in (False, True)]
    cm_cache = {(c, corr, ds): config_cms(runs, c, ds, corr) for c, corr in options for ds in TGT}
    subj_of = {ds: next(iter(runs["full"].values()))[0][ds]["subj"] for ds in TGT}

    LAB = {"full": "Full model", "unweighted": "Unweighted loss", "noMask": "HR only", "maskDrop": "Mask dropout",
           "ffill": "Forward-filled gaps", "interp": "Interpolated gaps, no mask", "noMask_unweighted": "HR only + unweighted",
           "aug_sparse": "Smoothing + resampling only", "norm_first60": "First-60-min norm.", "norm_causal": "Causal norm.",
           "norm_population": "Population norm."}

    def name(o):
        return LAB.get(o[0], o[0]) + (" + prior removal" if o[1] else "")

    rowsC = []
    # cross-cohort
    for sel_ds, ev_ds in [("Walch", "BIDSleep"), ("BIDSleep", "Walch")]:
        best = max(options, key=lambda o: pooled_kappa(cm_cache[(o[0], o[1], sel_ds)]))
        k_best = pooled_kappa(cm_cache[(best[0], best[1], ev_ds)])
        k_full = pooled_kappa(cm_cache[("full", False, ev_ds)])
        subj = subj_of[ev_ds]
        cb, cf = cm_cache[(best[0], best[1], ev_ds)], cm_cache[("full", False, ev_ds)]
        ci = boot_ci(lambda ii, pick: pooled_kappa(cb, ii) - pooled_kappa(cf, ii), subj, n_boot=a.n_boot // 4)
        out.setdefault("selection", {})[f"choose_on_{sel_ds}"] = {"chosen": name(best), "eval_on": ev_ds,
                                                                  "kappa": k_best, "delta_vs_full": k_best - k_full, "ci": ci}
        rowsC.append(f"Choose on {sel_ds}, test on {ev_ds} & {name(best).replace('_', '\\_')} & {k_best:.2f} & "
                     f"${k_best - k_full:+.2f}$ [${ci[0]:+.2f}$, ${ci[1]:+.2f}$] \\\\")
        mac(f"XSel{sel_ds.replace('BIDSleep', 'Bid')}", name(best).replace("_", "\\_"))
        mac(f"XSelK{sel_ds.replace('BIDSleep', 'Bid')}", f"{k_best:.2f}")
        mac(f"XSelD{sel_ds.replace('BIDSleep', 'Bid')}", f"{k_best - k_full:+.2f}")
        mac(f"XSelCI{sel_ds.replace('BIDSleep', 'Bid')}", f"{ci[0]:+.2f} to {ci[1]:+.2f}")
    # split-half within each target
    rng = np.random.default_rng(1)
    for ds in TGT:
        subj = subj_of[ds]
        uniq = np.unique(subj)
        deltas, chosen = [], []
        for _ in range(a.n_split):
            perm = rng.permutation(uniq)
            A, B = perm[: uniq.size // 2], perm[uniq.size // 2:]
            iA, iB = np.flatnonzero(np.isin(subj, A)), np.flatnonzero(np.isin(subj, B))
            best = max(options, key=lambda o: pooled_kappa(cm_cache[(o[0], o[1], ds)], iA))
            chosen.append(name(best))
            deltas.append(pooled_kappa(cm_cache[(best[0], best[1], ds)], iB) - pooled_kappa(cm_cache[("full", False, ds)], iB))
        deltas = np.array(deltas)
        top = max(set(chosen), key=chosen.count)
        out.setdefault("selection", {})[f"split_half_{ds}"] = {"mean_delta": float(deltas.mean()),
                                                               "pct": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
                                                               "share_positive": float((deltas > 0).mean()),
                                                               "most_chosen": top, "most_chosen_share": chosen.count(top) / len(chosen)}
        rowsC.append(f"Split-half within {ds} & {top.replace('_', '\\_')} ({100 * chosen.count(top) / len(chosen):.0f}\\,\\% of splits) & -- & "
                     f"${deltas.mean():+.2f}$ [${np.percentile(deltas, 2.5):+.2f}$, ${np.percentile(deltas, 97.5):+.2f}$] \\\\")
        d = ds.replace("BIDSleep", "Bid")
        mac(f"SHD{d}", f"{deltas.mean():+.2f}")
        mac(f"SHCI{d}", f"{np.percentile(deltas, 2.5):+.2f} to {np.percentile(deltas, 97.5):+.2f}")
        mac(f"SHPos{d}", f"{100 * (deltas > 0).mean():.0f}")
    open(os.path.join(a.tex, "tab_selection.tex"), "w").write("\n".join(rowsC) + "\n")

    open(os.path.join(a.tex, "macros_v4.tex"), "w").write("\n".join(macros) + "\n")
    with open(os.path.join(a.res, "posthoc_v4.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
