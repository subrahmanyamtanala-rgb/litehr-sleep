"""Step 3: turn saved predictions into every table, figure and number in the
revised manuscript. Nothing is typed by hand: the manuscript \\input{}s the files
written to --tex.

  python scripts/analyse_revision.py --cache cache/ --res results_rev/ \
      --tex ../paper/generated --fig ../paper/figures

Statistics
  * Seeds: metrics are computed per seed; tables give the seed mean (and s.d.).
  * 95 % CIs: participant-level cluster bootstrap (2000 resamples). In each resample,
    participants are drawn with replacement, all their nights are kept, and the metric
    is averaged over seeds; the CI thus reflects between-participant uncertainty of the
    seed-averaged metric.
  * Differences between configurations use the same resamples (paired bootstrap).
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
from ppgsleep.stats import ece, em_prior_adaptation, reweight, transition_matrix, viterbi  # noqa: E402

DS = ("HMC", "Walch", "BIDSleep")
DSN = {"HMC": "HMC test", "Walch": "Walch", "BIDSleep": "BIDSleep"}
CLS = ["W", "L", "D", "R"]
N_BOOT = 2000


# ------------------------------------------------------------------ loading
def load_preds(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    out = {}
    for ds, m in meta["sets"].items():
        n = len(m["ids"])
        out[ds] = {"subjects": np.array(m["subjects"]), "ids": m["ids"],
                   "p": [d[f"{ds}__p{i}"].astype(np.float32) for i in range(n)],
                   "y": [d[f"{ds}__y{i}"].astype(int) for i in range(n)]}
    return out, meta["extra"]


def load_all(res):
    runs = {}
    for f in sorted(glob.glob(os.path.join(res, "preds", "*_s*.npz"))):
        m = re.match(r"(.+)_s(\d+)\.npz", os.path.basename(f))
        runs.setdefault(m.group(1), {})[int(m.group(2))] = load_preds(f)
    return runs


# ------------------------------------------------------------------ metrics from confusion matrices
def night_cms(y_list, pred_list):
    cms = np.zeros((len(y_list), 4, 4))
    for i, (y, p) in enumerate(zip(y_list, pred_list)):
        m = y >= 0
        np.add.at(cms[i], (y[m], p[m]), 1)
    return cms


def cm_metrics(cm):
    N = cm.sum()
    if N == 0:
        return {"kappa": np.nan, "acc": np.nan, "macro_f1": np.nan}
    po = np.trace(cm) / N
    pe = (cm.sum(0) * cm.sum(1)).sum() / N ** 2
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    pre = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = np.where(pre + rec > 0, 2 * pre * rec / np.maximum(pre + rec, 1e-12), 0)
    return {"kappa": (po - pe) / (1 - pe) if pe < 1 else 0.0, "acc": po, "macro_f1": f1.mean(),
            "precision": pre, "recall": rec, "f1": f1,
            "pred_frac": cm.sum(0) / N, "ref_frac": cm.sum(1) / N}


class Boot:
    """Participant-cluster bootstrap index sets, shared across configurations (paired)."""

    def __init__(self, subjects, n_boot=N_BOOT, seed=0):
        rng = np.random.default_rng(seed)
        uniq, inv = np.unique(subjects, return_inverse=True)
        self.members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        self.draws = [rng.integers(0, len(uniq), len(uniq)) for _ in range(n_boot)]
        self.n_subj = len(uniq)

    def counts(self, n_nights):
        """(n_boot, n_nights) multiplicity of each night in each resample."""
        C = np.zeros((len(self.draws), n_nights))
        for b, dr in enumerate(self.draws):
            for g in dr:
                C[b, self.members[g]] += 1
        return C


def seed_cms(run, ds, transform=None):
    """list over seeds of per-night CM arrays."""
    out = []
    for s in sorted(run):
        r = run[s][0][ds]
        preds = [transform(p, r, run[s][1]) if transform else p.argmax(-1) for p in r["p"]]
        out.append(night_cms(r["y"], preds))
    return out


def summarise_cfg(run, ds, boot_counts, transform=None, keys=("kappa", "acc", "macro_f1")):
    cms = seed_cms(run, ds, transform)
    per_seed = [cm_metrics(c.sum(0)) for c in cms]
    res = {k: float(np.mean([m[k] for m in per_seed])) for k in keys}
    res.update({f"{k}_sd": float(np.std([m[k] for m in per_seed])) for k in keys})
    for k in ("precision", "recall", "f1", "pred_frac", "ref_frac"):
        res[k] = np.mean([m[k] for m in per_seed], 0).tolist()
    res["n_seeds"] = len(cms)
    res["cm"] = np.mean([c.sum(0) for c in cms], 0).tolist()
    boot = {k: [] for k in keys}
    boot.update({f"f1_{c}": [] for c in range(4)})
    for b in range(boot_counts.shape[0]):
        w = boot_counts[b][:, None, None]
        ms = [cm_metrics((c * w).sum(0)) for c in cms]
        for k in keys:
            boot[k].append(np.mean([m[k] for m in ms]))
        for c in range(4):
            boot[f"f1_{c}"].append(np.mean([m["f1"][c] for m in ms]))
    res["ci"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boot.items()}
    res["_boot_kappa"] = np.array(boot["kappa"])
    return res


# ------------------------------------------------------------------ formatting
def f2(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def ci(c):
    if c is None or any(x is None or not np.isfinite(x) for x in c):
        return "(--)"
    if min(c) < 0:  # signed interval: avoid "---" from a negative upper bound
        s = lambda x: "$0.00$" if abs(x) < 0.005 else f"${x:+.2f}$"
        return f"[{s(c[0])}, {s(c[1])}]"
    return f"({f2(c[0])}--{f2(c[1])})"


def write(path, s):
    with open(path, "w") as f:
        f.write(s)


def macro(name, val):
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--res", default="results_rev")
    ap.add_argument("--tex", default="../paper/generated")
    ap.add_argument("--fig", default="../paper/figures")
    a = ap.parse_args()
    os.makedirs(a.tex, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6})

    runs = load_all(a.res)
    acc = json.load(open(os.path.join(a.cache, "accounting.json")))
    macros = ""
    summary = {}

    # shared bootstrap per dataset (subjects taken from the 'full' run)
    ref = runs["full"][min(runs["full"])][0]
    boots = {ds: Boot(ref[ds]["subjects"]) for ds in DS if ds in ref}
    counts = {ds: boots[ds].counts(len(ref[ds]["y"])) for ds in boots}
    dsets = [d for d in DS if d in boots]

    # ---------------- accounting table
    rows = []
    for ds in dsets:
        A = acc.get(ds, {})
        reasons = "; ".join(f"{k}: {v}" for k, v in A.get("exclusion_reasons", {}).items()) or "none"
        sc = A.get("split_counts")
        split = f"{sc['train']}/{sc['val']}/{sc['test']}" if sc else "test only"
        rej = f"{A['beats_rejected_pct']:.1f}" if "beats_rejected_pct" in A else "n/a"
        rows.append(f"{ds} & {A.get('found', '--')} & {A.get('included', '--')} & {reasons} & "
                    f"{A.get('subjects', '--')} & {A.get('nights_per_subject_max', '--')} & "
                    f"{A.get('epochs_scored_used', 0):,} & {split} & {rej} \\\\".replace(",", "{,}"))
        macros += macro(f"N{ds}Nights", A.get("included", "--")) + macro(f"N{ds}Subj", A.get("subjects", "--"))
        if sc:
            macros += macro(f"N{ds}Train", sc["train"]) + macro(f"N{ds}Val", sc["val"]) + macro(f"N{ds}Test", sc["test"])
        if "beats_rejected_pct" in A:
            macros += macro("HMCBeatsRejPct", f"{A['beats_rejected_pct']:.1f}")
    write(os.path.join(a.tex, "tab_accounting.tex"), "\n".join(rows) + "\n")

    # ---------------- stream statistics (source / CSA / targets)
    from ppgsleep.data.cache import load_cached
    qcs = {ds: [n["qc"] for n in load_cached(os.path.join(a.cache, f"{ds}.npz"))] for ds in dsets}
    cols = {"HMC (ECG)": [q for q in qcs["HMC"]], "CSA on HMC": [q["csa"] for q in qcs["HMC"] if "csa" in q]}
    for ds in dsets[1:]:
        cols[ds] = qcs[ds]

    def med(lst, k, scale=1.0):
        v = [q[k] for q in lst if k in q]
        return np.median(v) * scale if v else np.nan

    def iq(lst, k):
        v = [q[k] for q in lst if k in q]
        return f"{np.median(v):.1f}" if v else "--"
    stat_rows = [
        ("Sampling interval, median (s)", lambda L: f"{med(L, 'dt_median'):.2f}"),
        ("Sampling interval, IQR (s)", lambda L: f"{med(L, 'dt_q25'):.2f}--{med(L, 'dt_q75'):.2f}"),
        ("Integer-valued samples (\\%)", lambda L: f"{med(L, 'frac_integer', 100):.0f}"),
        ("Gaps $>$10\\,s per hour", lambda L: f"{med(L, 'gap_count_per_h'):.2f}"),
        ("Gap duration, median (s)", lambda L: iq(L, "gap_dur_median")),
        ("Night HR s.d. (bpm)", lambda L: f"{med(L, 'hr_sd'):.1f}"),
        ("$|\\Delta$HR$|$ between samples, median (bpm)", lambda L: f"{med(L, 'abs_diff_median'):.2f}"),
        ("Valid 2-Hz grid points (\\%)", lambda L: f"{med(L, 'valid_frac', 100):.0f}" if any('valid_frac' in q for q in L) else "--"),
    ]
    head = " & ".join(cols)
    body = "\n".join(f"{lab} & " + " & ".join(fn(L) for L in cols.values()) + " \\\\" for lab, fn in stat_rows)
    write(os.path.join(a.tex, "tab_streams.tex"),
          f"\\begin{{tabular}}{{l{'c' * len(cols)}}}\n\\toprule\n Statistic (median over nights) & {head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")

    # ---------------- missingness vs reference stage (does the mask carry stage information?)
    rows = []
    for ds in dsets:
        nights_ = load_cached(os.path.join(a.cache, f"{ds}.npz"))
        if ds == "HMC":
            nights_ = [n for n in nights_ if str(n.get("subject", n["id"])) in set(json.load(open(os.path.join(a.cache, "split.json")))["test"])]
        vf = {c: [] for c in range(4)}
        gap_ep = {c: [0, 0] for c in range(4)}
        for n in nights_:
            m_ep = n["m"].mean(1)
            for c in range(4):
                sel = n["y"] == c
                vf[c] += m_ep[sel].tolist()
                gap_ep[c][0] += int((m_ep[sel] < 1).sum())
                gap_ep[c][1] += int(sel.sum())
        cells = [f"{100 * np.mean(vf[c]):.1f} / {100 * gap_ep[c][0] / max(gap_ep[c][1], 1):.1f}" for c in range(4)]
        rows.append(f"{DSN[ds]} & " + " & ".join(cells) + " \\\\")
    write(os.path.join(a.tex, "tab_missing.tex"), "\n".join(rows) + "\n")

    # ---------------- main results (full model)
    full = {ds: summarise_cfg(runs["full"], ds, counts[ds]) for ds in dsets}
    summary["full"] = {ds: {k: v for k, v in full[ds].items() if not k.startswith("_")} for ds in dsets}
    rows = []
    for ds in dsets:
        r = full[ds]
        rows.append(f"{DSN[ds]} & {r['n_seeds']} & {f2(r['kappa'])} $\\pm$ {f2(r['kappa_sd'])} {ci(r['ci']['kappa'])} & "
                    f"{100 * r['acc']:.1f} ({100 * r['ci']['acc'][0]:.1f}--{100 * r['ci']['acc'][1]:.1f}) & "
                    f"{f2(r['macro_f1'])} {ci(r['ci']['macro_f1'])} \\\\")
        tag = {"HMC": "Hmc", "Walch": "Walch", "BIDSleep": "Bid"}[ds]
        macros += (macro(f"Kappa{tag}", f2(r["kappa"])) + macro(f"KappaSD{tag}", f2(r["kappa_sd"])) +
                   macro(f"KappaCI{tag}", f"{f2(r['ci']['kappa'][0])}--{f2(r['ci']['kappa'][1])}") +
                   macro(f"PredWake{tag}", f"{100 * r['pred_frac'][0]:.1f}") +
                   macro(f"RefWake{tag}", f"{100 * r['ref_frac'][0]:.1f}") +
                   macro(f"RecallLight{tag}", f"{100 * r['recall'][1]:.0f}"))
    write(os.path.join(a.tex, "tab_main.tex"), "\n".join(rows) + "\n")

    rows = []
    for ds in dsets:
        r = full[ds]
        for c in range(4):
            rows.append(f"{DSN[ds] if c == 0 else ''} & {CLS[c]} & {100 * r['ref_frac'][c]:.1f} & {100 * r['pred_frac'][c]:.1f} & "
                        f"{f2(r['precision'][c])} & {f2(r['recall'][c])} & {f2(r['f1'][c])} {ci(r['ci'][f'f1_{c}'])} \\\\")
        rows.append("\\midrule" if ds != dsets[-1] else "")
    write(os.path.join(a.tex, "tab_perclass.tex"), "\n".join(rows) + "\n")

    # ---------------- configurations vs full (paired participant bootstrap)
    groups = [
        ("Architecture and loss", ["noTCN", "unweighted"]),
        ("Validity-mask study", ["noMask", "maskOnly", "maskDrop", "ffill", "interp", "noMask_unweighted"]),
        ("Augmentation", ["noCSA", "aug_noise", "aug_gaps", "aug_sparse", "aug_quant"]),
        ("Normalisation", ["norm_first60", "norm_causal", "norm_population"]),
        ("Baselines", ["hgb"]),
        ("Simulated int8", ["full_w8", "full_w8a8"]),
    ]
    from ppgsleep.experiment import CONFIGS
    label = {k: v.note for k, v in CONFIGS.items()}
    label.update({"noTCN": "No TCN (per-epoch)", "unweighted": "Unweighted loss",
                  "noMask": "HR only (no mask)", "maskOnly": "Mask only", "maskDrop": "Mask dropout 0.5",
                  "ffill": "Forward-filled gaps + mask", "interp": "Interpolated gaps, no mask",
                  "noMask_unweighted": "HR only + unweighted", "noCSA": "No augmentation",
                  "aug_noise": "Noise only", "aug_gaps": "Gaps only", "aug_sparse": "Smoothing + resampling only",
                  "aug_quant": "Quantisation only", "norm_first60": "First-60-min norm.",
                  "norm_causal": "Causal norm.", "norm_population": "Population norm."})
    label.update({"hgb": "HR features + GBT", "full_w8": "int8 weights",
                  "full_w8a8": "int8 weights + activations", "full": "Full model"})
    all_res = {"full": full}
    rows = [f"Full model & {runs['full'].__len__()} & " +
            " & ".join(f"{f2(full[ds]['kappa'])} {ci(full[ds]['ci']['kappa'])} & --" for ds in dsets) + " \\\\"]
    for gname, names in groups:
        present = [n for n in names if n in runs]
        if not present:
            continue
        rows.append(f"\\midrule\n\\multicolumn{{{2 + 2 * len(dsets)}}}{{l}}{{\\emph{{{gname}}}}} \\\\")
        for n in present:
            res = {ds: summarise_cfg(runs[n], ds, counts[ds]) for ds in dsets}
            all_res[n] = res
            cells = []
            for ds in dsets:
                d = res[ds]["_boot_kappa"] - full[ds]["_boot_kappa"]
                dm = res[ds]["kappa"] - full[ds]["kappa"]
                cells.append(f"{f2(res[ds]['kappa'])} $\\pm$ {f2(res[ds]['kappa_sd'])} & "
                             f"{'+' if dm >= 0 else ''}{f2(dm)} {ci([np.percentile(d, 2.5), np.percentile(d, 97.5)])}")
            rows.append(f"{label.get(n, n)} & {len(runs[n])} & " + " & ".join(cells) + " \\\\")
            summary[n] = {ds: {k: v for k, v in res[ds].items() if not k.startswith("_")} for ds in dsets}
            for ds in dsets:
                tag = {"HMC": "Hmc", "Walch": "Walch", "BIDSleep": "Bid"}[ds]
                macros += macro(f"Kappa{re.sub('[^A-Za-z]', '', n.title())}{tag}", f2(res[ds]["kappa"]))
    write(os.path.join(a.tex, "tab_configs.tex"), "\n".join(rows) + "\n")

    # ---------------- HMM smoothing on per-epoch model (is the TCN just smoothing?)
    hmc_all = load_cached(os.path.join(a.cache, "HMC.npz"))
    split = json.load(open(os.path.join(a.cache, "split.json")))
    tr_y = [n["y"] for n in hmc_all if n["subject"] in set(split["train"])]
    T = transition_matrix(tr_y)
    lab = np.concatenate([y[y >= 0] for y in tr_y])
    prior = np.bincount(lab, minlength=4) / lab.size
    rows = []
    for n, tf, lab_ in [("noTCN", None, "Per-epoch network"),
                        ("noTCN", lambda p, r, e: viterbi(p, T, np.asarray(e["train_pred_prior"])), "Per-epoch + HMM"),
                        ("hgb", None, "HR features + GBT"),
                        ("full", None, "Full model (TCN)")]:
        if n not in runs:
            continue
        cells = []
        for ds in dsets:
            r = summarise_cfg(runs[n], ds, counts[ds], tf)
            cells.append(f"{f2(r['kappa'])} {ci(r['ci']['kappa'])}")
        rows.append(f"{lab_} & " + " & ".join(cells) + " \\\\")
    write(os.path.join(a.tex, "tab_smoothing.tex"), "\n".join(rows) + "\n")

    # ---------------- prior correction & calibration
    def tf_remove(p, r, e):
        return reweight(p, np.asarray(e["train_label_prior"]) / np.asarray(e["train_pred_prior"])).argmax(-1)

    rows, prior_sum = [], {}
    for ds in dsets:
        for name, kind in [("none", None), ("source-prior removal", "remove"), ("EM prior adaptation", "em")]:
            ks, wk, ec, tst = [], [], [], []
            for s in sorted(runs["full"]):
                allsets, e = runs["full"][s]
                r = allsets[ds]
                P = r["p"]
                if kind == "remove":
                    P = [reweight(p, np.asarray(e["train_label_prior"]) / np.asarray(e["train_pred_prior"])) for p in P]
                elif kind == "em":
                    allp = np.concatenate(P)
                    _, q = em_prior_adaptation(allp, e["train_pred_prior"])
                    P = [reweight(p, q / np.asarray(e["train_pred_prior"])) for p in P]
                preds = [p.argmax(-1) for p in P]
                m = cm_metrics(night_cms(r["y"], preds).sum(0))
                ks.append(m["kappa"])
                wk.append(100 * m["pred_frac"][0])
                ec.append(ece(np.concatenate(P), np.concatenate(r["y"])))
                pars = [(sleep_parameters(y), sleep_parameters(np.where(y >= 0, q, -1))) for y, q in zip(r["y"], preds)]
                pars = [(x, z) for x, z in pars if x and z]
                tst.append(np.mean([z["TST"] - x["TST"] for x, z in pars]))
            rows.append(f"{DSN[ds] if name == 'none' else ''} & {name} & {f2(np.mean(ks))} & {np.mean(wk):.1f} & "
                        f"{np.mean(tst):+.0f} & {np.mean(ec):.3f} \\\\")
            prior_sum[f"{ds}_{kind}"] = {"kappa": np.mean(ks), "pred_wake": np.mean(wk), "tst_bias": np.mean(tst), "ece": np.mean(ec)}
        rows.append("\\midrule" if ds != dsets[-1] else "")
    summary["prior"] = prior_sum
    write(os.path.join(a.tex, "tab_prior.tex"), "\n".join(rows) + "\n")

    # ---------------- few-shot
    fs_files = sorted(glob.glob(os.path.join(a.res, "fewshot", "full_s*.json")))
    rows = []
    for ds in dsets[1:]:
        zs = full[ds]["kappa"]
        cells = [f2(zs)]
        for k in ("1", "3", "5"):
            v = [r["kappa"] for f in fs_files for r in json.load(open(f)).get(ds, {}).get(k, [])]
            cells.append(f"{f2(np.mean(v))} $\\pm$ {f2(np.std(v))} ({100 * np.mean(np.array(v) < zs):.0f}\\,\\%)" if v else "--")
        rows.append(f"{DSN[ds]} & " + " & ".join(cells) + " \\\\")
    write(os.path.join(a.tex, "tab_fewshot.tex"), "\n".join(rows) + "\n")

    # ---------------- Bland-Altman: nights pooled and participant-averaged
    rows = []
    for ds in dsets:
        seeds = sorted(runs["full"])
        rr = runs["full"][seeds[0]][0][ds]
        diffs = {k: [] for k in ["TST", "SE", "WASO", "Deep%", "REM%"]}
        subj = []
        for i, (y, s) in enumerate(zip(rr["y"], rr["subjects"])):
            # seed-averaged class probabilities -> one hypnogram per night
            pm = np.mean([runs["full"][sd][0][ds]["p"][i] for sd in seeds], 0)
            x, z = sleep_parameters(y), sleep_parameters(np.where(y >= 0, pm.argmax(-1), -1))
            if x and z:
                for k in diffs:
                    diffs[k].append((x[k], z[k]))
                subj.append(s)
        subj = np.array(subj)
        for k in diffs:
            ref_, est = np.array([d[0] for d in diffs[k]]), np.array([d[1] for d in diffs[k]])
            b = bland_altman(ref_, est)
            if len(np.unique(subj)) < len(subj):
                us = np.unique(subj)
                bp = bland_altman([ref_[subj == u].mean() for u in us], [est[subj == u].mean() for u in us])
                extra_ = f"{bp['bias']:+.1f} [{bp['loa_low']:+.1f}, {bp['loa_high']:+.1f}]"
            else:
                extra_ = "="
            rows.append(f"{DSN[ds] + f' ($n$={len(subj)}/{len(np.unique(subj))})' if k == 'TST' else ''} & {k.replace('%', ' (\\%)')} & "
                        f"{b['bias']:+.1f} [{b['loa_low']:+.1f}, {b['loa_high']:+.1f}] & {extra_} \\\\")
        rows.append("\\midrule" if ds != dsets[-1] else "")
    write(os.path.join(a.tex, "tab_ba.tex"), "\n".join(rows) + "\n")

    # ---------------- environment
    env_p = os.path.join(a.res, "env.json")
    if os.path.exists(env_p):
        env = json.load(open(env_p))
        macros += (macro("EnvCPU", env["cpu_model"].replace("_", "\\_").replace("(R)", "").replace("(TM)", "")) +
                   macro("EnvTorch", env["torch"].split("+")[0]) + macro("EnvPython", env["python"]) +
                   macro("EnvLatency", f"{env['latency_ms_fp32_full_night']:.1f}") +
                   macro("EnvNightEpochs", env["night_epochs"]) +
                   macro("EnvActPeak", f"{env['largest_activation_kB_fp32']:.0f}") +
                   macro("EnvActSum", f"{env['sum_activations_kB_fp32']:.0f}"))
    for tag, fn in (("Mit", "rpeaks_mitdb.json"), ("HmcX", "rpeaks_hmc.json")):
        fp = os.path.join(a.res, fn)
        if os.path.exists(fp):
            o = json.load(open(fp))["overall"]
            macros += (macro(f"Rp{tag}Se", f"{100 * o['se']:.2f}") + macro(f"Rp{tag}PPV", f"{100 * o['ppv']:.2f}") +
                       macro(f"Rp{tag}Fone", f"{100 * o['f1']:.2f}") + macro(f"Rp{tag}N", o["records"]) +
                       macro(f"Rp{tag}Off", f"{o['offset_ms_median']:.0f}"))
    macros += macro("NSeedsFull", len(runs["full"]))
    write(os.path.join(a.tex, "macros.tex"), macros)

    # ---------------- figures
    fig, axs = plt.subplots(1, len(dsets), figsize=(7.2, 2.6))
    for ax, ds in zip(np.atleast_1d(axs), dsets):
        cm = np.array(full[ds]["cm"])
        n_ref = cm.sum(1)
        cmn = cm / np.maximum(n_ref[:, None], 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7.3,
                        color="white" if cmn[i, j] > 0.55 else "#222")
        ax.set_xticks(range(4), CLS)
        ax.set_yticks(range(4), [f"{c}\n{100 * n / n_ref.sum():.0f}%" for c, n in zip(CLS, n_ref)])
        ax.set_xlabel("predicted")
        ax.set_title(f"{DSN[ds]}\n$\\kappa$ = {full[ds]['kappa']:.2f} (seed mean)", fontsize=8)
    np.atleast_1d(axs)[0].set_ylabel("reference (share of epochs)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "fig5_confusion.pdf"), bbox_inches="tight")
    plt.close(fig)

    # forest plot of kappa differences vs full
    names = [n for _, ns in groups for n in ns if n in all_res and n in runs]
    fig, axs = plt.subplots(1, len(dsets) - 1, figsize=(7.2, 0.28 * len(names) + 1.0), sharey=True)
    for ax, ds in zip(np.atleast_1d(axs), dsets[1:]):
        for i, n in enumerate(names):
            d = all_res[n][ds]["_boot_kappa"] - full[ds]["_boot_kappa"]
            mdiff = all_res[n][ds]["kappa"] - full[ds]["kappa"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            col = "#2a6f97" if lo > 0 else ("#c8553d" if hi < 0 else "#8d99ae")
            ax.plot([lo, hi], [i, i], color=col, lw=1.2)
            ax.plot(mdiff, i, "o", color=col, ms=3.5)
        ax.axvline(0, color="#444", lw=0.6)
        ax.set_title(f"{DSN[ds]}: $\\Delta\\kappa$ vs full model", fontsize=8)
        ax.set_xlabel("$\\Delta\\kappa$ (95 % participant-bootstrap CI)")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    np.atleast_1d(axs)[0].set_yticks(range(len(names)), [label.get(n, n) for n in names], fontsize=7)
    np.atleast_1d(axs)[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "fig6_configs.pdf"), bbox_inches="tight")
    plt.close(fig)

    # wake analysis: per-night predicted vs reference wake fraction
    fig, axs = plt.subplots(1, len(dsets), figsize=(7.2, 2.4), sharey=True)
    for ax, ds in zip(np.atleast_1d(axs), dsets):
        r = runs["full"][min(runs["full"])][0][ds]
        rw, pw = [], []
        for y, p in zip(r["y"], r["p"]):
            m = y >= 0
            rw.append(100 * (y[m] == 0).mean())
            pw.append(100 * (p.argmax(-1)[m] == 0).mean())
        ax.scatter(rw, pw, s=6, color="#2a6f97", alpha=0.6, lw=0)
        ax.plot([0, 100], [0, 100], color="#444", lw=0.6)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(DSN[ds], fontsize=8)
        ax.set_xlabel("reference wake (% of night)")
    np.atleast_1d(axs)[0].set_ylabel("predicted wake (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.fig, "fig7_wake.pdf"), bbox_inches="tight")
    plt.close(fig)

    # few-shot figure
    if fs_files:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for ds, col in zip(dsets[1:], ["#c8553d", "#2a6f97"]):
            ks_, m, lo, hi = [0], [full[ds]["kappa"]], [0], [0]
            for k in ("1", "3", "5"):
                v = np.array([r["kappa"] for f in fs_files for r in json.load(open(f)).get(ds, {}).get(k, [])])
                if v.size == 0:
                    continue
                ks_.append(int(k))
                m.append(v.mean())
                lo.append(v.mean() - np.percentile(v, 10))
                hi.append(np.percentile(v, 90) - v.mean())
            ax.errorbar(ks_, m, yerr=[lo, hi], marker="o", ms=3, lw=1, capsize=2, color=col, label=DSN[ds])
        ax.set_xticks([0, 1, 3, 5])
        ax.set_xlabel("labelled target participants $k$")
        ax.set_ylabel("$\\kappa$ (mean, 10th-90th pct.)")
        ax.legend(frameon=False, fontsize=7)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.fig, "fig8_fewshot.pdf"), bbox_inches="tight")
        plt.close(fig)

    with open(os.path.join(a.res, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("tables ->", a.tex, " figures ->", a.fig)


if __name__ == "__main__":
    main()
