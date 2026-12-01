"""Main experiment driver.

Protocol (see paper Sec. 3.5):
  E1  in-domain:   train/val/test split of MESA by subject (70/10/20)
  E2  zero-shot:   MESA-trained model applied unchanged to DREAMT, Walch-AW, BIDSleep-AW
  E3  few-shot:    head-only calibration with k labelled target nights, evaluated on the
                   remaining target subjects (repeated over 5 random draws)
  E4  ablations:   no CSA augmentation / no mask channel / no TCN (epoch-only)

Example:
  python scripts/run_experiments.py --mesa /data/mesa --dreamt /data/dreamt \
         --walch /data/sleep-accel --bidsleep /data/bidsleep --out results/
Use --synthetic to run the whole pipeline on synthetic nights (smoke test only).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ppgsleep.config import ModelConfig, TrainConfig  # noqa: E402
from ppgsleep.export import deployment_report, export_onnx  # noqa: E402
from ppgsleep.metrics import bland_altman, bootstrap_ci, sleep_parameters  # noqa: E402
from ppgsleep.train import calibrate_head, evaluate, train_source  # noqa: E402


def _subject_key(nt):
    return nt.get("subject", nt["id"])


def split(nights, seed=0, frac=(0.7, 0.1)):
    """Subject-disjoint train/val/test split."""
    rng = np.random.default_rng(seed)
    by_subj = {}
    for nt in nights:
        by_subj.setdefault(_subject_key(nt), []).append(nt)
    subjs = list(by_subj.keys())
    perm = [subjs[i] for i in rng.permutation(len(subjs))]
    a, b = round(frac[0] * len(perm)), round((frac[0] + frac[1]) * len(perm))
    return ([nt for s in perm[:a] for nt in by_subj[s]],
            [nt for s in perm[a:b] for nt in by_subj[s]],
            [nt for s in perm[b:] for nt in by_subj[s]])


def strip_mask(nights):
    """Return shallow copies of nights with only the IHR channel (channel 0)."""
    return [{**nt, "x": nt["x"][:, :1]} for nt in nights]


def summarise(model, nights, name, out):
    m, per = evaluate(model, nights)
    lo, hi = bootstrap_ci(per, "kappa", n_boot=500)
    params = [(sleep_parameters(y), sleep_parameters(np.where(y >= 0, p, -1))) for y, p in per]
    ba = {k: bland_altman([r[k] for r, _ in params], [e[k] for _, e in params])
          for k in ["TST", "SE", "WASO", "Deep%", "REM%"] if params and k in params[0][0]}
    res = {"dataset": name, **m, "kappa_ci95": [lo, hi], "bland_altman": ba, "n_nights": len(nights)}
    with open(os.path.join(out, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"[{name}] kappa {m['kappa']:.3f} ({lo:.3f}-{hi:.3f}) acc {m['acc']:.3f} mF1 {m['macro_f1']:.3f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ["mesa", "hmc", "dreamt", "walch", "bidsleep"]:
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", default="results")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--kshot", type=int, nargs="+", default=[1, 3, 5])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    targets = {}
    if a.synthetic:
        from ppgsleep.data.synthetic import synth_dataset
        source = synth_dataset(60, seed=1)
        targets["SYN-consumer"] = synth_dataset(20, seed=2, consumer=True)
    else:
        if a.mesa:
            from ppgsleep.data.mesa import load_mesa
            source = load_mesa(a.mesa)
        elif a.hmc:
            if a.hmc.endswith(".npz"):
                from ppgsleep.data.cache import load_cached
                source = load_cached(a.hmc)
            else:
                from ppgsleep.data.hmc import load_hmc
                source = load_hmc(a.hmc)
        else:
            ap.error("Provide --mesa, --hmc, or --synthetic")
        if a.dreamt:
            from ppgsleep.data.dreamt import load_dreamt
            targets["DREAMT"] = load_dreamt(a.dreamt)
        if a.walch:
            from ppgsleep.data.walch import load_walch
            targets["Walch-AW"] = load_walch(a.walch)
        if a.bidsleep:
            from ppgsleep.data.bidsleep import load_bidsleep
            targets["BIDSleep-AW"] = load_bidsleep(a.bidsleep)

    tr, va, te = split(source)
    tc = TrainConfig(epochs=a.epochs)
    mc = ModelConfig()
    model = train_source(tr, va, mc, tc, augment=True, steps_per_epoch=a.steps)
    summarise(model, te, "source_test", a.out)
    for name, nights in targets.items():
        summarise(model, nights, f"zeroshot_{name}", a.out)

    # few-shot head calibration (subject-disjoint, even for multi-night cohorts)
    for name, nights in targets.items():
        by_subj = {}
        for nt in nights:
            by_subj.setdefault(_subject_key(nt), []).append(nt)
        subjs = list(by_subj.keys())
        for k in a.kshot:
            if k >= len(subjs):
                continue
            ks = []
            for rep in range(5):
                rng = np.random.default_rng(rep)
                perm = [subjs[i] for i in rng.permutation(len(subjs))]
                cal_subjs = set(perm[:k])
                cal = [by_subj[s][int(rng.integers(len(by_subj[s])))] for s in perm[:k]]
                ev = [nt for nt in nights if _subject_key(nt) not in cal_subjs]
                m_k = calibrate_head(model, cal, seed=rep)
                ks.append(evaluate(m_k, ev)[0]["kappa"])
            print(f"[{name}] {k}-shot kappa {np.mean(ks):.3f} +/- {np.std(ks):.3f}")
            with open(os.path.join(a.out, f"fewshot_{name}_k{k}.json"), "w") as f:
                json.dump({"k": k, "kappa_reps": ks}, f)

    # E4 ablations: no CSA / no mask channel / no TCN (per-epoch)
    abl_no_csa = train_source(tr, va, mc, tc, augment=False, steps_per_epoch=a.steps, log=lambda *_: None)
    for name, nights in targets.items():
        summarise(abl_no_csa, nights, f"ablation_noCSA_{name}", a.out)

    mc_nomask = ModelConfig(in_channels=1)
    abl_no_mask = train_source(strip_mask(tr), strip_mask(va), mc_nomask, tc,
                               augment=True, steps_per_epoch=a.steps, log=lambda *_: None)
    for name, nights in targets.items():
        summarise(abl_no_mask, strip_mask(nights), f"ablation_noMask_{name}", a.out)

    mc_notcn = ModelConfig(seq_levels=0)
    abl_no_tcn = train_source(tr, va, mc_notcn, tc, augment=True, steps_per_epoch=a.steps, log=lambda *_: None)
    for name, nights in targets.items():
        summarise(abl_no_tcn, nights, f"ablation_noTCN_{name}", a.out)

    rep = deployment_report(model)
    export_onnx(model, os.path.join(a.out, "litehr_sleep.onnx"))
    with open(os.path.join(a.out, "deployment.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("deployment:", rep)


if __name__ == "__main__":
    main()
