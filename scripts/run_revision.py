"""Step 2: train every revision configuration over several seeds and save per-night
class probabilities. Resumable: finished (config, seed) files are skipped.

  python scripts/run_revision.py --cache cache/ --out results_rev/
  python scripts/run_revision.py --cache cache/ --out results_rev/ --configs full noMask --seeds 5
  python scripts/run_revision.py --cache cache_syn/ --out rev_syn/ --quick    # smoke test

Outputs (results_rev/):
  preds/<config>_s<seed>.npz      probabilities per night for HMC-test, Walch, BIDSleep (+ meta)
  models/full_s<seed>.pt          checkpoints of the proposed model
  fewshot/full_s<seed>.json       head-only recalibration, participant-level draws
  env.json                        hardware / software / latency / memory report
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ppgsleep.baselines import fit_feature_baseline, predict_feature_baseline  # noqa: E402
from ppgsleep.config import TrainConfig  # noqa: E402
from ppgsleep.data.cache import load_cached  # noqa: E402
from ppgsleep.experiment import (CONFIGS, calibrate_head, kappa_of, predict_proba,  # noqa: E402
                                 prepare, train)
from ppgsleep.model import count_params, macs_per_epoch  # noqa: E402
from ppgsleep.preprocess import population_stats  # noqa: E402
from ppgsleep.quant import quantise_w8a8, quantise_weights  # noqa: E402

TARGETS = ("Walch", "BIDSleep")


def save_preds(path, sets_probs, sets_nights, extra):
    arrs, meta = {}, {"extra": extra, "sets": {}}
    for ds, probs in sets_probs.items():
        nights = sets_nights[ds]
        meta["sets"][ds] = {"ids": [n["id"] for n in nights],
                            "subjects": [str(n.get("subject", n["id"])) for n in nights]}
        for i, (p, n) in enumerate(zip(probs, nights)):
            arrs[f"{ds}__p{i}"] = p.astype(np.float16)
            arrs[f"{ds}__y{i}"] = n["y"].astype(np.int8)
    arrs["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrs)


def env_report(model, inp, night):
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    cpu = sh("lscpu | grep 'Model name' | head -1 | cut -d: -f2") or platform.processor()
    torch.set_num_threads(1)
    from ppgsleep.preprocess import finalize
    x = torch.from_numpy(finalize(night["xb"], inp))[None]
    acts = []
    hooks = [m.register_forward_hook(lambda mod, i, o: acts.append(o.numel()))
             for m in model.modules() if len(list(m.children())) == 0]
    with torch.no_grad():
        model.eval()
        model(x)
        for h in hooks:
            h.remove()
        t0 = time.perf_counter()
        for _ in range(20):
            model(x)
        lat = (time.perf_counter() - t0) / 20 * 1000
    return {"cpu_model": cpu, "machine": platform.machine(), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "threads": 1, "batch_size": 1, "night_epochs": int(x.shape[1]),
            "latency_ms_fp32_full_night": lat, "latency_ms_per_epoch": lat / x.shape[1],
            "largest_activation_kB_fp32": 4 * max(acts) / 1024,
            "sum_activations_kB_fp32": 4 * sum(acts) / 1024,
            "process_peak_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "params": count_params(model), "macs_per_epoch": macs_per_epoch(model.cfg),
            "mac_convention": "multiply-accumulates of all Conv1d layers (incl. projection and head); "
                              "BatchNorm, GELU, pooling and residual additions excluded"}


def fewshot(model, inp, nights, draws, ks=(1, 3, 5)):
    by = {}
    for n in nights:
        by.setdefault(str(n.get("subject", n["id"])), []).append(n)
    subj = sorted(by)
    res = {}
    for k in ks:
        if k >= len(subj):
            continue
        rows = []
        for d in range(draws):
            rng = np.random.default_rng(1000 + d)
            perm = [subj[i] for i in rng.permutation(len(subj))]
            cal = [by[s][int(rng.integers(len(by[s])))] for s in perm[:k]]
            ev = [n for s in perm[k:] for n in by[s]]
            m = calibrate_head(model, cal, inp, seed=d)
            r = kappa_of(predict_proba(m, ev, inp), ev)
            rows.append({"draw": d, "cal_subjects": perm[:k], "kappa": r["kappa"], "acc": r["acc"],
                         "macro_f1": r["macro_f1"]})
        res[str(k)] = rows
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results_rev")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS) + ["hgb"])
    ap.add_argument("--seeds", type=int, default=None, help="override per-config seed count")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--fewshot_draws", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.steps, a.fewshot_draws = 2, 5, 2
    for d in ("preds", "models", "fewshot"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)

    hmc = load_cached(os.path.join(a.cache, "HMC.npz"))
    split = json.load(open(os.path.join(a.cache, "split.json")))
    part = {k: [n for n in hmc if str(n.get("subject", n["id"])) in set(split[k])] for k in ("train", "val", "test")}
    targets = {t: load_cached(os.path.join(a.cache, f"{t}.npz")) for t in TARGETS
               if os.path.exists(os.path.join(a.cache, f"{t}.npz"))}
    pop = population_stats(part["train"])
    print("HMC split:", {k: len(v) for k, v in part.items()}, "targets:", {k: len(v) for k, v in targets.items()},
          "population median/IQR:", pop)
    tc = TrainConfig(epochs=a.epochs)
    log = print if not a.quick else (lambda *_: None)

    for name in a.configs:
        if name == "hgb":
            cfg = CONFIGS["full"]
            n_seeds = a.seeds or 3
        else:
            cfg = CONFIGS[name]
            n_seeds = a.seeds or cfg.seeds
        for seed in range(n_seeds):
            path = os.path.join(a.out, "preds", f"{name}_s{seed}.npz")
            if os.path.exists(path):
                print("skip", path)
                continue
            t0 = time.time()
            tr, inp = prepare(part["train"], cfg, pop)
            va, _ = prepare(part["val"], cfg, pop)
            te, _ = prepare(part["test"], cfg, pop)
            tg = {k: prepare(v, cfg, pop)[0] for k, v in targets.items()}
            sets_nights = {"HMC": te, **tg}
            if name == "hgb":
                clf = fit_feature_baseline(tr, seed=seed)
                probs = {k: predict_feature_baseline(clf, v) for k, v in sets_nights.items()}
                train_prior = np.bincount(np.concatenate([n["y"][n["y"] >= 0] for n in tr]), minlength=4)
                extra = {"config": "hgb", "seed": seed,
                         "train_label_prior": (train_prior / train_prior.sum()).tolist(),
                         "train_pred_prior": np.concatenate(predict_feature_baseline(clf, tr)).mean(0).tolist()}
                save_preds(path, probs, sets_nights, extra)
                print(f"{name} s{seed}: HMC kappa {kappa_of(probs['HMC'], te)['kappa']:.3f} ({time.time() - t0:.0f}s)")
                continue
            model, info = train(cfg, tr, va, seed + 42, tc, a.steps, log)
            probs = {k: predict_proba(model, v, inp) for k, v in sets_nights.items()}
            tr_probs = predict_proba(model, tr, inp)
            lab = np.concatenate([n["y"][n["y"] >= 0] for n in tr])
            extra = {"config": name, "seed": seed, "train_seed": seed + 42, **info,
                     "train_label_prior": (np.bincount(lab, minlength=4) / lab.size).tolist(),
                     "train_pred_prior": np.concatenate(
                         [p[n["y"] >= 0] for p, n in zip(tr_probs, tr)]).mean(0).tolist()}
            save_preds(path, probs, sets_nights, extra)
            msg = " ".join(f"{k} {kappa_of(probs[k], v)['kappa']:.3f}" for k, v in sets_nights.items())
            print(f"{name} s{seed}: {msg} ({time.time() - t0:.0f}s)")
            if name == "full":
                torch.save(model.state_dict(), os.path.join(a.out, "models", f"full_s{seed}.pt"))
                # simulated int8
                rng = np.random.default_rng(0)
                from ppgsleep.experiment import _windows
                calib = [_windows(tr, 240, 8, rng, cfg, inp, train=False)[0] for _ in range(8)]
                for qname, qm in (("full_w8", quantise_weights(model)), ("full_w8a8", quantise_w8a8(model, calib))):
                    qp = {k: predict_proba(qm, v, inp) for k, v in sets_nights.items()}
                    save_preds(os.path.join(a.out, "preds", f"{qname}_s{seed}.npz"), qp, sets_nights,
                               {**extra, "config": qname})
                fs = {t: fewshot(model, inp, v, a.fewshot_draws) for t, v in tg.items()}
                with open(os.path.join(a.out, "fewshot", f"full_s{seed}.json"), "w") as f:
                    json.dump(fs, f)
                if seed == 0:
                    with open(os.path.join(a.out, "env.json"), "w") as f:
                        json.dump(env_report(model, inp, te[0]), f, indent=1)


if __name__ == "__main__":
    main()
