"""Step 1 of the revision pipeline: load every dataset once, cache it, and write the
dataset accounting (inclusion/exclusion, subject counts, split identifiers).

  python scripts/prepare_data.py --hmc /data/hmc-sleep-staging/1.1 \
      --walch /data/sleep-accel --bidsleep /data/bidsleep-dataset/1.0.1 --out cache/
  python scripts/prepare_data.py --synthetic --out cache_syn/      # smoke test

Writes cache/<dataset>.npz, cache/accounting.json, cache/split.json.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ppgsleep.data.cache import save_cached  # noqa: E402


def subject_split(nights, seed=0, frac=(0.7, 0.1)):
    subjects = sorted({n.get("subject", n["id"]) for n in nights})
    rng = np.random.default_rng(seed)
    perm = [subjects[i] for i in rng.permutation(len(subjects))]
    a, b = round(frac[0] * len(perm)), round((frac[0] + frac[1]) * len(perm))
    return {"train": sorted(perm[:a]), "val": sorted(perm[a:b]), "test": sorted(perm[b:])}


def summarise(name, nights, log):
    st = Counter(r["status"] for r in log)
    reasons = Counter(r["reason"] for r in log if r["status"] == "excluded")
    qc = [n["qc"] for n in nights]
    out = {"dataset": name, "found": len(log) if log else len(nights), "included": len(nights),
           "excluded": st.get("excluded", 0), "exclusion_reasons": dict(reasons),
           "subjects": len({n.get("subject", n["id"]) for n in nights}),
           "nights_per_subject_max": max(Counter(n.get("subject", n["id"]) for n in nights).values()),
           "epochs_scored_labels": int(sum(q.get("n_scored_labels", 0) for q in qc)),
           "epochs_scored_used": int(sum(q.get("n_scored_used", 0) for q in qc)),
           "valid_frac_median": float(np.median([q.get("valid_frac", np.nan) for q in qc]))}
    if qc and "n_beats" in qc[0]:
        nb = sum(q["n_beats"] for q in qc)
        nr = sum(q["n_rejected"] for q in qc)
        out.update({"beats_detected": int(nb), "beats_rejected": int(nr),
                    "beats_rejected_pct": 100.0 * nr / max(nb, 1),
                    "beats_rejected_pct_per_night_median": float(np.median(
                        [100.0 * q["n_rejected"] / max(q["n_beats"], 1) for q in qc]))})
    if qc and "label_key" in qc[0]:
        out["label_keys"] = dict(Counter(q["label_key"] for q in qc))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hmc")
    ap.add_argument("--walch")
    ap.add_argument("--bidsleep")
    ap.add_argument("--bidsleep_label", default="expert_label")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--split_seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sets, logs = {}, {}
    if a.synthetic:
        from ppgsleep.data.synthetic import synth_dataset
        sets["HMC"] = synth_dataset(30, seed=1)
        sets["Walch"] = synth_dataset(8, seed=2, consumer=True)
        sets["BIDSleep"] = synth_dataset(12, seed=3, consumer=True, nights_per_subject=3)
        logs = {k: [] for k in sets}
    else:
        if a.hmc:
            from ppgsleep.data.hmc import load_hmc
            logs["HMC"] = []
            sets["HMC"] = load_hmc(a.hmc, log=logs["HMC"])
        if a.walch:
            from ppgsleep.data.walch import load_walch
            logs["Walch"] = []
            sets["Walch"] = load_walch(a.walch, log=logs["Walch"])
        if a.bidsleep:
            from ppgsleep.data.bidsleep import load_bidsleep
            logs["BIDSleep"] = []
            sets["BIDSleep"] = load_bidsleep(a.bidsleep, label_key=a.bidsleep_label, log=logs["BIDSleep"])
    acc = {}
    for name, nights in sets.items():
        save_cached(nights, os.path.join(a.out, f"{name}.npz"))
        acc[name] = summarise(name, nights, logs.get(name, []))
        acc[name]["records"] = logs.get(name, [])
        print(name, {k: v for k, v in acc[name].items() if k != "records"})
    if "HMC" in sets:
        split = subject_split(sets["HMC"], a.split_seed)
        acc["HMC"]["split_counts"] = {k: len(v) for k, v in split.items()}
        with open(os.path.join(a.out, "split.json"), "w") as f:
            json.dump({"seed": a.split_seed, **split}, f, indent=1)
    with open(os.path.join(a.out, "accounting.json"), "w") as f:
        json.dump(acc, f, indent=1)


if __name__ == "__main__":
    main()
