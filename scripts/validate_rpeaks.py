"""R-peak detector validation (review item 2.6).

(a) Against manual beat annotations: MIT-BIH Arrhythmia Database (PhysioNet, open),
    all 48 records, lead 0, +/-150 ms matching tolerance.
      python scripts/validate_rpeaks.py --mitdb /data/mitdb --out results_rev/rpeaks_mitdb.json
(b) Against an independent detector on HMC itself: wfdb's XQRS on a random subset of
    HMC nights (first 60 min of each), +/-150 ms tolerance.
      python scripts/validate_rpeaks.py --hmc /data/hmc-sleep-staging/1.1 --n_hmc 20 \
          --out results_rev/rpeaks_hmc.json
Reports sensitivity (Se), positive predictive value (PPV), F1, and the median timing
offset of the detected peak relative to the reference (the detector marks the peak of
the QRS energy envelope, so a constant offset is expected and does not affect IHR).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ppgsleep.signal_proc import detect_ecg_beats  # noqa: E402

BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
TOL = 0.150


def match(det, ref, tol=TOL):
    det, ref = np.sort(det), np.sort(ref)
    used = np.zeros(det.size, bool)
    tp, offs = 0, []
    j = 0
    for r in ref:
        while j < det.size and det[j] < r - tol:
            j += 1
        k = j
        best = None
        while k < det.size and det[k] <= r + tol:
            if not used[k] and (best is None or abs(det[k] - r) < abs(det[best] - r)):
                best = k
            k += 1
        if best is not None:
            used[best] = True
            tp += 1
            offs.append(det[best] - r)
    fn, fp = ref.size - tp, det.size - tp
    se = tp / max(tp + fn, 1)
    ppv = tp / max(tp + fp, 1)
    return {"tp": tp, "fn": fn, "fp": fp, "se": se, "ppv": ppv,
            "f1": 2 * se * ppv / max(se + ppv, 1e-12), "offset_ms_median": 1000 * float(np.median(offs)) if offs else None}


def agg(rows):
    tp, fn, fp = (sum(r[k] for r in rows) for k in ("tp", "fn", "fp"))
    se, ppv = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return {"records": len(rows), "tp": tp, "fn": fn, "fp": fp, "se": se, "ppv": ppv,
            "f1": 2 * se * ppv / max(se + ppv, 1e-12),
            "offset_ms_median": float(np.median([r["offset_ms_median"] for r in rows if r["offset_ms_median"] is not None]))}


def run_mitdb(root):
    import wfdb
    rows = []
    for hea in sorted(glob.glob(os.path.join(root, "*.hea"))):
        rec = hea[:-4]
        if not os.path.exists(rec + ".atr"):
            continue
        sig, f = wfdb.rdsamp(rec, channels=[0])
        ann = wfdb.rdann(rec, "atr")
        ref = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS]) / f["fs"]
        det = detect_ecg_beats(sig[:, 0], f["fs"])
        r = match(det, ref)
        r["record"] = os.path.basename(rec)
        rows.append(r)
    return {"per_record": rows, "overall": agg(rows)}


def run_hmc(root, n, seed=0, minutes=60):
    import pyedflib
    from wfdb.processing import xqrs_detect
    rec_dir = os.path.join(root, "recordings") if os.path.isdir(os.path.join(root, "recordings")) else root
    edfs = sorted(p for p in glob.glob(os.path.join(rec_dir, "SN*.edf")) if not p.endswith("_sleepscoring.edf"))
    rng = np.random.default_rng(seed)
    pick = [edfs[i] for i in rng.choice(len(edfs), size=min(n, len(edfs)), replace=False)]
    rows = []
    for edf in pick:
        with pyedflib.EdfReader(edf) as f:
            labels = f.getSignalLabels()
            m = next((lbl for lbl in labels if "ECG" in lbl.upper()), None)
            if m is None:
                continue
            i = labels.index(m)
            fs = f.getSampleFrequency(i)
            x = f.readSignal(i)[: int(minutes * 60 * fs)]
        ref = xqrs_detect(sig=x, fs=fs, verbose=False) / fs
        r = match(detect_ecg_beats(x, fs), ref)
        r["record"] = os.path.basename(edf)
        rows.append(r)
    return {"per_record": rows, "overall": agg(rows), "reference": "wfdb XQRS", "minutes": minutes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mitdb")
    ap.add_argument("--hmc")
    ap.add_argument("--n_hmc", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run_mitdb(a.mitdb) if a.mitdb else run_hmc(a.hmc, a.n_hmc)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["overall"], indent=1))


if __name__ == "__main__":
    main()
