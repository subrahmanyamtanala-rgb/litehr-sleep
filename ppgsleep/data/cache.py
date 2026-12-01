"""Night cache (npz, no pickle). Stores the raw 2-Hz grid so that every input
variant (normalisation, gap handling, channels) can be rebuilt without reloading EDFs.
Old caches with only x/y are still readable (h/m are reconstructed as unavailable)."""
import json
import os

import numpy as np


def save_cached(nights, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    arrs = {"ids": np.array([n["id"] for n in nights]),
            "dataset": np.array([n["dataset"] for n in nights]),
            "subject": np.array([str(n.get("subject", n["id"])) for n in nights]),
            "qc": np.array([json.dumps(n.get("qc", {})) for n in nights])}
    for i, n in enumerate(nights):
        for k in ("h", "m", "y", "x", "act"):
            if k in n:
                arrs[f"{k}_{i}"] = n[k]
    np.savez_compressed(path, **arrs)


def load_cached(path):
    from ..preprocess import make_input
    d = np.load(path, allow_pickle=False)
    ids, ds = d["ids"], d["dataset"]
    subj = d["subject"] if "subject" in d else ids
    qc = d["qc"] if "qc" in d else np.array(["{}"] * len(ids))
    out = []
    for i in range(len(ids)):
        n = {"id": str(ids[i]), "dataset": str(ds[i]), "subject": str(subj[i]), "qc": json.loads(str(qc[i])),
             "y": d[f"y_{i}"]}
        if f"h_{i}" in d:
            n["h"], n["m"] = d[f"h_{i}"], d[f"m_{i}"]
            n["x"] = make_input(n)
        else:  # legacy cache (v2): only the default input is available
            n["x"] = d[f"x_{i}"]
        if f"act_{i}" in d:
            n["act"] = d[f"act_{i}"]
        out.append(n)
    return out
