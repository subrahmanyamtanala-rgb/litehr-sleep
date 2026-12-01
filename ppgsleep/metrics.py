"""Epoch-level and night-level metrics, with subject-level bootstrap CIs."""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from .config import N_CLASSES


def epoch_metrics(y, p):
    m = y >= 0
    y, p = y[m], p[m]
    return {"acc": accuracy_score(y, p),
            "kappa": cohen_kappa_score(y, p, labels=list(range(N_CLASSES))),
            "macro_f1": f1_score(y, p, average="macro", labels=list(range(N_CLASSES)), zero_division=0),
            "f1_per_class": f1_score(y, p, average=None, labels=list(range(N_CLASSES)), zero_division=0).tolist(),
            "cm": confusion_matrix(y, p, labels=list(range(N_CLASSES))).tolist(),
            "n_epochs": int(m.sum())}


def sleep_parameters(stages):
    """Night summary from a 4-class hypnogram (minutes / %). Unscored epochs ignored."""
    s = stages[stages >= 0]
    if s.size == 0:
        return {}
    asleep = s > 0
    idx = np.flatnonzero(asleep)
    tst = asleep.sum() * 0.5
    if idx.size == 0:
        return {"TST": 0.0, "SE": 0.0, "SOL": s.size * 0.5, "WASO": 0.0, "Deep%": 0.0, "REM%": 0.0}
    sol = idx[0] * 0.5
    waso = (~asleep[idx[0]: idx[-1] + 1]).sum() * 0.5
    return {"TST": tst, "SE": 100 * tst / (s.size * 0.5), "SOL": sol, "WASO": waso,
            "Deep%": 100 * (s == 2).sum() / max(asleep.sum(), 1),
            "REM%": 100 * (s == 3).sum() / max(asleep.sum(), 1)}


def bland_altman(ref, est):
    d = np.asarray(est) - np.asarray(ref)
    bias, sd = d.mean(), d.std(ddof=1) if d.size > 1 else 0.0
    return {"bias": bias, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}


def bootstrap_ci(per_night, key, n_boot=2000, seed=0):
    """Resample nights (subjects) with replacement; recompute pooled metric."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(per_night), len(per_night))
        y = np.concatenate([per_night[i][0] for i in idx])
        p = np.concatenate([per_night[i][1] for i in idx])
        vals.append(epoch_metrics(y, p)[key])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
