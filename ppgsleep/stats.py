"""Statistics for the revision.

- participant-level (cluster) bootstrap: resample participants, keep all their nights
- per-class precision / recall / F1
- unsupervised prior adaptation (Saerens et al., 2002, EM) and source-prior removal
- expected calibration error
- HMM / Viterbi smoothing of per-epoch probabilities
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

from .metrics import bland_altman, sleep_parameters

LABELS = [0, 1, 2, 3]


def pooled_metrics(ys, preds):
    y = np.concatenate(ys)
    p = np.concatenate(preds)
    m = y >= 0
    y, p = y[m], p[m]
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (y, p), 1)
    return {"kappa": float(cohen_kappa_score(y, p, labels=LABELS)), "acc": float((y == p).mean()),
            "macro_f1": float(f1.mean()), "precision": pr.tolist(), "recall": rc.tolist(),
            "f1": f1.tolist(), "support": sup.tolist(), "cm": cm.tolist(),
            "pred_frac": (np.bincount(p, minlength=4) / p.size).tolist(),
            "ref_frac": (np.bincount(y, minlength=4) / y.size).tolist(), "n_epochs": int(m.sum())}


def cluster_bootstrap(ys, preds, groups, keys=("kappa", "acc", "macro_f1"), n_boot=2000, seed=0):
    """95 % percentile CIs, resampling *groups* (participants) with replacement."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = {k: [] for k in keys}
    vals.update({f"f1_{c}": [] for c in LABELS})
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        r = pooled_metrics([ys[i] for i in ii], [preds[i] for i in ii])
        for k in keys:
            vals[k].append(r[k])
        for c in LABELS:
            vals[f"f1_{c}"].append(r["f1"][c])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def em_prior_adaptation(probs, train_prior, n_iter=100, tol=1e-6):
    """Saerens-Latinne-Decaestecker EM: estimate the target class prior from unlabelled
    posteriors and re-weight them. probs: (N, C) pooled over the target set."""
    p = np.asarray(probs, float)
    pt = np.asarray(train_prior, float)
    q = pt.copy()
    for _ in range(n_iter):
        w = p * (q / pt)
        w /= w.sum(1, keepdims=True)
        q_new = w.mean(0)
        if np.abs(q_new - q).max() < tol:
            q = q_new
            break
        q = q_new
    w = p * (q / pt)
    return w / w.sum(1, keepdims=True), q


def reweight(probs, factor):
    w = np.asarray(probs) * np.asarray(factor)
    return w / w.sum(-1, keepdims=True)


def ece(probs, y, n_bins=15):
    m = y >= 0
    p, y = probs[m], y[m]
    conf, pred = p.max(1), p.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)


def transition_matrix(ys, eps=1.0):
    T = np.full((4, 4), eps)
    for y in ys:
        a, b = y[:-1], y[1:]
        ok = (a >= 0) & (b >= 0)
        np.add.at(T, (a[ok], b[ok]), 1)
    return T / T.sum(1, keepdims=True)


def viterbi(probs, T, prior):
    """Treat per-epoch posteriors / prior as scaled likelihoods."""
    lik = np.log(np.clip(probs / prior, 1e-12, None))
    logT = np.log(T)
    L = probs.shape[0]
    dp = np.zeros((L, 4))
    bp = np.zeros((L, 4), int)
    dp[0] = np.log(prior) + lik[0]
    for t in range(1, L):
        s = dp[t - 1][:, None] + logT
        bp[t] = s.argmax(0)
        dp[t] = s.max(0) + lik[t]
    path = np.zeros(L, int)
    path[-1] = dp[-1].argmax()
    for t in range(L - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path


def night_parameters(ys, preds):
    rows = []
    for y, p in zip(ys, preds):
        r, e = sleep_parameters(y), sleep_parameters(np.where(y >= 0, p, -1))
        if r and e:
            rows.append((r, e))
    out = {}
    for k in ["TST", "SE", "WASO", "Deep%", "REM%"]:
        out[k] = bland_altman([r[k] for r, _ in rows], [e[k] for _, e in rows])
    out["n_nights"] = len(rows)
    return out


def per_night_kappa(ys, preds):
    out = []
    for y, p in zip(ys, preds):
        m = y >= 0
        out.append(float(cohen_kappa_score(y[m], p[m], labels=LABELS)) if m.sum() > 10 else np.nan)
    return np.array(out)
