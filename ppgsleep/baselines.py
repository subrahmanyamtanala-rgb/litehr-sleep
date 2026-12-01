"""Non-deep baseline: hand-crafted heart-rate features + gradient-boosted trees.

Per-epoch features from the normalised heart-rate channel z (and validity mask),
plus multi-scale temporal context (centred rolling means over +/-2, +/-5, +/-15
epochs) and elapsed time in the night. Training features are computed on both the
clean and one CSA-augmented copy of each source night, so the baseline gets the same
augmentation advantage as the network.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .augment import augment_window


def _roll(v, k):
    if k == 0:
        return v
    ker = np.ones(2 * k + 1)
    num = np.convolve(v, ker, mode="same")
    den = np.convolve(np.ones_like(v), ker, mode="same")
    return num / den


def epoch_features(xb):
    """xb: (L, 2, 60) base input [z, m] -> (L, F) features."""
    z, m = xb[:, 0], xb[:, 1]
    valid = m > 0
    cnt = np.maximum(valid.sum(1), 1)
    mean = (z * valid).sum(1) / cnt
    sd = np.sqrt(((z - mean[:, None]) ** 2 * valid).sum(1) / cnt)
    zmax = np.where(valid, z, -9).max(1)
    zmin = np.where(valid, z, 9).min(1)
    zmax[cnt <= 1], zmin[cnt <= 1] = 0, 0
    tt = np.arange(z.shape[1]) - z.shape[1] / 2
    slope = ((z - mean[:, None]) * tt * valid).sum(1) / np.maximum((tt ** 2 * valid).sum(1), 1)
    mad = (np.abs(np.diff(z, axis=1)) * (valid[:, 1:] & valid[:, :-1])).sum(1) / cnt
    vf = valid.mean(1)
    base = [mean, sd, zmax - zmin, slope, mad, vf]
    ctx = []
    for k in (2, 5, 15):
        ctx += [_roll(mean, k), _roll(sd, k), mean - _roll(mean, k), _roll(mad, k)]
    elapsed = np.arange(len(mean)) / 120.0
    return np.stack(base + ctx + [elapsed], axis=1).astype(np.float32)


def fit_feature_baseline(train_nights, seed=0, class_weights=(1.0, 0.7, 1.4, 1.1)):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for n in train_nights:
        for aug in (False, True):
            xb = augment_window(n["xb"], rng, "csa") if aug else n["xb"]
            X.append(epoch_features(xb))
            Y.append(n["y"])
    X, Y = np.concatenate(X), np.concatenate(Y)
    keep = Y >= 0
    X, Y = X[keep], Y[keep]
    w = np.asarray(class_weights)[Y] if class_weights is not None else None
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)
    clf.fit(X, Y, sample_weight=w)
    return clf


def predict_feature_baseline(clf, nights):
    out = []
    for n in nights:
        p = clf.predict_proba(epoch_features(n["xb"]))
        full = np.zeros((p.shape[0], 4), np.float32)
        full[:, clf.classes_] = p
        out.append(full)
    return out
