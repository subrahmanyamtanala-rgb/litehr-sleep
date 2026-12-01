"""Consumer-stream augmentation (CSA).

Clinical PPG gives beat-to-beat IHR; consumer watches typically expose a
smoothed HR value every few seconds, rounded to integer bpm, with gaps when
the optical signal is poor. CSA makes source-domain training windows look like
that, so the network does not learn to rely on beat-level detail that the
target devices never deliver. Operates on a (L, C, S) window in normalised space.
"""
import numpy as np


def _flatten(x):
    L, C, S = x.shape
    return x.transpose(1, 0, 2).reshape(C, L * S)


def _unflatten(f, L, S):
    C = f.shape[0]
    return f.reshape(C, L, S).transpose(1, 0, 2)


def _valid_mask(f):
    return (f[1] > 0) if f.shape[0] > 1 else np.ones(f.shape[1], dtype=bool)


def sparse_sampling(f, rng, fs=2.0):
    """Keep one sample every 2-10 s (irregular), then linearly re-interpolate."""
    T = f.shape[1]
    valid = _valid_mask(f)
    t, keep = 0.0, []
    while t < T / fs:
        keep.append(int(t * fs))
        t += rng.uniform(2.0, 10.0)
    keep = np.clip(np.array(keep), 0, T - 1)
    keep = keep[valid[keep]]  # only valid samples
    if keep.size < 4:
        return f
    # moving-average smoothing over ~5 s mimics on-device HR filtering
    k = 10
    sm = np.convolve(f[0], np.ones(k) / k, mode="same")
    f = f.copy()
    f[0] = np.interp(np.arange(T), keep, sm[keep]) * valid
    return f


def quantise(f, rng):
    """Round to integer bpm. In normalised units one bpm = 1/IQR, IQR ~ U(4, 12) bpm."""
    step = 1.0 / rng.uniform(4.0, 12.0)
    f = f.copy()
    f[0] = np.round(f[0] / step) * step
    return f


def dropout_gaps(f, rng, fs=2.0):
    """Insert 1-4 gaps of 30 s - 5 min (lost optical contact)."""
    f = f.copy()
    T = f.shape[1]
    for _ in range(rng.integers(1, 5)):
        g = int(rng.uniform(30, 300) * fs)
        s = rng.integers(0, max(1, T - g))
        f[0, s:s + g] = 0.0
        if f.shape[0] > 1:
            f[1, s:s + g] = 0.0
    return f


def scale_offset(f, rng):
    f = f.copy()
    valid = _valid_mask(f)
    f[0] = (f[0] * rng.uniform(0.8, 1.2) + rng.normal(0, 0.1)) * valid
    return f


def consumer_stream_augment(x, rng, p_sparse=0.5, p_quantise=0.5, p_gap=0.5):
    L, C, S = x.shape
    f = _flatten(x)
    if rng.random() < p_sparse:
        f = sparse_sampling(f, rng)
    if rng.random() < p_quantise:
        f = quantise(f, rng)
    if rng.random() < p_gap:
        f = dropout_gaps(f, rng)
    f = scale_offset(f, rng)
    return _unflatten(f, L, S).astype(np.float32)


def gaussian_noise(f, rng, sd=0.2):
    f = f.copy()
    valid = _valid_mask(f)
    f[0] = (f[0] + rng.normal(0, sd, f.shape[1])) * valid
    return f


AUG_MODES = ("csa", "none", "noise", "gaps", "sparse", "quant")


def augment_window(x, rng, mode="csa", p=0.5):
    """Augmentation variants compared in the revision (all include the random
    gain/offset step so that only the named component differs):
      csa    sparse sampling + quantisation + gaps (each with prob. p)
      noise  additive Gaussian noise (conventional augmentation), prob. p
      gaps   optical-contact gaps only, prob. p
      sparse smoothing + irregular resampling only, prob. p
      quant  integer-bpm quantisation only, prob. p
      none   no augmentation at all (not even gain/offset)
    """
    if mode == "none":
        return x
    if mode == "csa":
        return consumer_stream_augment(x, rng, p, p, p)
    L, C, S = x.shape
    f = _flatten(x)
    step = {"noise": gaussian_noise, "gaps": dropout_gaps, "sparse": sparse_sampling, "quant": quantise}[mode]
    if rng.random() < p:
        f = step(f, rng)
    f = scale_offset(f, rng)
    return _unflatten(f, L, S).astype(np.float32)
