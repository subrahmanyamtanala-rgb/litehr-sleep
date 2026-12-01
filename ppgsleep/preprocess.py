"""Input construction from the raw 2-Hz heart-rate grid.

Separates three choices that the review asked to test independently:
  norm   : how h (bpm) is turned into z   - 'night' | 'first60' | 'causal' | 'population'
  gaps   : what z holds where m = 0       - 'zero' | 'ffill' | 'interp'
  chans  : which channels the network sees - 'zm' (z + mask) | 'z' | 'm'

Default (night, zero, zm) reproduces the representation of the v2 manuscript,
except that the IQR is floored at 1 bpm (previously 1e-3 bpm).
"""
from dataclasses import dataclass

import numpy as np

from .config import SAMPLES_PER_EPOCH

IQR_FLOOR = 1.0
CLIP = 6.0
MIN_VALID = 60          # samples (30 s) needed before statistics are trusted
WIN_CAUSAL_S = 3600     # causal look-back window (60 min)
FS = 2.0


@dataclass(frozen=True)
class InputConfig:
    norm: str = "night"
    gaps: str = "zero"
    chans: str = "zm"
    pop_median: float = 60.0   # replaced by training-set values for 'population'
    pop_iqr: float = 8.0

    @property
    def n_channels(self):
        return 2 if self.chans == "zm" else 1


def _stats(v):
    med = float(np.median(v))
    iqr = max(float(np.subtract(*np.percentile(v, [75, 25]))), IQR_FLOOR)
    return med, iqr


def normalise(h, m, strategy="night", pop=(60.0, 8.0)):
    """h, m: flat arrays (T,). Returns z with z = 0 where m = 0 (before gap handling)."""
    h = np.asarray(h, float)
    valid = (np.asarray(m) > 0) & np.isfinite(h)
    z = np.zeros_like(h)
    if valid.sum() < MIN_VALID and strategy != "population":
        strategy = "population"
    if strategy == "night":
        med, iqr = _stats(h[valid])
        z = (h - med) / iqr
    elif strategy == "first60":
        first = valid & (np.arange(h.size) < int(3600 * FS))
        src = h[first] if first.sum() >= MIN_VALID else h[valid]
        med, iqr = _stats(src)
        z = (h - med) / iqr
    elif strategy == "population":
        z = (h - pop[0]) / max(pop[1], IQR_FLOOR)
    elif strategy == "causal":
        # statistics recomputed once per 30-s epoch from the preceding 60 min of
        # valid samples (expanding window at the start; population prior until
        # MIN_VALID samples exist). Uses no future data.
        S = SAMPLES_PER_EPOCH
        W = int(WIN_CAUSAL_S * FS)
        for e0 in range(0, h.size, S):
            e1 = min(e0 + S, h.size)
            lo = max(0, e1 - W)
            v = h[lo:e1][valid[lo:e1]]
            med, iqr = _stats(v) if v.size >= MIN_VALID else (pop[0], max(pop[1], IQR_FLOOR))
            z[e0:e1] = (h[e0:e1] - med) / iqr
    else:
        raise ValueError(strategy)
    z = np.clip(np.nan_to_num(z, nan=0.0), -CLIP, CLIP)
    return (z * valid).astype(np.float32)


def fill_gaps(z, m, mode="zero"):
    valid = np.asarray(m) > 0
    if mode == "zero" or valid.all() or not valid.any():
        return z
    idx = np.arange(z.size)
    if mode == "interp":
        return np.interp(idx, idx[valid], z[valid]).astype(np.float32)
    if mode == "ffill":
        last = np.where(valid, idx, -1)
        last = np.maximum.accumulate(last)
        out = np.where(last >= 0, z[np.clip(last, 0, None)], 0.0)
        return out.astype(np.float32)
    raise ValueError(mode)


def make_base(night, cfg: InputConfig = InputConfig()):
    """Normalised base input (L, 2, 60) = [z with zeros in gaps, m]. Augmentation
    operates on this base; gap filling and channel selection follow (finalize)."""
    L, S = night["h"].shape
    h, m = night["h"].reshape(-1), night["m"].reshape(-1)
    z = normalise(h, m, cfg.norm, (cfg.pop_median, cfg.pop_iqr))
    return np.stack([z.reshape(L, S), m.reshape(L, S)], axis=1).astype(np.float32)


def finalize(xb, cfg: InputConfig = InputConfig()):
    """(L, 2, 60) base -> (L, C, 60) network input: gap filling + channel selection."""
    L, _, S = xb.shape
    z, m = xb[:, 0].reshape(-1), xb[:, 1].reshape(-1)
    z = fill_gaps(z, m, cfg.gaps)
    chans = {"zm": [z, m], "z": [z], "m": [m]}[cfg.chans]
    return np.stack([c.reshape(L, S) for c in chans], axis=1).astype(np.float32)


def make_input(night, cfg: InputConfig = InputConfig()):
    """night with 'h' and 'm' of shape (L, 60) -> x of shape (L, C, 60)."""
    return finalize(make_base(night, cfg), cfg)


def population_stats(nights):
    """Median / IQR of all valid training samples (bpm) for the 'population' strategy."""
    v = np.concatenate([n["h"][n["m"] > 0] for n in nights])
    v = v[np.isfinite(v)]
    return _stats(v)
