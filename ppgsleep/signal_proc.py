"""Signal processing shared by all datasets.

Every device is reduced to the same representation before the network sees it:
a uniformly resampled instantaneous heart-rate (IHR) series at FS_IHR Hz plus a
binary validity mask. Raw-PPG devices (MESA finger PPG, DREAMT wrist BVP) go
through beat detection; heart-rate-only consumer streams (Apple Watch) enter at
the IHR stage directly.
"""
import numpy as np
from scipy import signal as sps

from .config import FS_IHR, SAMPLES_PER_EPOCH

HR_MIN, HR_MAX = 30.0, 200.0
MAX_GAP_S = 10.0  # gaps longer than this are masked rather than interpolated


def bandpass(x, fs, lo=0.5, hi=8.0, order=3):
    b, a = sps.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return sps.filtfilt(b, a, x)


def _local_mean(x, win):
    pad = np.pad(x, (win // 2, win - win // 2 - 1), mode="edge")
    return np.convolve(pad, np.ones(win) / win, mode="valid")


def detect_ppg_beats(ppg, fs):
    """Systolic-peak detector (band-pass + adaptive-height peak picking).

    Simple by design so that it runs on a microcontroller; replace with a
    validated detector (e.g. MSPTD / qppg) for the final experiments if wanted.
    Returns peak times in seconds.
    """
    x = bandpass(np.asarray(ppg, float), fs)
    scale = _local_mean(np.abs(x), int(10 * fs))
    xn = x / (scale + 1e-9)
    min_dist = int(fs * 60.0 / HR_MAX)
    peaks, _ = sps.find_peaks(xn, distance=min_dist, height=0.3, prominence=0.4)
    return peaks / fs


def detect_ecg_beats(ecg, fs):
    """QRS energy-envelope R-peak detector for clinical PSG ECG channels."""
    qrs = bandpass(np.asarray(ecg, float), fs, lo=5.0, hi=20.0) ** 2
    sm_w = max(1, int(0.15 * fs))
    env = np.convolve(qrs, np.ones(sm_w) / sm_w, mode="same")
    scale = _local_mean(env, int(10 * fs))
    xn = env / (scale + 1e-9)
    peaks, _ = sps.find_peaks(xn, distance=int(fs * 0.40), height=2.5, prominence=1.5)
    return peaks / fs


def beats_to_ihr(beat_t, return_info=False):
    """Beat times (s) -> (time, IHR bpm) with physiological and successive-difference gating.

    IHR is time-stamped at the second beat of each inter-beat interval. Beats are
    rejected if IHR is outside 30-200 bpm or deviates > 25 % from a 9-beat running
    median; this removes most ectopic beats and detection errors but does not
    classify arrhythmias.
    """
    beat_t = np.asarray(beat_t, float)
    if beat_t.size < 3:
        out = (np.array([]), np.array([]))
        return (*out, {"n_beats": int(beat_t.size), "n_rejected": 0}) if return_info else out
    ibi = np.diff(beat_t)
    t = beat_t[1:]
    hr = 60.0 / ibi
    ok = (hr > HR_MIN) & (hr < HR_MAX)
    med = sps.medfilt(hr, 9)
    ok &= np.abs(hr - med) < 0.25 * med
    if return_info:
        return t[ok], hr[ok], {"n_beats": int(beat_t.size), "n_rejected": int((~ok).sum())}
    return t[ok], hr[ok]


def resample_ihr(t, hr, duration_s, fs=FS_IHR, max_gap_s=MAX_GAP_S):
    """Irregular (t_i, h_i) samples -> uniform grid h(k/fs) + validity mask m.

    h is linear interpolation between neighbouring samples. A grid point is valid
    (m = 1) iff the nearest measured sample is <= max_gap_s / 2 = 5 s away and it lies
    inside [t_first, t_last]. Hence interpolation is only *trusted* across gaps of
    <= 10 s; inside longer gaps the central part is marked invalid (h = NaN).
    """
    n = int(np.floor(duration_s * fs))
    grid = np.arange(n) / fs
    if len(t) < 2:
        return np.full(n, np.nan, np.float32), np.zeros(n, np.float32)
    y = np.interp(grid, t, hr)
    idx = np.searchsorted(t, grid)
    idx_l = np.clip(idx - 1, 0, len(t) - 1)
    idx_r = np.clip(idx, 0, len(t) - 1)
    gap = np.minimum(np.abs(grid - t[idx_l]), np.abs(t[idx_r] - grid))
    mask = (gap <= max_gap_s / 2) & (grid >= t[0]) & (grid <= t[-1])
    y = np.where(mask, y, np.nan)
    return y.astype(np.float32), mask.astype(np.float32)


IQR_FLOOR_BPM = 1.0  # avoids division by ~0 for flat (e.g. heavily smoothed) nights


def normalise_night(ihr, mask):
    """Per-night robust z-score (median / IQR), IQR floored at 1 bpm. Kept for
    backward compatibility; see preprocess.py for the other strategies."""
    from .preprocess import normalise
    return normalise(ihr, mask, "night"), mask


def to_epochs(x, n_epochs):
    """(T,) -> (n_epochs, SAMPLES_PER_EPOCH), truncating any tail."""
    x = x[: n_epochs * SAMPLES_PER_EPOCH]
    return x.reshape(n_epochs, SAMPLES_PER_EPOCH)


def stream_stats(t, hr):
    """Descriptive statistics of a raw heart-rate stream (used for the
    source / CSA / target comparison table)."""
    t, hr = np.asarray(t, float), np.asarray(hr, float)
    if t.size < 3:
        return {}
    dt = np.diff(t)
    gaps = dt[dt > MAX_GAP_S]
    return {"n_samples": int(t.size),
            "dt_median": float(np.median(dt)), "dt_q25": float(np.percentile(dt, 25)),
            "dt_q75": float(np.percentile(dt, 75)),
            "frac_integer": float(np.mean(np.abs(hr - np.round(hr)) < 1e-6)),
            "hr_sd": float(np.std(hr)), "hr_iqr": float(np.subtract(*np.percentile(hr, [75, 25]))),
            "abs_diff_median": float(np.median(np.abs(np.diff(hr)))),
            "gap_count_per_h": float(gaps.size / max((t[-1] - t[0]) / 3600, 1e-6)),
            "gap_dur_median": float(np.median(gaps)) if gaps.size else 0.0,
            "gap_dur_q75": float(np.percentile(gaps, 75)) if gaps.size else 0.0}


def build_night(t, hr, labels, duration_s=None, activity=None, qc=None, simulate_csa=False):
    """Common entry point used by every loader.

    t, hr   : irregular HR samples (s, bpm) relative to the first scored epoch
    labels  : per-30-s-epoch 4-class labels (IGNORE allowed)
    activity: optional per-epoch activity count (already aligned)
    Returns dict with
      h  (n_epochs, 60) raw bpm on the 2 Hz grid (NaN = invalid)
      m  (n_epochs, 60) validity mask
      x  (n_epochs, C, 60) default network input [z (night norm), m]
      y  (n_epochs,) labels; epochs with < 50 % valid samples set to IGNORE
      qc dict of stream statistics and loader QC counts
    """
    from .preprocess import make_input
    labels = np.asarray(labels, int)
    n_epochs = len(labels)
    duration_s = duration_s or n_epochs * 30.0
    t, hr = np.asarray(t, float), np.asarray(hr, float)
    ihr, mask = resample_ihr(t, hr, duration_s)
    n_epochs = min(n_epochs, len(ihr) // SAMPLES_PER_EPOCH)
    h, m = to_epochs(ihr, n_epochs), to_epochs(mask, n_epochs)
    y = labels[:n_epochs].copy()
    n_scored_raw = int((y >= 0).sum())
    y[m.mean(axis=1) < 0.5] = -1
    night = {"h": h.astype(np.float32), "m": m.astype(np.float32), "y": y}
    if activity is not None:
        a = np.log1p(np.asarray(activity[:n_epochs], float))
        night["act"] = ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)
    night["x"] = make_input(night)
    night["qc"] = {**(qc or {}), **stream_stats(t, hr), "n_epochs": int(n_epochs),
                   "n_scored_labels": n_scored_raw, "n_scored_used": int((y >= 0).sum()),
                   "valid_frac": float(m.mean())}
    if simulate_csa:
        tc, hc = csa_raw(t, hr, np.random.default_rng(len(t)))
        night["qc"]["csa"] = stream_stats(tc, hc)
    return night


def csa_raw(t, hr, rng, seg_s=7200.0, p=0.5):
    """Raw-domain twin of consumer-stream augmentation, used ONLY to describe what
    CSA produces (Table: source vs CSA vs target stream statistics). Applied per 2-h
    segment with the same parameters as augment.py: 5-s moving average + irregular
    resampling U(2,10) s; integer rounding; 1-4 gaps of 30-300 s; gain U(0.8,1.2) and
    offset N(0, 0.1 IQR) around the night median."""
    t, hr = np.asarray(t, float), np.asarray(hr, float)
    if t.size < 10:
        return t, hr
    med = np.median(hr)
    iqr = max(np.subtract(*np.percentile(hr, [75, 25])), 1.0)
    out_t, out_h = [], []
    for s0 in np.arange(t[0], t[-1], seg_s):
        sel = (t >= s0) & (t < s0 + seg_s)
        ts, hs = t[sel], hr[sel]
        if ts.size < 4:
            continue
        if rng.random() < p:  # smoothing + irregular resampling
            g = np.arange(ts[0], ts[-1], 0.5)
            hg = np.convolve(np.interp(g, ts, hs), np.ones(10) / 10, mode="same")
            tt, acc = [], ts[0]
            while acc < ts[-1]:
                tt.append(acc)
                acc += rng.uniform(2.0, 10.0)
            ts, hs = np.array(tt), np.interp(tt, g, hg)
        if rng.random() < p:
            hs = np.round(hs)
        if rng.random() < p:
            keep = np.ones(ts.size, bool)
            for _ in range(rng.integers(1, 5)):
                g0 = rng.uniform(ts[0], ts[-1])
                keep &= ~((ts >= g0) & (ts < g0 + rng.uniform(30, 300)))
            ts, hs = ts[keep], hs[keep]
        hs = med + (hs - med) * rng.uniform(0.8, 1.2) + rng.normal(0, 0.1) * iqr
        out_t.append(ts)
        out_h.append(hs)
    return np.concatenate(out_t), np.concatenate(out_h)
