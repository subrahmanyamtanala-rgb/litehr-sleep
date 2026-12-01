"""Synthetic nights for SMOKE TESTS ONLY.

A crude generative model (Markov hypnogram + stage-dependent HR level, HRV and
respiratory modulation) that lets the full pipeline run end-to-end without
restricted data. Numbers obtained on these nights are NOT results and must
never be reported as such.
"""
import numpy as np

from ..signal_proc import beats_to_ihr, build_night

# rough transition matrix over (W, L, D, R) per 30-s epoch
P = np.array([[0.90, 0.09, 0.00, 0.01],
              [0.03, 0.91, 0.04, 0.02],
              [0.01, 0.06, 0.93, 0.00],
              [0.02, 0.05, 0.00, 0.93]])
HR_OFF = np.array([8.0, 0.0, -4.0, 3.0])     # bpm offset vs resting
HRV_SD = np.array([0.06, 0.04, 0.02, 0.07])  # IBI variability (fraction)


def synth_night(rng, n_epochs=900, consumer=False):
    y = [0]
    for _ in range(n_epochs - 1):
        y.append(rng.choice(4, p=P[y[-1]]))
    y = np.array(y)
    rest = rng.uniform(52, 72)
    beats, t = [], 0.0
    while t < n_epochs * 30:
        s = y[min(int(t // 30), n_epochs - 1)]
        hr = rest + HR_OFF[s] + 2 * np.sin(2 * np.pi * 0.25 * t)
        ibi = 60.0 / hr * (1 + rng.normal(0, HRV_SD[s]))
        t += max(ibi, 0.3)
        beats.append(t)
    tb, hrb = beats_to_ihr(np.array(beats))
    if consumer:  # sparse, smoothed, integer HR every ~5 s, like a smartwatch export
        keep = np.unique(np.searchsorted(tb, np.arange(0, tb[-1], rng.uniform(4, 6))))
        keep = keep[keep < len(tb)]
        sm = np.convolve(hrb, np.ones(8) / 8, mode="same")
        tb, hrb = tb[keep], np.round(sm[keep] + rng.normal(0, 1.5, keep.size))
    return {"id": f"syn{rng.integers(1e6)}", "dataset": "SYN-consumer" if consumer else "SYN-clinical",
            **build_night(tb, hrb, y, simulate_csa=not consumer)}


def synth_dataset(n, seed=0, consumer=False, n_epochs=900, nights_per_subject=1):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        nt = synth_night(rng, n_epochs, consumer)
        nt["subject"] = f"{'c' if consumer else 's'}{i // nights_per_subject}"
        nt["id"] = f"{nt['subject']}_n{i % nights_per_subject}"
        out.append(nt)
    return out
