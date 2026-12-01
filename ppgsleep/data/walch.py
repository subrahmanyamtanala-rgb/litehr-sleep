"""Walch et al. (2019) Apple Watch dataset (PhysioNet 'sleep-accel', open access).

Files per subject:
  heart_rate/<id>_heartrate.txt   "t_seconds,bpm"   (t relative to PSG start, sparse ~ every few s)
  labels/<id>_labeled_sleep.txt   "t_seconds stage" (0 W, 1 N1, 2 N2, 3 N3, 4 N4, 5 REM, -1 unscored)
  motion/<id>_acceleration.txt    "t ax ay az"      (optional, activity channel)
"""
import glob
import os

import numpy as np

from ..config import IGNORE, map_aasm_to_4class
from ..signal_proc import build_night


def _read(path, sep=None):
    return np.loadtxt(path, delimiter=sep)


def load_walch(root, use_activity=False, log=None):
    log = log if log is not None else []
    nights = []
    for lab in sorted(glob.glob(os.path.join(root, "labels", "*_labeled_sleep.txt"))):
        sid = os.path.basename(lab).split("_")[0]
        L = _read(lab)
        hr_fp = os.path.join(root, "heart_rate", f"{sid}_heartrate.txt")
        if not os.path.exists(hr_fp):
            log.append({"id": sid, "status": "excluded", "reason": "no heart-rate file"})
            continue
        H = _read(hr_fp, sep=",")
        t0 = L[0, 0]
        y = np.array([map_aasm_to_4class(s) if s >= 0 else IGNORE for s in L[:, 1]])
        t = H[:, 0] - t0
        keep = t >= 0
        act = None
        if use_activity:
            M = _read(os.path.join(root, "motion", f"{sid}_acceleration.txt"))
            mt = M[:, 0] - t0
            mag = np.linalg.norm(M[:, 1:4], axis=1)
            d = np.abs(np.diff(mag, prepend=mag[0]))
            e = (mt // 30).astype(int)
            act = np.array([d[e == k].sum() for k in range(len(y))])
        night = build_night(t[keep], H[keep, 1], y, duration_s=len(y) * 30.0, activity=act)
        if (night["y"] >= 0).sum() < 240:
            log.append({"id": sid, "status": "excluded", "reason": "< 2 h scorable epochs"})
            continue
        log.append({"id": sid, "status": "included", "reason": ""})
        nights.append({"id": sid, "subject": sid, "dataset": "Walch-AW", **night})
    return nights
