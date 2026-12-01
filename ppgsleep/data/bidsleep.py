"""BIDSleep (PhysioNet 'bidsleep-dataset', open access): Apple Watch instantaneous HR,
multi-night, with Dreem 2 EEG-headband stage labels.

NOTE: reference labels come from an EEG headband, not in-lab PSG. Report BIDSleep
results separately and describe the reference honestly.

Expected PhysioNet release layout (<root>/<pid>/<night>/):
  hr.csv      headerless 2 columns: unix_timestamp_s, hr_bpm
  labels.mat  MATLAB file with recStart, expert_label, dreem_label
              (30-s epochs encoded as 0=W, 1=N1, 2=N2, 3=N3, 4=REM, 5=Unknown)

Also supports pre-extracted CSVs (ihr.csv [time_s, ihr_bpm] + labels.csv [stage])
via COLS below if present.
"""
import glob
import os

import numpy as np

from ..config import IGNORE
from ..signal_proc import build_night

COLS = {"ihr_file": "ihr.csv", "ihr_t": "time_s", "ihr_v": "ihr_bpm",
        "lab_file": "labels.csv", "lab_v": "stage"}
STAGE_MAP = {"W": 0, "WAKE": 0, "N1": 1, "N2": 1, "N3": 2, "REM": 3, "R": 3}
MAT_STAGE_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}


def _parse_rec_start(val):
    try:
        return float(np.asarray(val).item())
    except (TypeError, ValueError):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        s = str(np.asarray(val).item()).strip()
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        return dt.replace(tzinfo=ZoneInfo("America/New_York")).timestamp()


def _load_mat_night(hr_path, mat_path, label_key="expert_label"):
    import pandas as pd
    from scipy.io import loadmat

    df = pd.read_csv(hr_path, header=None, usecols=[0, 1], on_bad_lines="skip")
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    hr = df.to_numpy(dtype=float)
    if hr.size == 0:
        return None
    hr = hr[np.argsort(hr[:, 0])]
    mat = loadmat(mat_path, squeeze_me=True)
    rec_start = _parse_rec_start(mat["recStart"])
    key = label_key if label_key in mat else "dreem_label"
    raw = np.atleast_1d(mat[key]).astype(int)
    y = np.array([MAT_STAGE_MAP.get(int(s), IGNORE) for s in raw], dtype=int)
    t = hr[:, 0] - rec_start
    dur = len(y) * 30.0
    keep = (t >= 0) & (t <= dur)
    return build_night(t[keep], hr[keep, 1], y, duration_s=dur, qc={"label_key": key})


def load_bidsleep(root, label_key="expert_label", log=None):
    import pandas as pd
    log = log if log is not None else []
    nights = []
    for night_dir in sorted(glob.glob(os.path.join(root, "*", "*"))):
        if not os.path.isdir(night_dir):
            continue
        hr_mat = os.path.join(night_dir, "hr.csv")
        lab_mat = os.path.join(night_dir, "labels.mat")
        fi, fl = os.path.join(night_dir, COLS["ihr_file"]), os.path.join(night_dir, COLS["lab_file"])
        if os.path.exists(hr_mat) and os.path.exists(lab_mat):
            night = _load_mat_night(hr_mat, lab_mat, label_key=label_key)
            if night is None:
                log.append({"id": os.path.relpath(night_dir, root), "status": "excluded", "reason": "empty HR file"})
                continue
        elif os.path.exists(fi) and os.path.exists(fl):
            hi, lb = pd.read_csv(fi), pd.read_csv(fl)
            y = np.array([STAGE_MAP.get(str(s).upper(), IGNORE) for s in lb[COLS["lab_v"]]])
            night = build_night(hi[COLS["ihr_t"]].values, hi[COLS["ihr_v"]].values, y)
        else:
            continue
        subj = os.path.basename(os.path.dirname(night_dir))
        pid = os.path.relpath(night_dir, root).replace(os.sep, "_")
        if (night["y"] >= 0).sum() < 240:
            log.append({"id": pid, "status": "excluded", "reason": "< 2 h scorable epochs"})
            continue
        log.append({"id": pid, "status": "included", "reason": ""})
        nights.append({"id": pid, "subject": subj, "dataset": "BIDSleep-AW", **night})
    return nights
