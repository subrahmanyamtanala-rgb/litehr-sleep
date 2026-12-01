"""DREAMT (PhysioNet): Empatica E4 wrist BVP at 64 Hz with PSG sleep stages.

Uses the 64 Hz folder: one CSV per participant (e.g. S002_whole_df.csv) with
columns including TIMESTAMP, BVP, ACC_X/Y/Z and Sleep_Stage. Stage strings
follow the DREAMT metadata (W, N1, N2, N3, R, P = preparation, Missing).
Check column names against the version you download (v2.x at time of writing).
"""
import glob
import os

import numpy as np

from ..config import IGNORE
from ..signal_proc import beats_to_ihr, build_night, detect_ppg_beats

STAGE_MAP = {"W": 0, "N1": 1, "N2": 1, "N3": 2, "R": 3}


def load_dreamt(root, fs=64.0, max_nights=None, use_activity=False):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(root, "data_64Hz", "*.csv")))
    nights = []
    for fp in files[:max_nights]:
        sid = os.path.basename(fp).split("_")[0]
        df = pd.read_csv(fp, usecols=lambda c: c in {"TIMESTAMP", "BVP", "ACC_X", "ACC_Y", "ACC_Z", "Sleep_Stage"})
        # drop pre-PSG preparation segment
        df = df[df["Sleep_Stage"].astype(str) != "P"].reset_index(drop=True)
        n_epochs = int(len(df) / fs // 30)
        stages = df["Sleep_Stage"].astype(str).values[: int(n_epochs * 30 * fs)]
        y = np.array([STAGE_MAP.get(s, IGNORE) for s in stages[:: int(30 * fs)]][:n_epochs])
        t, hr = beats_to_ihr(detect_ppg_beats(df["BVP"].values, fs))
        act = None
        if use_activity:
            mag = np.sqrt(df["ACC_X"] ** 2 + df["ACC_Y"] ** 2 + df["ACC_Z"] ** 2).values
            mag = np.abs(np.diff(mag, prepend=mag[0]))
            act = mag[: int(n_epochs * 30 * fs)].reshape(n_epochs, -1).sum(1)
        night = build_night(t, hr, y, duration_s=n_epochs * 30.0, activity=act)
        nights.append({"id": sid, "dataset": "DREAMT", **night})
    return nights
