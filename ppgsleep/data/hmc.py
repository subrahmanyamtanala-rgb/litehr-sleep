"""HMC Sleep Staging Database (PhysioNet 'hmc-sleep-staging', open access).

Clinical whole-night PSG recordings (151 nights). Uses the ECG channel to derive
beat-to-beat IHR as an open-access clinical PSG training proxy when MESA is not
available.

Expected layout:
  <root>/recordings/SNxxx.edf  (or <root>/SNxxx.edf)
  <root>/recordings/SNxxx_sleepscoring.txt
"""
import glob
import os

import numpy as np

from ..config import IGNORE
from ..signal_proc import beats_to_ihr, build_night, detect_ecg_beats

HMC_STAGE = {
    "Sleep stage W": 0,
    "Sleep stage N1": 1,
    "Sleep stage N2": 1,
    "Sleep stage N3": 2,
    "Sleep stage N4": 2,
    "Sleep stage R": 3,
}


def read_hmc_stages(txt_path, n_epochs):
    import pandas as pd

    y = np.full(n_epochs, IGNORE, int)
    df = pd.read_csv(txt_path, skipinitialspace=True)
    for _, row in df.iterrows():
        ann = str(row.get("Annotation", "")).strip()
        if ann not in HMC_STAGE:
            continue
        start = float(row["Recording onset"])
        dur = float(row["Duration"])
        s, e = int(start // 30), int((start + dur) // 30)
        y[s:min(e, n_epochs)] = HMC_STAGE[ann]
    return y


def load_hmc_night(edf_path, txt_path, channel="ECG"):
    import pyedflib

    sid = os.path.basename(edf_path).replace(".edf", "")
    with pyedflib.EdfReader(edf_path) as f:
        labels = f.getSignalLabels()
        match = next((lbl for lbl in labels if channel.upper() in lbl.upper()), None)
        if match is None:
            return None
        i = labels.index(match)
        fs = f.getSampleFrequency(i)
        ecg = f.readSignal(i)
    n_epochs = int(len(ecg) / fs // 30)
    y = read_hmc_stages(txt_path, n_epochs)
    t, hr, info = beats_to_ihr(detect_ecg_beats(ecg, fs), return_info=True)
    qc = {**info, "fs": float(fs), "channel": match, "duration_h": n_epochs / 120.0}
    night = build_night(t, hr, y, duration_s=n_epochs * 30.0, qc=qc, simulate_csa=True)
    return {"id": sid, "subject": sid, "dataset": "HMC-ECG", **night}


def load_hmc(root, max_nights=None, channel="ECG", log=None):
    """log: optional list; one record per recording found (status + reason) for the
    dataset accounting table / flow diagram."""
    log = log if log is not None else []
    rec_dir = os.path.join(root, "recordings") if os.path.isdir(os.path.join(root, "recordings")) else root
    edfs = sorted(p for p in glob.glob(os.path.join(rec_dir, "SN*.edf")) if not p.endswith("_sleepscoring.edf"))
    nights = []
    for edf in edfs[:max_nights]:
        sid = os.path.basename(edf).replace(".edf", "")
        txt = os.path.join(rec_dir, f"{sid}_sleepscoring.txt")
        if not os.path.exists(txt):
            log.append({"id": sid, "status": "excluded", "reason": "no scoring file"})
            continue
        try:
            night = load_hmc_night(edf, txt, channel=channel)
        except Exception as e:  # unreadable EDF etc.
            log.append({"id": sid, "status": "excluded", "reason": f"read error: {type(e).__name__}"})
            continue
        if night is None:
            log.append({"id": sid, "status": "excluded", "reason": "no ECG channel"})
            continue
        if (night["y"] >= 0).sum() < 240:
            log.append({"id": sid, "status": "excluded", "reason": "< 2 h scorable epochs"})
            continue
        log.append({"id": sid, "status": "included", "reason": ""})
        nights.append(night)
    return nights
