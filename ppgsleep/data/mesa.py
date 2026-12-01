"""MESA Sleep (NSRR): finger PPG channel 'Pleth' (256 Hz) + NSRR XML stage annotations.

Expected layout (as downloaded with the NSRR gem / nsrr CLI):
  <root>/polysomnography/edfs/mesa-sleep-XXXX.edf
  <root>/polysomnography/annotations-events-nsrr/mesa-sleep-XXXX-nsrr.xml
"""
import glob
import os
import xml.etree.ElementTree as ET

import numpy as np

from ..config import IGNORE, map_aasm_to_4class
from ..signal_proc import beats_to_ihr, build_night, detect_ppg_beats

NSRR_STAGE = {"Wake|0": 0, "Stage 1 sleep|1": 1, "Stage 2 sleep|2": 2,
              "Stage 3 sleep|3": 3, "Stage 4 sleep|4": 4, "REM sleep|5": 5}


def read_nsrr_stages(xml_path, n_epochs):
    y = np.full(n_epochs, IGNORE, int)
    root = ET.parse(xml_path).getroot()
    for ev in root.iter("ScoredEvent"):
        concept = ev.findtext("EventConcept")
        if concept not in NSRR_STAGE:
            continue
        start = float(ev.findtext("Start"))
        dur = float(ev.findtext("Duration"))
        s, e = int(start // 30), int((start + dur) // 30)
        y[s:min(e, n_epochs)] = map_aasm_to_4class(NSRR_STAGE[concept])
    return y


def load_mesa(root, max_nights=None, channel="Pleth"):
    import pyedflib
    edfs = sorted(glob.glob(os.path.join(root, "polysomnography", "edfs", "mesa-sleep-*.edf")))
    nights = []
    for edf in edfs[:max_nights]:
        sid = os.path.basename(edf).replace(".edf", "")
        xml = os.path.join(root, "polysomnography", "annotations-events-nsrr", sid + "-nsrr.xml")
        if not os.path.exists(xml):
            continue
        with pyedflib.EdfReader(edf) as f:
            labels = f.getSignalLabels()
            if channel not in labels:
                continue
            i = labels.index(channel)
            fs = f.getSampleFrequency(i)
            ppg = f.readSignal(i)
        n_epochs = int(len(ppg) / fs // 30)
        y = read_nsrr_stages(xml, n_epochs)
        t, hr = beats_to_ihr(detect_ppg_beats(ppg, fs))
        night = build_night(t, hr, y, duration_s=n_epochs * 30.0)
        nights.append({"id": sid, "dataset": "MESA", **night})
    return nights
