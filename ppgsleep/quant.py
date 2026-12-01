"""Simulated int8 inference (fake quantisation) for the accuracy check.

W8   : every weight tensor quantised to int8, symmetric, one scale per tensor
       (the storage format behind the reported 19.0 kB).
W8A8 : additionally, the input of every Conv1d is quantised to uint8 with a
       per-tensor affine scale calibrated (min/max) on source training windows.
BatchNorm is folded implicitly by keeping it in float; this is a numerical
accuracy check, not a bit-exact microcontroller implementation.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


def _q_sym(w, bits=8):
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().max() / qmax if w.abs().max() > 0 else torch.tensor(1.0)
    return torch.round(w / s).clamp(-qmax, qmax) * s


def quantise_weights(model):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(_q_sym(p))
    return m


class _ActQ:
    def __init__(self):
        self.lo, self.hi, self.calib = np.inf, -np.inf, True

    def __call__(self, mod, inp):
        x = inp[0]
        if self.calib:
            self.lo = min(self.lo, float(x.min()))
            self.hi = max(self.hi, float(x.max()))
            return None
        s = max(self.hi - self.lo, 1e-8) / 255.0
        xq = torch.round((x - self.lo) / s).clamp(0, 255) * s + self.lo
        return (xq,)


def quantise_w8a8(model, calib_batches):
    m = quantise_weights(model)
    m.eval()
    hooks, qs = [], []
    for mod in m.modules():
        if isinstance(mod, nn.Conv1d):
            q = _ActQ()
            qs.append(q)
            hooks.append(mod.register_forward_pre_hook(q))
    with torch.no_grad():
        for xb in calib_batches:
            m(xb)
    for q in qs:
        q.calib = False
    m._qhooks = hooks
    return m
