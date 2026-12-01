"""Configurable experiments for the revision (multi-seed, per-night probability output).

Every experiment is one ExpConfig. Training draws windows from the normalised base
input [z, m], applies the configured augmentation, then gap filling, optional mask
dropout and channel selection. Inference applies the same finalisation without
augmentation. Outputs are per-night class probabilities, so all statistics
(participant-level bootstrap, precision/recall, prior correction, HMM smoothing)
are computed afterwards from saved predictions.
"""
import copy
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn as nn

from .augment import augment_window
from .config import ModelConfig, TrainConfig
from .metrics import epoch_metrics
from .model import LiteHRSleep
from .preprocess import InputConfig, finalize, make_base, population_stats


@dataclass(frozen=True)
class ExpConfig:
    name: str
    inp: InputConfig = InputConfig()
    aug: str = "csa"
    mask_dropout: float = 0.0          # prob. of replacing the mask channel by ones (training only)
    class_weights: tuple = (1.0, 0.7, 1.4, 1.1)   # None -> unweighted cross-entropy
    seq_levels: int = 5                # 0 -> no TCN (per-epoch classifier)
    seeds: int = 3                     # default number of seeds for this config
    note: str = ""


def _E(name, seeds=3, note="", **kw):
    inp_kw = {k: kw.pop(k) for k in ("norm", "gaps", "chans") if k in kw}
    return ExpConfig(name=name, inp=InputConfig(**inp_kw), seeds=seeds, note=note, **kw)


CONFIGS = {c.name: c for c in [
    # core (5 seeds)
    _E("full", 5, "proposed configuration (v2 manuscript)"),
    _E("noCSA", 5, "no augmentation", aug="none"),
    _E("noMask", 5, "heart-rate channel only", chans="z"),
    _E("noTCN", 5, "per-epoch classifier", seq_levels=0),
    _E("unweighted", 5, "unweighted cross-entropy", class_weights=None),
    _E("noMask_unweighted", 5, "HR only + unweighted CE", chans="z", class_weights=None),
    # validity-mask study
    _E("maskOnly", 3, "mask channel only", chans="m"),
    _E("maskDrop", 3, "mask channel replaced by ones with p=0.5 during training", mask_dropout=0.5),
    _E("ffill", 3, "forward-filled gaps + mask", gaps="ffill"),
    _E("interp", 3, "interpolated gaps, no mask", gaps="interp", chans="z"),
    # augmentation comparison
    _E("aug_noise", 3, "Gaussian noise only", aug="noise"),
    _E("aug_gaps", 3, "gaps only", aug="gaps"),
    _E("aug_sparse", 3, "smoothing + irregular resampling only", aug="sparse"),
    _E("aug_quant", 3, "integer quantisation only", aug="quant"),
    # normalisation strategies (train and test use the same strategy)
    _E("norm_first60", 3, "median/IQR of first 60 min", norm="first60"),
    _E("norm_causal", 3, "running median/IQR of preceding 60 min", norm="causal"),
    _E("norm_population", 3, "fixed training-set median/IQR", norm="population"),
]}


def prepare(nights, cfg: ExpConfig, pop=None):
    """Attach the base input for this config's normalisation to shallow copies of the nights."""
    inp = cfg.inp if pop is None else replace(cfg.inp, pop_median=pop[0], pop_iqr=pop[1])
    return [{**n, "xb": make_base(n, inp)} for n in nights], inp


def _windows(nights, L, n, rng, cfg, inp, train=True):
    xs, ys = [], []
    for _ in range(n):
        nt = nights[rng.integers(len(nights))]
        T = len(nt["y"])
        s = rng.integers(0, max(1, T - L + 1))
        x, y = nt["xb"][s:s + L], nt["y"][s:s + L]
        if len(y) < L:
            pad = L - len(y)
            x = np.concatenate([x, np.zeros((pad, *x.shape[1:]), np.float32)])
            y = np.concatenate([y, -np.ones(pad, int)])
        if train:
            x = augment_window(x, rng, cfg.aug)
            if cfg.mask_dropout and rng.random() < cfg.mask_dropout:
                x = x.copy()
                x[:, 1] = 1.0
        xs.append(finalize(x, inp))
        ys.append(y)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)).long()


@torch.no_grad()
def predict_proba(model, nights, inp):
    model.eval()
    out = []
    for nt in nights:
        x = torch.from_numpy(finalize(nt["xb"], inp))[None]
        out.append(model(x)[0].softmax(-1).numpy().astype(np.float32))
    return out


def kappa_of(probs, nights):
    y = np.concatenate([n["y"] for n in nights])
    p = np.concatenate([q.argmax(-1) for q in probs])
    return epoch_metrics(y, p)


def train(cfg: ExpConfig, tr, va, seed, tc=TrainConfig(), steps=100, log=print):
    """tr, va: nights already passed through prepare()."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    inp = cfg.inp
    mc = ModelConfig(in_channels=inp.n_channels, seq_levels=cfg.seq_levels)
    model = LiteHRSleep(mc)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc.lr, total_steps=tc.epochs * steps)
    w = None if cfg.class_weights is None else torch.tensor(cfg.class_weights, dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w, ignore_index=-1, label_smoothing=tc.label_smoothing)
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(tc.epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            x, y = _windows(tr, tc.seq_len_epochs, tc.batch_size, rng, cfg, inp)
            out = model(x)
            loss = crit(out.reshape(-1, out.shape[-1]), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        k = kappa_of(predict_proba(model, va, inp), va)["kappa"]
        hist.append((ep, tot / steps, k))
        log(f"  [{cfg.name} s{seed}] epoch {ep:02d} loss {tot / steps:.3f} val kappa {k:.3f}")
        if k > best:
            best, best_state, bad = k, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tc.patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_kappa": best, "epochs_run": len(hist), "history": hist}


def calibrate_head(model, cal_nights, inp, steps=200, lr=5e-3, seed=0):
    """Head-only (196-parameter) recalibration on labelled target nights."""
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad = False
    for p in m.head_parameters():
        p.requires_grad = True
    m.eval()
    opt = torch.optim.Adam(m.head_parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(ignore_index=-1)
    rng = np.random.default_rng(seed)
    base = ExpConfig("cal", inp=inp, aug="none")
    for _ in range(steps):
        x, y = _windows(cal_nights, 240, 8, rng, base, inp, train=False)
        out = m(x)
        loss = crit(out.reshape(-1, out.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


__all__ = ["ExpConfig", "CONFIGS", "prepare", "train", "predict_proba", "calibrate_head",
           "population_stats", "kappa_of", "field"]
