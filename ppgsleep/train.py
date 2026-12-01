"""Training, inference and few-shot head calibration."""
import copy

import numpy as np
import torch
import torch.nn as nn

from .augment import consumer_stream_augment
from .config import ModelConfig, TrainConfig
from .metrics import epoch_metrics
from .model import LiteHRSleep


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def sample_windows(nights, L, n, rng, augment=False, tc=None):
    xs, ys = [], []
    for _ in range(n):
        nt = nights[rng.integers(len(nights))]
        T = len(nt["y"])
        s = rng.integers(0, max(1, T - L + 1))
        x, y = nt["x"][s:s + L], nt["y"][s:s + L]
        if len(y) < L:  # pad short nights
            pad = L - len(y)
            x = np.concatenate([x, np.zeros((pad, *x.shape[1:]), np.float32)])
            y = np.concatenate([y, -np.ones(pad, int)])
        if augment:
            x = consumer_stream_augment(x, rng, tc.p_sparse, tc.p_quantise, tc.p_dropout_gap)
        xs.append(x)
        ys.append(y)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)).long()


@torch.no_grad()
def predict_night(model, night, device="cpu"):
    model.eval()
    x = torch.from_numpy(night["x"])[None].to(device)
    logits = model(x)[0]
    return logits.softmax(-1).cpu().numpy()


@torch.no_grad()
def evaluate(model, nights, device="cpu"):
    per = []
    for nt in nights:
        p = predict_night(model, nt, device).argmax(-1)
        per.append((nt["y"], p))
    y = np.concatenate([a for a, _ in per])
    p = np.concatenate([b for _, b in per])
    return epoch_metrics(y, p), per


def train_source(train_nights, val_nights, mc=ModelConfig(), tc=TrainConfig(), augment=True,
                 steps_per_epoch=100, log=print):
    set_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    model = LiteHRSleep(mc).to(tc.device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc.lr, total_steps=tc.epochs * steps_per_epoch)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(tc.class_weights), ignore_index=-1,
                               label_smoothing=tc.label_smoothing)
    best, best_state, bad = -1.0, None, 0
    for ep in range(tc.epochs):
        model.train()
        tot = 0.0
        for _ in range(steps_per_epoch):
            x, y = sample_windows(train_nights, tc.seq_len_epochs, tc.batch_size, rng, augment, tc)
            out = model(x.to(tc.device))
            loss = crit(out.reshape(-1, out.shape[-1]), y.reshape(-1).to(tc.device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        m, _ = evaluate(model, val_nights, tc.device)
        log(f"epoch {ep:02d} loss {tot / steps_per_epoch:.3f} val kappa {m['kappa']:.3f} acc {m['acc']:.3f}")
        if m["kappa"] > best:
            best, best_state, bad = m["kappa"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tc.patience:
                break
    model.load_state_dict(best_state)
    return model


def calibrate_head(model, nights, steps=200, lr=5e-3, seed=0):
    """Few-shot adaptation: only the final 1x1 conv head (196 parameters) is updated,
    which is cheap enough to run on a phone with a handful of labelled nights."""
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad = False
    for p in m.head_parameters():
        p.requires_grad = True
    m.eval()  # keep BatchNorm statistics frozen
    opt = torch.optim.Adam(m.head_parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(ignore_index=-1)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        x, y = sample_windows(nights, 240, 8, rng)
        out = m(x)
        loss = crit(out.reshape(-1, out.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m
