"""LiteHR-Sleep network.

Two stages:
  1. Epoch encoder: depthwise-separable 1-D convolutions over the 60 samples of
     one 30-s epoch -> 32-d embedding (shared across epochs).
  2. Sequence model: non-causal dilated residual TCN over epoch embeddings,
     giving each decision +/- 31 epochs (~15.5 min) of context, then a linear 4-class head.

Designed to stay below ~50 k parameters so that int8 weights fit in < 64 kB.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class DSConv(nn.Module):
    def __init__(self, cin, cout, k, stride=1):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, stride=stride, padding=k // 2, groups=cin, bias=False)
        self.pw = nn.Conv1d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm1d(cout)

    def forward(self, x):
        return F.gelu(self.bn(self.pw(self.dw(x))))


class EpochEncoder(nn.Module):
    def __init__(self, cin, emb):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, 16, 5, padding=2, bias=False), nn.BatchNorm1d(16), nn.GELU())
        self.b1 = DSConv(16, 24, 5, stride=2)   # 60 -> 30
        self.b2 = DSConv(24, 32, 5, stride=2)   # 30 -> 15
        self.b3 = DSConv(32, emb, 3, stride=1)

    def forward(self, x):                        # x: (B*L, C, S)
        h = self.b3(self.b2(self.b1(self.stem(x))))
        # mean + max pooling keeps both level and transient (e.g. arousal) cues
        return torch.cat([h.mean(-1), h.amax(-1)], dim=-1)  # (B*L, 2*emb)


class TCNBlock(nn.Module):
    def __init__(self, ch, k, dilation, p):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.dw = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation, groups=ch, bias=False)
        self.pw = nn.Conv1d(ch, ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return x + self.drop(F.gelu(self.bn(self.pw(self.dw(x)))))


class LiteHRSleep(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.enc = EpochEncoder(cfg.in_channels, cfg.epoch_embed)
        self.proj = nn.Conv1d(2 * cfg.epoch_embed, cfg.seq_channels, 1)
        self.tcn = nn.Sequential(*[TCNBlock(cfg.seq_channels, cfg.kernel, 2 ** i, cfg.dropout)
                                   for i in range(cfg.seq_levels)])
        self.head = nn.Conv1d(cfg.seq_channels, cfg.n_classes, 1)

    def forward(self, x):                        # x: (B, L, C, S)
        B, L, C, S = x.shape
        e = self.enc(x.reshape(B * L, C, S)).reshape(B, L, -1).transpose(1, 2)  # (B, 2E, L)
        h = self.tcn(self.proj(e))
        return self.head(h).transpose(1, 2)      # (B, L, n_classes)

    def head_parameters(self):
        return list(self.head.parameters())


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def macs_per_epoch(cfg: ModelConfig = ModelConfig()):
    """Analytic multiply-accumulate count for one 30-s epoch (steady state)."""
    S = 60
    m = cfg.in_channels * 16 * 5 * S                        # stem
    m += 16 * 5 * 30 + 16 * 24 * 30                          # b1 dw + pw
    m += 24 * 5 * 15 + 24 * 32 * 15                          # b2
    m += 32 * 3 * 15 + 32 * cfg.epoch_embed * 15             # b3
    m += 2 * cfg.epoch_embed * cfg.seq_channels              # proj
    m += cfg.seq_levels * (cfg.seq_channels * cfg.kernel + cfg.seq_channels ** 2)
    m += cfg.seq_channels * cfg.n_classes
    return m
