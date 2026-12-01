"""Layer-by-layer table of LiteHR-Sleep (output shape, parameters, MACs per epoch).
Needs no data. Usage: python scripts/make_layer_table.py ../paper/tab_layers.tex"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ppgsleep.model import LiteHRSleep, count_params, macs_per_epoch  # noqa: E402

L = 100
m = LiteHRSleep().eval()
rows = []


def conv_hook(name):
    def h(mod, i, o):
        macs = o.numel() * mod.in_channels // mod.groups * mod.kernel_size[0] / (L if o.shape[0] == L else L)
        rows.append((name, mod, tuple(o.shape), macs))
    return h


for name, mod in m.named_modules():
    if isinstance(mod, nn.Conv1d):
        mod.register_forward_hook(conv_hook(name))
m(torch.zeros(1, L, 2, 60))


def desc(mod):
    k, s, d, g = mod.kernel_size[0], mod.stride[0], mod.dilation[0], mod.groups
    kind = "depthwise" if g == mod.in_channels and g > 1 else ("pointwise" if k == 1 else "conv")
    extra = f", s{s}" if s > 1 else ""
    extra += f", d{d}" if d > 1 else ""
    return f"{kind} k{k}{extra}, {mod.in_channels}$\\to${mod.out_channels}"


def pretty(name):
    return (name.replace("enc.", "Encoder ").replace("tcn.", "TCN block ").replace("stem.0", "stem")
            .replace(".dw", " dw").replace(".pw", " pw").replace("proj", "Projection").replace("head", "Head"))


lines = []
for name, mod, shape, macs in rows:
    n_par = sum(p.numel() for p in mod.parameters())
    # per-epoch output length: encoder convs act on (B*L, C, S); sequence convs on (B, C, L)
    out = f"{shape[1]}$\\times${shape[2]}" if shape[0] == L else f"{shape[1]} per epoch"
    lines.append(f"{pretty(name)} & {desc(mod)} & {out} & {n_par:,} & {int(round(macs)):,} \\\\".replace(",", "{,}").replace("{,} ", ", "))
bn = sum(p.numel() for mm in m.modules() if isinstance(mm, nn.BatchNorm1d) for p in mm.parameters())
lines.append(f"BatchNorm (all layers) & affine $\\gamma$, $\\beta$ & -- & {bn:,} & -- \\\\".replace(",", "{,}").replace("{,} ", ", "))
lines.append("\\midrule")
lines.append(f"Total & & & {count_params(m):,} & {macs_per_epoch(m.cfg):,} \\\\".replace(",", "{,}"))
out = sys.argv[1] if len(sys.argv) > 1 else "tab_layers.tex"
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
