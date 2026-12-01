"""Deployment helpers: int8 quantisation, ONNX export, latency, model size."""
import io
import time

import numpy as np
import torch

from .model import count_params, macs_per_epoch


def model_size_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def int8_weight_bytes(model):
    """Size if every weight is stored as int8 (+ one fp32 scale per tensor)."""
    return sum(p.numel() + 4 for p in model.parameters())


def export_onnx(model, path, n_epochs=960, in_ch=2):
    model.eval()
    x = torch.zeros(1, n_epochs, in_ch, 60)
    torch.onnx.export(model, x, path, input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {1: "epochs"}, "logits": {1: "epochs"}}, opset_version=17,
                      dynamo=False)
    return path


@torch.no_grad()
def cpu_latency_ms(model, n_epochs=960, in_ch=2, reps=20):
    model.eval()
    torch.set_num_threads(1)
    x = torch.randn(1, n_epochs, in_ch, 60)
    model(x)
    t = time.perf_counter()
    for _ in range(reps):
        model(x)
    return 1000 * (time.perf_counter() - t) / reps


def deployment_report(model):
    cfg = model.cfg
    return {"params": count_params(model),
            "fp32_state_dict_bytes": model_size_bytes(model),
            "int8_weight_bytes": int8_weight_bytes(model),
            "macs_per_epoch": macs_per_epoch(cfg),
            "cpu_latency_ms_full_night_1thread": cpu_latency_ms(model, in_ch=cfg.in_channels)}
