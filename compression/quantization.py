"""
Post-training static int8 quantization (PTQ) of the ECGEncoder embedding path.

Steps (PyTorch FX graph mode):
  1. take the inference part of the model (features -> pooling -> embedding; the classifier is dropped)
  2. prepare: fuse Conv1d + BatchNorm + ReLU and insert observers that record value ranges
  3. calibrate: run train beats (never test beats) through the model so the observers see real activations
  4. convert: weights and activations become int8 with the scales/zero-points found in step 3

Backend: qnnpack, which uses the full 8-bit range for activations, like the int8 kernels of microcontroller
libraries (ESP-NN, CMSIS-NN). The x86 backend reduces activations to 7 bits (reduce_range, to avoid overflow
on some desktop CPUs); for this model that alone destroys the input precision, so it is not representative.

Layers named in float_layers stay in float32 (mixed precision), e.g. "features.0" = the first conv block,
which sees the raw beat and is the most sensitive to quantization. Layers also named in half_layers run in
float16 instead (half the memory of float32 for those weights and activations).
"""
import copy
import io
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import QConfigMapping, get_default_qconfig
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

BACKEND = "qnnpack"
INPUT_SHAPE = (1, 1, 500)


class EmbeddingNet(nn.Module):
    """Inference part of ECGEncoder: beats (N, 1, 500) -> embeddings (N, d). The classifier is not included."""

    def __init__(self, encoder):
        super().__init__()
        self.features = encoder.features
        self.gap = encoder.gap
        self.embedding = encoder.embedding

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.embedding(x)


@torch.no_grad()
def quantize_ptq(encoder, X_calib, float_layers=(), half_layers=(), batch_size=256):
    """encoder: trained ECGEncoder (float). X_calib: numpy beats (N, 500) from the TRAIN persons.
    float_layers: module names kept out of int8 (float32).
    half_layers:  subset of float_layers that runs in float16 instead (weights, input and output in float16).
    Returns an int8 EmbeddingNet."""
    assert set(half_layers) <= set(float_layers), "half_layers must also be listed in float_layers"
    qmodel = _quantize(encoder, X_calib, float_layers, batch_size)
    for name in half_layers:
        to_half(qmodel.get_submodule(name))
    return qmodel


def to_half(module):
    """Run a float module in float16: weights are stored in float16, its input is rounded to float16,
    and its output is cast back to float32 for the next (int8) layer."""
    module.half()
    module.register_forward_pre_hook(lambda m, args: tuple(a.half() for a in args))
    module.register_forward_hook(lambda m, args, out: out.float())
    return module


@torch.no_grad()
def _quantize(encoder, X_calib, float_layers, batch_size):
    torch.backends.quantized.engine = BACKEND
    model = EmbeddingNet(copy.deepcopy(encoder)).eval()
    qmap = QConfigMapping().set_global(get_default_qconfig(BACKEND))
    for name in float_layers:
        qmap = qmap.set_module_name(name, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # torch.ao.quantization deprecation notices
        prepared = prepare_fx(model, qmap, example_inputs=(torch.randn(INPUT_SHAPE),))
        X = torch.tensor(X_calib, dtype=torch.float32).unsqueeze(1)
        for i in range(0, len(X), batch_size):
            prepared(X[i:i + batch_size])
        return convert_fx(prepared)


def make_embed_fn(model, batch_size=512):
    """numpy beats (N, 500) -> numpy embeddings (N, d), for evaluation.evaluate_encoder."""
    @torch.no_grad()
    def embed(X):
        X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]).numpy()
    return embed


def serialized_bytes(model):
    """Size of the saved state_dict in bytes (weights + quantization parameters + BN buffers)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def weight_bytes(model):
    """Bytes of the weights and biases only (what would be stored in flash on a microcontroller)."""
    total = 0
    for v in model.state_dict().values():
        if isinstance(v, torch.Tensor):
            total += v.numel() * v.element_size()
        elif isinstance(v, tuple):                 # packed params of quantized Linear: (weight, bias)
            total += sum(t.numel() * t.element_size() for t in v if isinstance(t, torch.Tensor))
    return total


def embedding_fidelity(float_fn, quant_fn, X):
    """Mean cosine similarity between the float and the int8 embeddings of the same beats (1.0 = identical)."""
    a, b = float_fn(X), quant_fn(X)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float((a * b).sum(axis=1).mean())
