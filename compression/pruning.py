"""
Unstructured magnitude pruning of the ECGEncoder embedding path.

In every prunable layer (the 3 Conv1d layers and the embedding Linear), the given fraction of the weights
with the smallest absolute value is set to zero. The same fraction is used in every layer (layer-wise,
not global): BatchNorm after each conv rescales its output, so weight magnitudes are not comparable across
layers. Biases, BatchNorm parameters and the classifier (not used at inference) are not pruned.

Optional fine-tuning: the pruned model is trained a few more epochs on the train persons, with the pruned
weights kept at zero (torch.nn.utils.prune keeps a mask that is applied in every forward pass).
"""
import copy

import torch
import torch.nn as nn
from torch.nn.utils import prune
from torch.utils.data import DataLoader

from data_processing.torch_dataset import ECGDataset

PRUNABLE = ("features.0", "features.4", "features.8", "embedding")


def prunable_modules(model):
    named = dict(model.named_modules())
    return [(name, named[name]) for name in PRUNABLE]


def apply_pruning(encoder, amount):
    """Copy of encoder with `amount` (0..1) of the weights of every prunable layer masked to zero.
    The masks stay attached (needed for fine-tuning); call make_permanent() afterwards."""
    model = copy.deepcopy(encoder)
    for _, module in prunable_modules(model):
        prune.l1_unstructured(module, name="weight", amount=amount)
    return model


def make_permanent(model):
    """Remove the pruning masks: the zeros become ordinary weights."""
    for _, module in prunable_modules(model):
        if prune.is_pruned(module):
            prune.remove(module, "weight")
    return model


def fine_tune(model, X_train, y_train, epochs=10, lr=1e-4, batch_size=32, seed=0):
    """Train the (masked) model a few epochs with cross-entropy on the train persons; masks keep zeros at zero."""
    torch.manual_seed(seed)
    loader = DataLoader(ECGDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model.eval()


def count_weights(model):
    """(total, nonzero) number of weights in the prunable layers."""
    total = nonzero = 0
    for _, module in prunable_modules(model):
        w = module.weight.detach()
        total += w.numel()
        nonzero += int((w != 0).sum())
    return total, nonzero


def inference_params(model):
    """(total, nonzero) parameters of the inference path (features + embedding, BN folded is ignored)."""
    total = nonzero = 0
    for name, p in model.named_parameters():
        if name.startswith("classifier"):
            continue
        total += p.numel()
        nonzero += int((p.detach() != 0).sum())
    return total, nonzero


def sparsity_per_layer(model):
    return {name: float((module.weight.detach() == 0).float().mean()) for name, module in prunable_modules(model)}
