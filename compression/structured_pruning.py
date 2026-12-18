"""
Structured (channel) pruning of the ECGEncoder: whole output channels of every conv block are removed and the
network is rebuilt narrower, so parameters, memory and MACs really shrink (no zeros to store or skip).

Criterion: |gamma| of the BatchNorm after each conv (network slimming, Liu et al. 2017). The filter norm of the
conv says little here, because BatchNorm renormalises the conv output; gamma is the scale the channel finally
gets. The same fraction of channels is removed in every block (layer-wise, like the unstructured pruning).
The kept channels keep their trained weights: conv out-channels, BatchNorm parameters and running statistics,
in-channels of the next conv, input features of the embedding Linear. The classifier is copied unchanged.
Fine-tuning afterwards: compression.pruning.fine_tune (no masks are needed, the network is simply smaller).
"""
import torch

from model.ecg_encoder import ECGEncoder

CONV_IDX = (0, 4, 8)          # positions of the 3 Conv1d layers in encoder.features; BatchNorm follows each


def kept_channels(encoder, amount):
    """Indices (sorted) of the channels kept in each block: the (1 - amount) largest |gamma|."""
    keep = []
    for i in CONV_IDX:
        gamma = encoder.features[i + 1].weight.detach().abs()
        n_keep = max(1, round(len(gamma) * (1 - amount)))
        keep.append(torch.sort(torch.topk(gamma, n_keep).indices).values)
    return keep


@torch.no_grad()
def prune_channels(encoder, amount):
    """New, narrower ECGEncoder with `amount` (0..1) of the channels of every conv block removed."""
    keep = kept_channels(encoder, amount)
    small = ECGEncoder(n_classes=encoder.classifier.out_features, embedding_dim=encoder.embedding.out_features,
                       channels=tuple(len(k) for k in keep))
    in_keep = torch.tensor([0])                                       # the single input channel
    for i, out_keep in zip(CONV_IDX, keep):
        conv, small_conv = encoder.features[i], small.features[i]
        small_conv.weight.copy_(conv.weight[out_keep][:, in_keep])
        small_conv.bias.copy_(conv.bias[out_keep])
        bn, small_bn = encoder.features[i + 1], small.features[i + 1]
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(small_bn, name).copy_(getattr(bn, name)[out_keep])
        small_bn.num_batches_tracked.copy_(bn.num_batches_tracked)
        in_keep = out_keep
    small.embedding.weight.copy_(encoder.embedding.weight[:, in_keep])
    small.embedding.bias.copy_(encoder.embedding.bias)
    small.classifier.load_state_dict(encoder.classifier.state_dict())
    return small.eval()
