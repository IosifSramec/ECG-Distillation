import torch.nn as nn

class ECGEncoder(nn.Module):
    """channels = output channels of the 3 conv blocks. Default (16, 32, 64) is the baseline;
    a narrower tuple gives a smaller student with the same structure (same layer names)."""
    def __init__(self, n_classes, embedding_dim=128, channels=(16, 32, 64)):
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            # block 1: (1, 500) → (c1, 250)
            nn.Conv1d(1, c1, kernel_size=7, padding=3),
            nn.BatchNorm1d(c1), nn.ReLU(), nn.MaxPool1d(2),
            # block 2: (c1, 250) → (c2, 125)
            nn.Conv1d(c1, c2, kernel_size=7, padding=3),
            nn.BatchNorm1d(c2), nn.ReLU(), nn.MaxPool1d(2),
            # block 3: (c2, 125) → (c3, 62)
            nn.Conv1d(c2, c3, kernel_size=7, padding=3),
            nn.BatchNorm1d(c3), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.embedding  = nn.Linear(c3, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):                 # x: (batch, 1, 500)
        return self.classifier(self.get_embedding(x))   # logits (batch, n_classes)

    def get_embedding(self, x):           # for EER evaluation (the classifier is dropped)
        x = self.features(x)              # (batch, c3, 62)
        x = self.gap(x).squeeze(-1)       # (batch, c3)
        return self.embedding(x)          # (batch, embedding_dim)


def inference_macs(model, length=500):
    """Multiply-accumulates of one embedding (conv + linear layers; BN, ReLU, pooling ignored)."""
    macs = 0
    for layer in model.features:
        if isinstance(layer, nn.Conv1d):
            macs += length * layer.out_channels * layer.in_channels * layer.kernel_size[0]   # 'same' padding
        elif isinstance(layer, nn.MaxPool1d):
            length //= 2
    return macs + model.embedding.in_features * model.embedding.out_features
