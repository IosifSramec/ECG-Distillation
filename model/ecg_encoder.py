import torch.nn as nn

class ECGEncoder(nn.Module):
    def __init__(self, n_classes, embedding_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            # block 1: (1, 500) → (16, 250)
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            # block 2: (16, 250) → (32, 125)
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            # block 3: (32, 125) → (64, 62)
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.embedding  = nn.Linear(64, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):                 # x: (batch, 1, 500)
        x = self.features(x)              # (batch, 64, 62)
        x = self.gap(x).squeeze(-1)       # (batch, 64)
        emb = self.embedding(x)           # (batch, 128)
        return self.classifier(emb)       # logits (batch, n_classes)

    def get_embedding(self, x):           # for EER evaluation (the classifier is dropped)
        x = self.features(x)
        x = self.gap(x).squeeze(-1)
        return self.embedding(x)          # (batch, 128)
