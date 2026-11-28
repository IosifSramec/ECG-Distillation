import torch
from torch.utils.data import Dataset

class ECGDataset(Dataset):
    def __init__(self, X, y):
        # convert ONCE here: add the channel axis and set the dtypes
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # (N, 500) → (N, 1, 500)
        self.y = torch.tensor(y, dtype=torch.long)                  # (N,)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]                             # ((1, 500), scalar)