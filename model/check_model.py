import torch
from model.ecg_encoder import ECGEncoder
m = ECGEncoder(n_classes=64)
out = m(torch.randn(8, 1, 500))
print(out.shape)                                   # torch.Size([8, 64])
print(sum(p.numel() for p in m.parameters()))      # ~35000