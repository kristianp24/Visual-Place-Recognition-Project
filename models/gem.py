import torch
import torch.nn as nn


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))
        self.eps = eps

    def forward(self, x):
        x = x.float().clamp(min=self.eps).pow(self.p)
        return x.mean(dim=(-2, -1), keepdim=True).pow(1.0 / self.p)
