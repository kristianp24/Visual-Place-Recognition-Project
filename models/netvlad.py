import torch
import torch.nn as nn
import torch.nn.functional as F


class NetVLAD(nn.Module):
    

    def __init__(self, num_clusters: int = 64, dim: int = 256, alpha: float = 100.0, normalize_input: bool = True):
        super().__init__()
        self.num_clusters = num_clusters
        self.dim = dim
        self.alpha = alpha
        self.normalize_input = normalize_input

        
        self.centroids = nn.Parameter(torch.rand(num_clusters, dim))

        
        self.conv = nn.Conv2d(dim, num_clusters, kernel_size=1, bias=True)

        self._init_params()

    def _init_params(self):
        with torch.no_grad():
            if self.normalize_input:
                self.centroids.copy_(F.normalize(self.centroids, p=2, dim=1))

            self.conv.weight.copy_(
                (2.0 * self.alpha * self.centroids).unsqueeze(-1).unsqueeze(-1)
            )
            self.conv.bias.copy_(
                -self.alpha * self.centroids.norm(dim=1).pow(2)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, D, H, W = x.shape
            if D != self.dim:
                raise ValueError(f"Expected {self.dim} channels, got {D}.")

            if self.normalize_input:
                x = F.normalize(x, p=2, dim=1)  # (B, D, H, W)

            soft_assign = self.conv(x)  # (B, K, H, W)
            soft_assign = soft_assign.view(B, self.num_clusters, -1)  # (B, K, N), N = H*W
            soft_assign = F.softmax(soft_assign, dim=1)  # (B, K, N)

            
            x_flatten = x.view(B, D, -1)  # (B, D, N)
            sum_weighted_x = torch.bmm(soft_assign, x_flatten.transpose(1, 2))  # (B, K, D)
            sum_weights = soft_assign.sum(dim=-1, keepdim=True)  # (B, K, 1)
            vlad = sum_weighted_x - sum_weights * self.centroids.unsqueeze(0)  # (B, K, D)

            vlad = F.normalize(vlad, p=2, dim=2)  # (B, K, D)
            vlad = vlad.view(B, -1)  # (B, K * D)
            vlad = F.normalize(vlad, p=2, dim=1)  # (B, K * D)
            return vlad


