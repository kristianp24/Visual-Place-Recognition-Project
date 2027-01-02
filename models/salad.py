import math
import torch
import torch.nn as nn

# UPDATE: Adapted from the official SALAD implementation.
# https://github.com/serizba/salad/blob/main/models/aggregators/salad.py


# Code adapted from OpenGlue, MIT license
# https://github.com/ucuapps/OpenGlue/blob/main/models/superglue/optimal_transport.py
def log_otp_solver(
    log_a, log_b, M, num_iters: int = 20, reg: float = 1.0
) -> torch.Tensor:
    r"""Sinkhorn matrix scaling algorithm for Differentiable Optimal Transport problem.
    
    This function solves the optimization problem and returns the OT matrix
    for the given parameters.
    
    Args:
        log_a : torch.Tensor
            Source weights
        log_b : torch.Tensor
            Target weights
        M : torch.Tensor
            Metric cost matrix
        num_iters : int
            The number of iterations
        reg : float
            Regularization value
    """

    M = M / reg

    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)

    for _ in range(num_iters):
        u = log_a - torch.logsumexp(
            M + v.unsqueeze(1), dim=2
        ).squeeze()

        v = log_b - torch.logsumexp(
            M + u.unsqueeze(2), dim=1
        ).squeeze()

    return M + u.unsqueeze(2) + v.unsqueeze(1)


# Code adapted from OpenGlue, MIT license
# https://github.com/ucuapps/OpenGlue/blob/main/models/superglue/superglue.py
def get_matching_probs(S, dustbin_score=1.0, num_iters=3, reg=1.0):
    """Sinkhorn algorithm."""

    batch_size, m, n = S.size()

    # UPDATE: Validate that the number of spatial features exceeds
    # the number of clusters.
    if n <= m:
        raise ValueError(
            f"SALAD requires more spatial features ({n}) "
            f"than clusters ({m})."
        )

    # Augment scores matrix
    S_aug = torch.empty(
        batch_size, m + 1, n,
        dtype=S.dtype,
        device=S.device
    )

    S_aug[:, :m, :n] = S
    S_aug[:, m, :] = dustbin_score

    # Prepare normalized source and target log-weights
    norm = -torch.tensor(math.log(n + m), device=S.device)

    log_a = norm.expand(m + 1).contiguous()
    log_b = norm.expand(n).contiguous()

    log_a[-1] = log_a[-1] + math.log(n - m)

    log_a = log_a.expand(batch_size, -1)
    log_b = log_b.expand(batch_size, -1)

    log_P = log_otp_solver(
        log_a,
        log_b,
        S_aug,
        num_iters=num_iters,
        reg=reg
    )

    return log_P - norm


class SALAD(nn.Module):
    """
    This class represents the Sinkhorn Algorithm for Locally
    Aggregated Descriptors (SALAD) model.

    Attributes:
        num_channels (int): The number of channels of the inputs (d).
        num_clusters (int): The number of clusters in the model (m).
        cluster_dim (int): The number of channels of the clusters (l).
        token_dim (int): The dimension of the global scene token (g).
        dropout (float): The dropout rate.
    """

    def __init__(
        self,
        num_channels=256,  # UPDATE: Match ResNet18 layer3 output channels.
        num_clusters=64,
        cluster_dim=128,
        token_dim=256,
        dropout=0.3,
    ) -> None:

        super().__init__()

        self.num_channels = num_channels
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.token_dim = token_dim

        # UPDATE: Expose the descriptor dimension for repository integration.
        self.output_dim = num_clusters * cluster_dim + token_dim

        if dropout > 0:
            dropout = nn.Dropout(dropout)
        else:
            dropout = nn.Identity()

        # MLP for global scene token g
        self.token_features = nn.Sequential(
            nn.Linear(self.num_channels, 512),
            nn.ReLU(),
            nn.Linear(512, self.token_dim)
        )

        # MLP for local features f_i
        self.cluster_features = nn.Sequential(
            nn.Conv2d(self.num_channels, 512, 1),
            dropout,
            nn.ReLU(),
            nn.Conv2d(512, self.cluster_dim, 1)
        )

        # MLP for score matrix S
        self.score = nn.Sequential(
            nn.Conv2d(self.num_channels, 512, 1),
            dropout,
            nn.ReLU(),
            nn.Conv2d(512, self.num_clusters, 1),
        )

        # Dustbin parameter z
        self.dust_bin = nn.Parameter(torch.tensor(1.))


    def forward(self, x):
        """
        # UPDATE: SALAD now accepts spatial feature maps directly
        # rather than a tuple containing features and a global token.

        Args:
            x (torch.Tensor): Spatial feature maps [B, C, H, W].

        Returns:
            f (torch.Tensor): Global descriptor [B, m*l + g].
        """

        # UPDATE: Generate a global scene token using GAP because
        # ResNet18 does not provide a DINOv2-style global token.
        t = x.mean(dim=(2, 3))

        f = self.cluster_features(x).flatten(2)
        p = self.score(x).flatten(2)
        t = self.token_features(t)

        # Sinkhorn algorithm
        p = get_matching_probs(p, self.dust_bin, 3)
        p = torch.exp(p)

        # Normalize to maintain mass
        p = p[:, :-1, :]

        p = p.unsqueeze(1).repeat(
            1, self.cluster_dim, 1, 1
        )

        f = f.unsqueeze(2).repeat(
            1, 1, self.num_clusters, 1
        )

        f = torch.cat([
            nn.functional.normalize(t, p=2, dim=-1),
            nn.functional.normalize(
                (f * p).sum(dim=-1), p=2, dim=1
            ).flatten(1)
        ], dim=-1)

        return nn.functional.normalize(f, p=2, dim=-1)