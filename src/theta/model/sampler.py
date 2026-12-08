import torch
from torch import nn


class NormalGaussianSampler(nn.Module):
    """Produce the posterior mean used by VAE inference."""

    def __init__(self, z_dim: int) -> None:
        super().__init__()
        self.fc_mean = nn.Linear(z_dim, z_dim)
        # Not evaluated during inference, but required to load VAE checkpoints unchanged.
        self.fc_std = nn.Linear(z_dim, z_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc_mean(z)
