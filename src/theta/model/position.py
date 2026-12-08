import math

import torch
from torch import nn


class ProjectedSinusoidalPositionEmbeddings(nn.Module):
    """Mix full-width sinusoids and per-token conditioning into the input."""

    def __init__(
        self, embedding_dim: int, pos_columns: list[int], extra_dim: int = 0
    ) -> None:
        super().__init__()
        if embedding_dim % 2:
            raise ValueError("embedding_dim must be even")
        self.embedding_dim = embedding_dim
        self.pos_columns = list(pos_columns)
        self.extra_dim = extra_dim
        self.mix = nn.Linear(
            len(self.pos_columns) * embedding_dim + extra_dim, embedding_dim
        )
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / embedding_dim)
        )
        self.div_term: torch.Tensor
        self.register_buffer("div_term", div_term)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        extra: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        if sum(item.shape[-1] for item in extra) != self.extra_dim:
            raise ValueError(
                f"Expected extra vectors totalling {self.extra_dim} columns, "
                f"got {[item.shape[-1] for item in extra]}"
            )
        angles = pos[..., self.pos_columns].unsqueeze(-1).float() * self.div_term
        pos_emb = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(
            -2
        )
        pos_emb = pos_emb.flatten(-2).to(x.dtype)
        parts = [item.to(pos_emb.dtype) for item in extra]
        parts = [
            item.expand(-1, pos_emb.shape[1], -1) if item.shape[1] == 1 else item
            for item in parts
        ]
        return x + self.mix(torch.cat([*parts, pos_emb], dim=-1))
