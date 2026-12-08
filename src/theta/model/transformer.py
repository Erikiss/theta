from collections.abc import Mapping, Sequence

import torch
from torch import nn

from .conditioning import POSITION_ENCODING_CONCAT
from .gpt_transformer import GPTTransformer
from .position import ProjectedSinusoidalPositionEmbeddings


class ThetaTransformer(nn.Module):
    """Project weight tokens through a non-causal Transformer."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        adaln_every_n_layers: int,
        pos_columns: list[int],
        position_concat_dim: int = 0,
        condition_dim: int | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        if adaln_every_n_layers != 1:
            raise ValueError("Released checkpoints condition every decoder layer")
        self.input_layer = nn.Linear(input_dim, d_model, bias=False)
        self.position_embedding = ProjectedSinusoidalPositionEmbeddings(
            d_model, pos_columns, position_concat_dim
        )
        self.transformer = GPTTransformer(
            n_layer=num_layers,
            d_model=d_model,
            n_head=nhead,
            condition_dim=condition_dim,
        )
        self.output_layer = nn.Linear(d_model, output_dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        conditions: Mapping[str, Sequence[torch.Tensor]],
    ) -> torch.Tensor:
        x = self.input_layer(x)
        x = self.position_embedding(
            x, pos, extra=tuple(conditions[POSITION_ENCODING_CONCAT])
        )
        adaln = conditions.get("adaln")
        x = self.transformer(x, condition=None if adaln is None else sum(adaln))
        return self.output_layer(x)
