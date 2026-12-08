from collections.abc import Mapping

import torch
from torch import nn

POSITION_ENCODING_CONCAT = "position_encoding_concat"


def build_signal_module(
    target: str,
    signal_dim: int,
    condition_dim: int | None,
    d_model: int,
) -> nn.Module:
    if target == POSITION_ENCODING_CONCAT:
        return nn.Linear(signal_dim, d_model)
    if target != "adaln":
        raise ValueError(f"Unsupported conditioning target {target!r}")
    if condition_dim is None:
        raise ValueError("model.condition_dim is required for AdaLN")
    return ConditionEmbedder(signal_dim, condition_dim)


class LearnedNullSignals(nn.Module):
    """Replace absent signals with their learned null vectors."""

    def __init__(
        self, probabilities: Mapping[str, float], signal_dims: Mapping[str, int]
    ) -> None:
        super().__init__()
        self.nulls = nn.ParameterDict(
            {
                name: nn.Parameter(torch.empty(signal_dims[name]))
                for name, probability in probabilities.items()
                if probability > 0
            }
        )
        for null in self.nulls.values():
            nn.init.normal_(null, std=0.02)

    def forward(
        self,
        signals: Mapping[str, torch.Tensor],
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        result = dict(signals)
        for name in sorted(self.nulls.keys() & signals.keys()):
            signal = signals[name]
            if signal.ndim not in (2, 3) or signal.shape[0] != batch_size:
                raise ValueError(
                    f"Invalid shape for signal {name!r}: {tuple(signal.shape)}"
                )
            if signal.shape[-1] != self.nulls[name].numel():
                raise ValueError(
                    f"Invalid width for signal {name!r}: {signal.shape[-1]}"
                )
            mask = (signal == 0).all(dim=tuple(range(1, signal.ndim)))
            mask = mask.reshape(batch_size, *([1] * (signal.ndim - 1)))
            result[name] = torch.where(mask, self.nulls[name].to(signal), signal)
        return result


class ConditionEmbedder(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.bottleneck = nn.Sequential(
            nn.Linear(input_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
            nn.LayerNorm(condition_dim),
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.dim() != 3 or signal.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected (B, 1 or N, {self.input_dim}), got {tuple(signal.shape)}"
            )
        return self.bottleneck(signal)
