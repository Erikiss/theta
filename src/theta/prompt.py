from typing import Any

import torch

from .lape import LAPE_GUIDANCE
from .tokenizer import ThetaTokenizer
from .windowing import Window


def prepare_description(vector: torch.Tensor, dim: int) -> torch.Tensor:
    return _normalize_signal(vector, dim, "Invalid description signal")


def prepare_lape(vector: torch.Tensor, dim: int) -> torch.Tensor:
    return _normalize_signal(
        vector, dim, "Invalid LAPE embedding", f" {LAPE_GUIDANCE}"
    ).half()


def attach_signals(
    windows: list[Window],
    signals: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    tokenizer: ThetaTokenizer,
    signal_dims: dict[str, int],
) -> None:
    description = prepare_description(
        signals["description"], signal_dims["description"]
    )
    lape = signals["lape"]
    if not isinstance(lape, dict):
        raise ValueError(
            "Invalid LAPE: expected a dict mapping state-dict keys to "
            f"1D tensors. {LAPE_GUIDANCE}"
        )
    vectors = {
        key: prepare_lape(vector, signal_dims["lape"]) for key, vector in lape.items()
    }
    layer_keys = [
        key
        for key, value in state_dict.items()
        if value.is_floating_point() and value.numel()
    ]
    for window in windows:
        window.signals["description"] = description.expand(window.pos.shape[0], -1)
        token_layers = window.pos[..., tokenizer.position_column("layer")].long()
        indices, inverse = token_layers.unique(return_inverse=True)
        keys = [layer_keys[index] for index in indices.tolist()]
        missing = sorted(set(keys) - vectors.keys())
        if missing:
            raise ValueError(
                f"Invalid LAPE: missing state-dict keys {missing}. {LAPE_GUIDANCE}"
            )
        window.signals["lape"] = torch.stack([vectors[key] for key in keys])[inverse]


def _normalize_signal(
    vector: torch.Tensor,
    dim: int,
    label: str,
    guidance: str = "",
) -> torch.Tensor:
    if not isinstance(vector, torch.Tensor) or vector.ndim != 1:
        raise ValueError(f"{label}: expected a 1D tensor.{guidance}")
    if not torch.isfinite(vector).all() or vector.numel() < dim:
        raise ValueError(f"{label}: expected at least {dim} finite values.{guidance}")
    prefix = vector[:dim].float()
    norm = prefix.norm()
    if not torch.isfinite(norm) or (norm == 0 and vector.any()):
        raise ValueError(f"{label}: expected a finite positive norm.{guidance}")
    if norm > 0:
        prefix = prefix / norm
    return prefix
