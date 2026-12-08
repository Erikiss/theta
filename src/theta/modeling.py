import os
import warnings
from pathlib import Path
from typing import Any

import torch

with warnings.catch_warnings():
    # Transformers imports kernels, whose Rust classes warn on Python 3.15.
    warnings.filterwarnings(
        "ignore",
        message=r"type builtins\..* has multiple Py_tp_repr .*",
        category=DeprecationWarning,
    )
    from transformers import PreTrainedModel

from .configuration import ThetaConfig
from .model.autoencoder import ThetaAutoEncoder


class ThetaModel(PreTrainedModel):
    config_class = ThetaConfig

    def __init__(self, config: ThetaConfig) -> None:
        super().__init__(config)
        self.autoencoder = ThetaAutoEncoder.from_config(
            config.model, config.signals, config.signal_dims
        )
        self.post_init()

    def encode(self, *args, **kwargs) -> list[torch.Tensor]:
        return self.autoencoder.batch_encode(*args, **kwargs)

    def decode(self, *args, **kwargs) -> torch.Tensor:
        return self.autoencoder.batch_decode(*args, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str] | None,
        *args: Any,
        **kwargs: Any,
    ) -> "ThetaModel":
        kwargs.setdefault("subfolder", "model")
        if pretrained_model_name_or_path is None:
            raise ValueError("pretrained_model_name_or_path is required")
        path = Path(pretrained_model_name_or_path)
        config_path = path / kwargs["subfolder"] / "config.json"
        if path.is_dir() and not config_path.is_file():
            raise ValueError(
                f"Theta model config not found at '{config_path}'. "
                "Pipeline checkpoints store it in the 'model' subfolder; "
                "for a standalone model directory, pass subfolder=''."
            )
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

    def _init_weights(self, module: torch.nn.Module) -> None:
        """Modules initialize themselves during construction."""
