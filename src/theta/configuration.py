from typing import Any

from transformers import PretrainedConfig


class ThetaConfig(PretrainedConfig):
    model_type = "theta"

    def __init__(self, d_model: int, num_layers: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if d_model % 128:
            raise ValueError("Theta d_model must be divisible by the head dimension 128")
        self.d_model = d_model
        self.num_layers = num_layers

    @property
    def model(self) -> dict[str, Any]:
        transformer = {
            "adaln_every_n_layers": 1,
            "d_model": self.d_model,
            "nhead": self.d_model // 128,
            "num_layers": self.num_layers,
            "pos_columns": [1, 2],
        }
        return {
            "condition_dim": 128,
            "encoder": transformer,
            "decoder": {**transformer, "output_dim": 256},
            "input_dim": 256,
            "latent_dim": 128,
            "sampler": {"prior": "NormalGaussian"},
        }

    @property
    def signals(self) -> dict[str, dict[str, Any]]:
        return {
            "description": {
                "conditioning": {"adaln": ["decoder"]},
                "dropout": 0.1,
            },
            "lape": {
                "conditioning": {
                    "position_encoding_concat": ["encoder", "decoder"]
                },
                "dropout": 0.0,
            },
        }

    @property
    def signal_dims(self) -> dict[str, int]:
        return {"description": 512, "lape": 512}
