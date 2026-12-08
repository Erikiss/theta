from transformers import AutoConfig, AutoModel

from .configuration import ThetaConfig
from .lape import LAPEStore
from .modeling import ThetaModel
from .pipeline_weight_space import (
    DecodedModel,
    EncodedModel,
    WeightSpacePipeline,
)

AutoConfig.register(ThetaConfig.model_type, ThetaConfig)
AutoModel.register(ThetaConfig, ThetaModel)

__all__ = [
    "DecodedModel",
    "EncodedModel",
    "LAPEStore",
    "ThetaConfig",
    "ThetaModel",
    "WeightSpacePipeline",
]
