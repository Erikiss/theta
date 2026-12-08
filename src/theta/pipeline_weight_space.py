from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import BaseOutput
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

from .lape import LAPE_CONFIG, LAPE_GUIDANCE, LAPEResolver, LAPEStore
from .modeling import ThetaModel
from .prompt import attach_signals
from .tokenizer import ThetaTokenizer
from .windowing import Window, make_windows, to_state_dict

PIPELINE_CONFIG = {
    "tokenizer_config": {},
    "window_config": {"window_size": 2048, "pad_windows": True},
    "signal_dims": {"description": 512, "lape": 512},
}


class WeightSpacePipeline(DiffusionPipeline):
    """Reconstruct weight state dicts."""

    @classmethod
    def _get_signature_keys(cls, obj: Any) -> tuple[list[str], list[str]]:
        """Keep configuration dictionaries out of Diffusers' module traversal."""
        modules, optional = super()._get_signature_keys(obj)
        config_only = {"tokenizer_config", "window_config", "signal_dims"}
        return (
            [name for name in modules if name not in config_only],
            sorted({*optional, *config_only}),
        )

    def __init__(
        self,
        model: ThetaModel,
        tokenizer_config: dict[str, Any],
        window_config: dict[str, Any],
        signal_dims: dict[str, int],
        use_amp: bool = False,
        amp_dtype: str = "bfloat16",
        lape_config: dict[str, Any] = LAPE_CONFIG,
        lape_store: LAPEStore | None = None,
    ) -> None:
        super().__init__()
        if not window_config["pad_windows"]:
            raise ValueError("Released checkpoints require padded windows")
        self.register_modules(model=model)
        self.register_to_config(
            tokenizer_config=tokenizer_config,
            window_config=window_config,
            signal_dims=signal_dims,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            lape_config=lape_config,
        )
        self.tokenizer = ThetaTokenizer()
        self.lape_resolver = LAPEResolver(lape_store)

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | os.PathLike[str], **kwargs: Any
    ) -> "WeightSpacePipeline":
        local_directory = Path(pretrained_model_name_or_path)
        is_local = local_directory.is_dir()
        use_amp = kwargs.pop("use_amp", False)
        amp_dtype = kwargs.pop("amp_dtype", "bfloat16")

        def resolve_file(filename: str) -> Path:
            if is_local:
                return local_directory / filename
            return Path(
                hf_hub_download(
                    repo_id=str(pretrained_model_name_or_path),
                    filename=filename,
                    revision=kwargs.get("revision"),
                    cache_dir=kwargs.get("cache_dir"),
                    force_download=kwargs.get("force_download", False),
                    local_files_only=kwargs.get("local_files_only", False),
                    token=kwargs.get("token"),
                )
            )

        preprocessing = resolve_file("preprocessing/lape_config.json").parent
        lape_config = json.loads((preprocessing / "lape_config.json").read_text())
        if not is_local and not (preprocessing / "lape_index.json").is_file():
            try:
                resolve_file("preprocessing/lape_index.json")
                resolve_file("preprocessing/lape.safetensors")
            except EntryNotFoundError:
                pass
        store = (
            LAPEStore(preprocessing)
            if (preprocessing / "lape_index.json").is_file()
            and (preprocessing / "lape.safetensors").is_file()
            else None
        )
        model = ThetaModel.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        ).eval()
        return cls(
            model=model,
            lape_config=lape_config,
            lape_store=store,
            **PIPELINE_CONFIG,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

    @torch.inference_mode()
    def encode(
        self,
        input_model: torch.nn.Module,
        lape: dict[str, torch.Tensor] | None = None,
        batch_size: int = 32,
    ) -> EncodedModel:
        if not isinstance(input_model, torch.nn.Module):
            raise TypeError("Input model must be an nn.Module")
        state_dict = {
            key: tensor.detach().cpu()
            for key, tensor in input_model.state_dict().items()
        }
        windows = self.prepare_state(state_dict, lape)
        device = next(self.model.parameters()).device
        with torch.autocast(
            device.type,
            enabled=self.config["use_amp"],
            dtype=getattr(torch, self.config["amp_dtype"]),
        ):
            latents = self.model.encode(
                [window.tokens for window in windows],
                [window.pos for window in windows],
                signals=[window.signals for window in windows],
                batch_size=batch_size,
            )
        return EncodedModel(latents=latents, state_dict=state_dict)

    @torch.inference_mode()
    def decode(
        self,
        encoded: EncodedModel,
        lape: dict[str, torch.Tensor] | None = None,
        description: torch.Tensor | None = None,
        batch_size: int = 32,
    ) -> DecodedModel:
        state_dict = {
            key: tensor.detach().cpu() for key, tensor in encoded.state_dict.items()
        }
        windows = self.prepare_state(state_dict, lape, description)
        device = next(self.model.parameters()).device
        with torch.autocast(
            device.type,
            enabled=self.config["use_amp"],
            dtype=getattr(torch, self.config["amp_dtype"]),
        ):
            decoded = self.model.decode(
                torch.stack(encoded.latents),
                torch.stack([window.pos for window in windows]),
                signals={
                    name: torch.stack([window.signals[name] for window in windows])
                    for name in windows[0].signals
                },
                batch_size=batch_size,
            )
        return DecodedModel(
            state_dict=to_state_dict(
                [
                    Window(tokens=value, mask=window.mask, pos=window.pos)
                    for value, window in zip(decoded, windows, strict=True)
                ],
                state_dict,
                self.tokenizer,
            )
        )

    def save_pretrained(
        self,
        save_directory: str | os.PathLike[str],
        safe_serialization: bool = True,
        variant: str | None = None,
        max_shard_size: int | str | None = None,
        push_to_hub: bool = False,
        use_flashpack: bool = False,
        **kwargs: Any,
    ) -> None:
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_options = dict(
            kwargs,
            safe_serialization=safe_serialization,
            variant=variant,
            push_to_hub=push_to_hub,
            use_flashpack=use_flashpack,
        )
        if max_shard_size is not None:
            save_options["max_shard_size"] = max_shard_size
        self.model.save_pretrained(directory / "model", **save_options)
        preprocessing = directory / "preprocessing"
        preprocessing.mkdir(exist_ok=True)
        (preprocessing / "lape_config.json").write_text(
            json.dumps(self.config["lape_config"], indent=2) + "\n"
        )
        if self.lape_resolver.store is not None:
            self.lape_resolver.store.save_pretrained(preprocessing)

    def prepare_state(
        self,
        state_dict: dict[str, torch.Tensor],
        lape: dict[str, torch.Tensor] | None = None,
        description: torch.Tensor | None = None,
    ) -> list[Window]:
        if lape is not None and not isinstance(lape, dict):
            raise ValueError(
                "Invalid LAPE: expected a dict mapping state-dict keys to "
                f"1D tensors. {LAPE_GUIDANCE}"
            )
        signals = {
            "description": (
                torch.zeros(self.config["signal_dims"]["description"])
                if description is None
                else description
            ),
            "lape": self.lape_resolver.resolve(state_dict, lape),
        }
        windows = make_windows(
            state_dict,
            self.tokenizer,
            window_size=self.config["window_config"]["window_size"],
        )
        attach_signals(
            windows, signals, state_dict, self.tokenizer, self.config["signal_dims"]
        )
        return windows


@dataclass
class EncodedModel(BaseOutput):
    latents: list[torch.Tensor]
    state_dict: dict[str, torch.Tensor]


@dataclass
class DecodedModel(BaseOutput):
    state_dict: dict[str, torch.Tensor]
