import math
from collections.abc import Mapping

import torch
from torch import nn

from .conditioning import (
    POSITION_ENCODING_CONCAT,
    LearnedNullSignals,
    build_signal_module,
)
from .gpt_transformer import zero_adaln_heads_
from .sampler import NormalGaussianSampler
from .transformer import ThetaTransformer


class ThetaAutoEncoder(nn.Module):
    """The learned encoder and decoder used by Theta inference."""

    def __init__(
        self,
        encoder: ThetaTransformer,
        decoder: ThetaTransformer,
        sampler: NormalGaussianSampler | None,
        signal_modules: Mapping[str, Mapping[str, Mapping[str, nn.Module]]],
        conditioning_dropout: LearnedNullSignals,
        n_layer: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sampler = sampler
        self.signal_modules = nn.ModuleDict(
            {
                location: nn.ModuleDict(
                    {
                        target: nn.ModuleDict(dict(modules))
                        for target, modules in targets.items()
                    }
                )
                for location, targets in signal_modules.items()
            }
        )
        self.conditioning_dropout = conditioning_dropout
        _gpt2_init(self.encoder, n_layer)
        _gpt2_init(self.decoder, n_layer)
        zero_adaln_heads_(self.encoder)
        zero_adaln_heads_(self.decoder)

    @classmethod
    def from_config(
        cls,
        config: dict,
        signals: Mapping[str, Mapping],
        signal_dims: Mapping[str, int],
    ) -> "ThetaAutoEncoder":
        modules: dict[str, dict[str, dict[str, nn.Module]]] = {}
        for name, spec in signals.items():
            for target, locations in spec["conditioning"].items():
                for location in locations:
                    modules.setdefault(location, {}).setdefault(target, {})[name] = (
                        build_signal_module(
                            target,
                            signal_dims[name],
                            config["condition_dim"],
                            config[location]["d_model"],
                        )
                    )
        condition_dims = {
            location: config["condition_dim"]
            for location, targets in modules.items()
            if "adaln" in targets
        }
        position_dims = {
            location: len(targets[POSITION_ENCODING_CONCAT])
            * config[location]["d_model"]
            for location, targets in modules.items()
        }
        encoder = ThetaTransformer(
            input_dim=config["input_dim"],
            output_dim=config["latent_dim"],
            condition_dim=condition_dims.get("encoder"),
            position_concat_dim=position_dims["encoder"],
            **config["encoder"],
        )
        decoder_config = dict(config["decoder"])
        decoder = ThetaTransformer(
            input_dim=config["latent_dim"],
            output_dim=decoder_config.pop("output_dim"),
            condition_dim=condition_dims.get("decoder"),
            position_concat_dim=position_dims["decoder"],
            **decoder_config,
        )
        null_signals = LearnedNullSignals(
            {name: spec["dropout"] for name, spec in signals.items()},
            signal_dims,
        )
        sampler = None
        if config.get("sampler") is not None:
            sampler_config = dict(config["sampler"])
            prior = sampler_config.pop("prior")
            if prior != "NormalGaussian":
                raise ValueError(f"Unknown sampler prior distribution: {prior}")
            sampler = NormalGaussianSampler(
                z_dim=config["latent_dim"], **sampler_config
            )
        return cls(
            encoder=encoder,
            decoder=decoder,
            sampler=sampler,
            signal_modules=modules,
            conditioning_dropout=null_signals,
            n_layer=config["encoder"]["num_layers"],
        )

    @torch.inference_mode()
    def batch_encode(
        self,
        tokens: list[torch.Tensor],
        positions: list[torch.Tensor],
        batch_size: int = 32,
        signals: list[dict[str, torch.Tensor]] | None = None,
    ) -> list[torch.Tensor]:
        device = next(self.parameters()).device
        dtype = self.encoder.output_layer.weight.dtype
        latents = []
        for start in range(0, len(tokens), batch_size):
            batch = torch.stack(
                [item.to(dtype=dtype) for item in tokens[start : start + batch_size]]
            ).to(device)
            batch_positions = torch.stack(positions[start : start + batch_size]).to(
                device
            )
            batch_signals = (
                _stack_signals(
                    signals[start : start + batch_size],
                    device,
                    self._signal_names("encoder"),
                    dtype,
                )
                if signals is not None
                else None
            )
            prepared = self._prepare_signals(batch_signals, "encoder", batch.shape[0])
            z = self.encoder(
                batch, batch_positions, self._conditions("encoder", prepared)
            )
            if self.sampler is not None:
                z = self.sampler(z)
            latents.extend(z.cpu().unbind(0))
        return latents

    def batch_decode(
        self,
        latents: torch.Tensor,
        positions: torch.Tensor,
        batch_size: int = 32,
        signals: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        dtype = self.decoder.output_layer.weight.dtype
        decoded = []
        for start in range(0, latents.shape[0], batch_size):
            batch = latents[start : start + batch_size].to(device=device, dtype=dtype)
            pos = positions.to(device)
            if pos.ndim == 2:
                pos = pos.unsqueeze(0).expand(batch.shape[0], -1, -1)
            else:
                pos = pos[start : start + batch_size]
            selected = (
                {
                    name: signals[name][start : start + batch_size].to(device)
                    for name in self._signal_names("decoder")
                }
                if signals is not None
                else None
            )
            prepared = self._prepare_signals(selected, "decoder", batch.shape[0])
            decoded.append(
                self.decoder(batch, pos, self._conditions("decoder", prepared)).cpu()
            )
        return torch.cat(decoded)

    def _signal_names(self, location: str) -> set[str]:
        location_modules = self.signal_modules[location]
        assert isinstance(location_modules, nn.ModuleDict)
        names: set[str] = set()
        for targets in location_modules.values():
            assert isinstance(targets, nn.ModuleDict)
            names.update(targets)
        return names

    def _prepare_signals(
        self,
        signals: dict[str, torch.Tensor] | None,
        location: str,
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        routed = self._signal_names(location)
        supplied = signals.keys() if signals is not None else set()
        missing = routed - supplied
        if missing:
            raise ValueError(f"Missing signals for {location}: {sorted(missing)}")
        signals = signals or {}
        return self.conditioning_dropout(
            {name: signals[name] for name in routed}, batch_size
        )

    def _conditions(
        self,
        location: str,
        signals: dict[str, torch.Tensor],
    ) -> dict[str, list[torch.Tensor]]:
        targets = self.signal_modules[location]
        assert isinstance(targets, nn.ModuleDict)
        dtype = self.decoder.output_layer.weight.dtype
        conditions: dict[str, list[torch.Tensor]] = {}
        for target, modules in targets.items():
            assert isinstance(modules, nn.ModuleDict)
            conditions[target] = []
            for name, module in modules.items():
                assert isinstance(module, nn.Module)
                signal = signals[name]
                if signal.ndim == 2:
                    signal = signal.unsqueeze(1)
                conditions[target].append(module(signal.to(dtype)))
        return conditions


def _gpt2_init(module: nn.Module, n_layer: int) -> None:
    for child in module.modules():
        if isinstance(child, nn.Linear):
            nn.init.normal_(child.weight, std=0.02)
            if child.bias is not None:
                nn.init.zeros_(child.bias)
    for name, parameter in module.named_parameters():
        if name.endswith("c_proj.weight"):
            nn.init.normal_(parameter, std=0.02 / math.sqrt(2 * n_layer))


def _stack_signals(
    signals: list[dict[str, torch.Tensor]],
    device: torch.device,
    names: set[str],
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    return {
        name: torch.stack([item[name].to(dtype=dtype) for item in signals]).to(device)
        for name in names
    }
