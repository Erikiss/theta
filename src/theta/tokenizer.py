import math
from copy import deepcopy
from typing import Any

import torch
import torch.nn.functional as F

StateDict = dict[str, Any]
PACK_MAX_ROW_WIDTH = 2


class ThetaTokenizer:
    """Convert state dicts to and from the released mixed token representation."""

    tokensize = 256
    device = "cpu"
    dtype = torch.float32
    position_names = ("layer", "row", "col")

    def position_column(self, name: str) -> int:
        return self.position_names.index(name)

    def tokenize(
        self, statedict: StateDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flattened = self._flatten(statedict)
        if not flattened:
            raise ValueError(
                "state dict produced no flattened weights; "
                "contains no nonempty floating tensors"
            )
        layers = self._slice_layers(flattened)
        tokens, masks, structures = zip(*layers)
        return (
            torch.cat(tokens, dim=0),
            torch.cat(masks, dim=0),
            torch.cat(structures, dim=0)[..., 1:],
        )

    def detokenize(
        self,
        tokens_input: torch.Tensor,
        mask: torch.Tensor,
        position: torch.Tensor,
        reference_statedict: StateDict,
    ) -> StateDict:
        structure = torch.cat(
            [
                structure
                for _, _, structure in self._slice_layers(
                    self._flatten(reference_statedict)
                )
            ],
            dim=0,
        )
        valid = mask.any(dim=-1)
        tokens_input, mask = tokens_input[valid], mask[valid]
        if not torch.equal(position[valid], structure[..., 1:]):
            raise ValueError(
                "positions do not follow the reference state dict's "
                "(global, layer, row, col) token order"
            )
        flattened = self._unslice(tokens_input, mask, structure)
        return self._rebuild_state_dict(flattened, reference_statedict)

    @staticmethod
    def _flatten(statedict: StateDict) -> list[torch.Tensor]:
        return [
            tensor.reshape(1 if tensor.ndim <= 1 else tensor.shape[0], -1)
            for tensor in statedict.values()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]

    def _slice_layers(
        self, flattened: list[torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        layers = []
        global_token_idx = 0
        for layer_idx, w in enumerate(flattened):
            if w.dim() != 2:
                raise ValueError(f"Expected a 2D tensor, got {w.shape}")
            slice_layer = (
                self._slice_packed
                if w.shape[1] <= PACK_MAX_ROW_WIDTH
                else self._slice_wide
            )
            tokens, mask, structure = slice_layer(w, layer_idx, global_token_idx)
            global_token_idx += tokens.shape[0]
            layers.append((tokens, mask, structure))
        return layers

    def _slice_wide(
        self, w: torch.Tensor, layer_idx: int, global_token_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        channels, features = w.shape
        tokens_per_channel = math.ceil(features / self.tokensize)
        padded_width = tokens_per_channel * self.tokensize
        padded = F.pad(w.to(self.device), (0, padded_width - features))
        tokens = padded.view(-1, self.tokensize).to(dtype=self.dtype)

        mask = torch.zeros(
            (channels, padded_width), dtype=torch.bool, device=self.device
        )
        mask[:, :features] = True
        mask = mask.view(-1, self.tokensize)

        n_tokens = channels * tokens_per_channel
        channel = torch.arange(
            channels, dtype=torch.int32, device=self.device
        ).repeat_interleave(tokens_per_channel)
        structure = torch.stack(
            [
                torch.arange(
                    global_token_idx,
                    global_token_idx + n_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                channel.new_full((n_tokens,), layer_idx),
                channel,
                torch.arange(
                    tokens_per_channel, dtype=torch.int32, device=self.device
                ).repeat(channels),
            ],
            dim=1,
        )
        return tokens, mask, structure

    def _slice_packed(
        self, w: torch.Tensor, layer_idx: int, global_token_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = w.reshape(-1).to(self.device)
        numel = flat.numel()
        n_tokens = math.ceil(numel / self.tokensize)
        tokens = (
            F.pad(flat, (0, n_tokens * self.tokensize - numel))
            .reshape(n_tokens, self.tokensize)
            .to(dtype=self.dtype)
        )

        mask = torch.zeros(
            n_tokens * self.tokensize, dtype=torch.bool, device=self.device
        )
        mask[:numel] = True
        mask = mask.view(n_tokens, self.tokensize)
        structure = torch.tensor(
            [[global_token_idx + t, layer_idx, t, 0] for t in range(n_tokens)],
            dtype=torch.int32,
            device=self.device,
        )
        return tokens, mask, structure

    def _unslice(
        self,
        tokens_input: torch.Tensor,
        mask: torch.Tensor,
        structure: torch.Tensor,
    ) -> list[torch.Tensor]:
        layer = structure[:, 1]
        return [
            self._unslice_layer(
                tokens_input[layer == layer_idx],
                mask[layer == layer_idx],
                structure[layer == layer_idx],
            )
            for layer_idx in range(int(layer.max().item()) + 1)
        ]

    @staticmethod
    def _unslice_layer(
        tokens: torch.Tensor, mask: torch.Tensor, structure: torch.Tensor
    ) -> torch.Tensor:
        # Stable sorts, last key first, restore lexicographic structural token order.
        order = torch.arange(structure.shape[0], device=structure.device)
        for column in reversed(range(structure.shape[1])):
            order = order[torch.argsort(structure[order, column], stable=True)]
        return tokens[order].flatten()[mask[order].flatten()]

    @staticmethod
    def _rebuild_state_dict(
        flattened: list[torch.Tensor], reference_statedict: StateDict
    ) -> StateDict:
        checkpoint = deepcopy(reference_statedict)
        keys = [
            key
            for key, tensor in reference_statedict.items()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]
        for key, values in zip(keys, flattened, strict=True):
            reference = reference_statedict[key]
            checkpoint[key] = values.reshape(reference.shape).to(reference.dtype)
        return checkpoint
