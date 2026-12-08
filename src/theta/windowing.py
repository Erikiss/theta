from dataclasses import dataclass, field, replace

import torch

from .tokenizer import ThetaTokenizer


@dataclass
class Window:
    tokens: torch.Tensor
    mask: torch.Tensor
    pos: torch.Tensor
    signals: dict[str, torch.Tensor] = field(default_factory=dict)


def make_windows(
    state_dict: dict[str, torch.Tensor],
    tokenizer: ThetaTokenizer,
    window_size: int,
) -> list[Window]:
    tokens, mask, positions = tokenizer.tokenize(state_dict)
    windows = []
    for start in range(0, tokens.shape[0], window_size):
        window = Window(
            tokens[start : start + window_size],
            mask[start : start + window_size],
            positions[start : start + window_size],
        )
        pad = window_size - window.tokens.shape[0]
        if pad:
            window = Window(
                tokens=torch.cat(
                    [
                        window.tokens,
                        torch.zeros(
                            pad, tokenizer.tokensize, dtype=window.tokens.dtype
                        ),
                    ]
                ),
                mask=torch.cat(
                    [
                        window.mask,
                        torch.zeros(pad, tokenizer.tokensize, dtype=torch.bool),
                    ]
                ),
                pos=torch.cat(
                    [
                        window.pos,
                        _pad_positions(window.pos, pad, tokenizer.position_names),
                    ]
                ),
            )
        windows.append(window)
    return windows


def stitch_windows(windows: list[Window]) -> Window:
    if not windows:
        raise ValueError("Cannot stitch an empty list of windows")
    stitched = Window(
        tokens=torch.cat([window.tokens for window in windows]),
        mask=torch.cat([window.mask for window in windows]),
        pos=torch.cat([window.pos for window in windows]),
    )
    valid = stitched.mask.any(dim=-1)
    return replace(
        stitched,
        tokens=stitched.tokens[valid],
        mask=stitched.mask[valid],
        pos=stitched.pos[valid],
    )


def to_state_dict(
    windows: list[Window],
    reference_state_dict: dict[str, torch.Tensor],
    tokenizer: ThetaTokenizer,
) -> dict[str, torch.Tensor]:
    stitched = stitch_windows(windows)
    return tokenizer.detokenize(
        tokens_input=stitched.tokens,
        mask=stitched.mask,
        position=stitched.pos,
        reference_statedict=reference_state_dict,
    )


def _pad_positions(
    pos: torch.Tensor,
    pad: int,
    position_names: tuple[str, ...],
) -> torch.Tensor:
    steps_by_name = {"layer": 0, "row": 1, "col": 0}
    step = torch.tensor(
        [steps_by_name[name] for name in position_names],
        dtype=pos.dtype,
        device=pos.device,
    )
    keep = step.new_tensor([name != "col" for name in position_names])
    offsets = torch.arange(1, pad + 1, dtype=pos.dtype, device=pos.device).unsqueeze(1)
    return pos[-1] * keep + step * offsets
