"""Function-preserving latent reparameterization of a set of weight tensors.

    W(z) = W0 + D(z) - D(z0)

``D`` is Theta's frozen decoder and ``z0`` the encoder's latents of ``W0``, so
the network starts exactly at ``W0`` whatever the reconstruction error is, and
every later change is one the decoder can express.  This generalizes the
single-window recipe of ``notebooks/train.ipynb`` to any number of windows and
to a subset of a larger model's state dict.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from theta import WeightSpacePipeline

Delta = dict[str, torch.Tensor]


class AnchoredLatent(nn.Module):
    """Trainable Theta latents whose decoded weights start exactly at ``state_dict``."""

    def __init__(
        self,
        pipeline: WeightSpacePipeline,
        state_dict: dict[str, torch.Tensor],
        lape: dict[str, torch.Tensor] | None = None,
        description: torch.Tensor | None = None,
        shell: bool = True,
        batch_size: int = 4,
    ) -> None:
        super().__init__()
        for key, value in state_dict.items():
            if not (value.is_floating_point() and value.numel()):
                raise ValueError(f"{key!r} is not a non-empty floating-point tensor")
        self.theta = [pipeline.model]  # in a list: not a submodule, stays frozen
        self.batch_size = batch_size
        self.use_shell = shell
        theta = pipeline.model
        device = next(theta.parameters()).device
        w0 = {key: value.detach().cpu().float() for key, value in state_dict.items()}
        windows = pipeline.prepare_state(w0, lape, description)
        with torch.no_grad():
            latents = theta.encode(
                [window.tokens for window in windows],
                [window.pos for window in windows],
                signals=[window.signals for window in windows],
                batch_size=batch_size,
            )
        self.positions = torch.stack([window.pos for window in windows])
        self.signals = {
            name: torch.stack([window.signals[name] for window in windows])
            for name in windows[0].signals
        }
        # The detokenizer is a fixed selection of decoded values.  Running it
        # once on the values' own indices turns it into a gather per tensor.
        mask = torch.cat([window.mask for window in windows])
        indices = torch.arange(mask.numel(), dtype=torch.float64).view(mask.shape)
        located = pipeline.tokenizer.detokenize(
            indices,
            mask,
            torch.cat([window.pos for window in windows]),
            {key: value.double() for key, value in w0.items()},
        )
        self.index = {key: located[key].long() for key in w0}
        # Like notebooks/train.ipynb, decode without the padding of the last
        # window: full windows in batches, the shorter last one on its own.
        lengths = [int(window.mask.any(dim=-1).sum()) for window in windows]
        full = [i for i, length in enumerate(lengths) if length == len(windows[0].mask)]
        self.groups = [
            (full[start : start + batch_size], lengths[full[0]])
            for start in range(0, len(full), batch_size)
        ] + [([i], length) for i, length in enumerate(lengths) if i not in full]
        self.n_tokens = sum(lengths)
        self.radius = latents[0].shape[-1] ** 0.5
        z0 = torch.stack(latents).float().to(device)
        self.register_buffer("z0", z0.clone())
        self.z = nn.Parameter(self._shell(z0).clone())
        self.w0 = {key: value.to(device) for key, value in w0.items()}
        with torch.no_grad():
            decoded = self.decode(self.z)
        self.base = {key: self.w0[key] - decoded[key] for key in w0}

    def _shell(self, z: torch.Tensor) -> torch.Tensor:
        """Latent tokens rescaled to the norm of a sample from Theta's prior."""
        return self.radius * F.normalize(z, dim=-1) if self.use_shell else z

    def _decode_tokens(self, z: torch.Tensor):
        """Decoded tokens of each group of equally long windows, with its rows."""
        for rows, length in self.groups:
            yield rows, self.theta[0].decode(
                self._shell(z[rows, :length]),
                self.positions[rows, :length],
                signals={name: value[rows, :length] for name, value in self.signals.items()},
                batch_size=self.batch_size,
            )

    def decode(self, z: torch.Tensor) -> Delta:
        """``D(z)`` as a state dict, differentiable in ``z``."""
        width = self.positions.shape[1] * 256
        flat = torch.cat(
            [
                F.pad(tokens.float().flatten(1), (0, width - tokens[0].numel()))
                for _, tokens in self._decode_tokens(z)
            ]
        ).view(-1)
        return {key: flat[index].to(z.device) for key, index in self.index.items()}

    def weights(self, z: torch.Tensor | None = None) -> Delta:
        """``W0 + D(z) - D(z0)``."""
        decoded = self.decode(self.z if z is None else z)
        return {key: self.base[key] + decoded[key] for key in decoded}

    def delta(self, z: torch.Tensor | None = None) -> Delta:
        """``D(z) - D(z0)``, the change of the weights away from ``W0``."""
        return {key: value - self.w0[key] for key, value in self.weights(z).items()}

    def leaf_weights(self) -> Delta:
        """The current weights as leaves, for the memory-bounded two-pass step.

        Backpropagate the task loss to these, then call ``pull_back``: the
        decoder is differentiated one batch of windows at a time, so memory
        does not grow with the number of windows.
        """
        with torch.no_grad():
            weights = self.weights()
        return {key: value.requires_grad_(True) for key, value in weights.items()}

    def pull_back(self, weights: Delta) -> None:
        """Accumulate in ``z.grad`` the gradients stored on ``leaf_weights``."""
        grad = torch.zeros(self.positions.shape[0], self.positions.shape[1] * 256)
        flat = grad.view(-1)
        for key, index in self.index.items():
            if weights[key].grad is not None:
                flat[index] = weights[key].grad.detach().cpu().float()
        for rows, tokens in self._decode_tokens(self.z):
            tokens = tokens.float().flatten(1)
            (tokens * grad[rows, : tokens.shape[1]]).sum().backward()

    @torch.no_grad()
    def project(self) -> None:
        """Put the latents back on the shell (call after an optimizer step)."""
        self.z.copy_(self._shell(self.z))


def norm(delta: Delta) -> float:
    """Frobenius norm of a weight change over all its tensors."""
    return float(torch.sqrt(sum(value.detach().double().square().sum() for value in delta.values())))


def random_weight_control(delta: Delta, generator: torch.Generator) -> Delta:
    """Gaussian noise with the same Frobenius norm as ``delta`` in every tensor."""
    control = {}
    for key, value in delta.items():
        noise = torch.randn(value.shape, generator=generator).to(value)
        control[key] = noise * (value.norm() / noise.norm().clamp_min(1e-30))
    return control


def shuffled_control(delta: Delta, generator: torch.Generator) -> Delta:
    """``delta`` with the entries of every tensor permuted: same values, no structure."""
    control = {}
    for key, value in delta.items():
        order = torch.randperm(value.numel(), generator=generator).to(value.device)
        control[key] = value.flatten()[order].view(value.shape)
    return control


@torch.no_grad()
def random_latent_control(
    anchored: AnchoredLatent,
    target_norm: float,
    generator: torch.Generator,
    iterations: int = 14,
) -> tuple[Delta, float]:
    """A random latent step whose *resulting* weight change has ``target_norm``.

    Equal latent steps are amplified very differently by the decoder, so the
    step size is searched (bisection in log scale) until the decoded change
    matches the norm of the change it is compared against.  Returns the
    change and the latent step size found.  On the shell a random direction
    saturates at the change of a fully random latent; when that is smaller
    than ``target_norm`` the returned change falls short of it, so check its
    norm.
    """
    start = anchored._shell(anchored.z0)
    direction = torch.randn(start.shape, generator=generator).to(start)
    low, high = 1e-4, 1e2
    delta: Delta = {}
    scale = low
    for _ in range(iterations):
        scale = (low * high) ** 0.5
        delta = anchored.delta(start + scale * direction)
        if norm(delta) < target_norm:
            low = scale
        else:
            high = scale
    return delta, scale


def effective_rank(matrix: torch.Tensor) -> float:
    """Exponential of the entropy of the normalized singular values."""
    singular = torch.linalg.svdvals(matrix.double())
    p = singular / singular.sum().clamp_min(1e-30)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum()))


def subspace_overlap(a: torch.Tensor, b: torch.Tensor, rank: int) -> dict[str, float]:
    """Overlap of the top-``rank`` singular subspaces of two matrices.

    ``tr(P_a P_b) / rank`` for the projectors on the left (output) and right
    (input) subspaces: 1 for identical subspaces, about ``rank / dim`` for
    unrelated ones.  Projectors stay well defined when singular values are
    nearly degenerate, where individual singular vectors are not.
    """
    ua, _, vha = torch.linalg.svd(a.double(), full_matrices=False)
    ub, _, vhb = torch.linalg.svd(b.double(), full_matrices=False)
    rank = min(rank, ua.shape[1], ub.shape[1])
    return {
        "left": float((ua[:, :rank].T @ ub[:, :rank]).square().sum() / rank),
        "right": float((vha[:rank] @ vhb[:rank].T).square().sum() / rank),
        "chance_left": rank / a.shape[0],
        "chance_right": rank / a.shape[1],
    }
