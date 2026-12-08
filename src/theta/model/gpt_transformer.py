"""
Code mostly taken / inspired by Andrey Karpathy's NanoGpt implementation:
https://github.com/karpathy/nanoGPT/blob/master/model.py

His References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import torch
import torch.nn as nn
from torch.nn import functional as F


class GPTTransformer(nn.Module):
    """The non-causal Transformer stack used by released Theta checkpoints."""

    def __init__(
        self,
        n_layer: int,
        n_head: int,
        d_model: int,
        condition_dim: int | None = None,
    ):
        super().__init__()
        self.transformer = nn.ModuleList(
            [Block(d_model, n_head, condition_dim) for _ in range(n_layer)]
        )
        conditioned = condition_dim is not None
        self.ln_f = _plain_layer_norm(d_model) if conditioned else nn.Identity()
        self.final_adaln = AdaLNHead(condition_dim, d_model, 2) if conditioned else None

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor | None = None
    ) -> torch.Tensor:
        for block in self.transformer:
            x = block(x, condition)
        if condition is None:
            return self.ln_f(x)
        assert self.final_adaln is not None
        shift, scale = self.final_adaln(condition)
        return self.ln_f(x) * (1 + scale) + shift


def zero_adaln_heads_(module: nn.Module) -> None:
    """Re-zero AdaLN heads after the general Linear initialization."""
    for head in module.modules():
        if isinstance(head, AdaLNHead):
            head.zero_()


class Block(nn.Module):
    """A Transformer block, optionally conditioned with DiT adaLN-Zero."""

    def __init__(self, d_model: int, n_head: int, condition_dim: int | None):
        super().__init__()
        conditioned = condition_dim is not None
        self.ln_1 = (
            _plain_layer_norm(d_model)
            if conditioned
            else nn.LayerNorm(d_model, bias=False)
        )
        self.attn = SelfAttention(d_model, n_head)
        self.ln_2 = (
            _plain_layer_norm(d_model)
            if conditioned
            else nn.LayerNorm(d_model, bias=False)
        )
        self.mlp = MLP(d_model)
        self.adaln = AdaLNHead(condition_dim, d_model, 6) if conditioned else None

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor | None = None
    ) -> torch.Tensor:
        if condition is None:
            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))

        assert self.adaln is not None
        shift_1, scale_1, gate_1, shift_2, scale_2, gate_2 = self.adaln(condition)
        h = self.ln_1(x) * (1 + scale_1) + shift_1
        x = x + gate_1 * self.attn(h)
        h = self.ln_2(x) * (1 + scale_2) + shift_2
        return x + gate_2 * self.mlp(h)


class AdaLNHead(nn.Module):
    """Map a condition to chunks of DiT adaLN-Zero modulation parameters."""

    def __init__(self, condition_dim: int, d_model: int, n: int):
        super().__init__()
        self.n = n
        self.linear = nn.Linear(condition_dim, n * d_model)
        self.zero_()

    def zero_(self) -> None:
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.linear(F.silu(condition)).chunk(self.n, dim=-1)


class SelfAttention(nn.Module):
    """Multi-head non-causal self-attention with normalized queries and keys."""

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0, (
            f"Embedding dimension {d_model} not divisible by number of heads {n_head}."
        )
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        hs = d_model // n_head
        self.q_norm = RMSNorm(hs)
        self.k_norm = RMSNorm(hs)
        self.n_head = n_head
        self.n_embd = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    """Feed-forward layer with a GELU activation."""

    def __init__(self, d_model: int):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4 * d_model, bias=False)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class RMSNorm(nn.Module):
    """RMSNorm computed in float32 for stability under mixed precision."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(x.dtype)


def _plain_layer_norm(d_model: int) -> nn.LayerNorm:
    return nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
