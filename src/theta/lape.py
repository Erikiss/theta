from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

LAYER_PROMPT = (
    "Instruct: Represent the functional role of this PyTorch parameter tensor "
    "in its neural network (e.g. convolution weight, normalization bias, "
    "running statistic, attention projection, classifier) and its position in "
    "the architecture. Framework-specific wrapper names, naming-style "
    "differences and numeric indices are unimportant.\nQuery:"
)

LAPE_GUIDANCE = (
    "Generate LAPE embeddings as shown in notebooks/quickstart.ipynb and pass "
    "them with `lape=`."
)

LAPE_CONFIG = {
    "string_format": "lape-v1",
    "dim": 512,
    "producer_dim": 4096,
    "api_model": "qwen/qwen3-embedding-8b",
    "tokenizer_id": "Qwen/Qwen3-Embedding-8B",
    "tokenizer_revision": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    "layer_prompt": LAYER_PROMPT,
}


def layer_string(key: str, shape: tuple[int, ...]) -> str:
    return f"name: {key}, shape: {shape}"


class LAPEResolver:
    """Resolve explicit vectors first, then the store."""

    def __init__(self, store: LAPEStore | None = None) -> None:
        self.store = store
        self.cache: dict[str, torch.Tensor] = {}

    def resolve(
        self,
        state_dict: dict[str, torch.Tensor],
        supplied: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        supplied = supplied or {}
        strings = {
            key: layer_string(key, tuple(value.shape))
            for key, value in state_dict.items()
            if value.is_floating_point() and value.numel()
        }
        vectors = dict(supplied)
        pending = sorted({text for key, text in strings.items() if key not in vectors})
        known = dict(self.cache)
        if self.store is not None:
            known.update(self.store.lookup(pending))
        missing = [text for text in pending if text not in known]
        if missing:
            raise ValueError(
                f"Missing LAPE embedding for {missing[0]!r}. {LAPE_GUIDANCE}"
            )
        self.cache.update(known)
        vectors.update(
            {key: known[text] for key, text in strings.items() if key not in vectors}
        )
        return vectors


class LAPEStore:
    """A lazily loaded matrix of normalized LAPE prefixes."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def lookup(self, strings: list[str]) -> dict[str, torch.Tensor]:
        present = [text for text in strings if text in self.index]
        if not present:
            return {}
        rows = torch.tensor([self.index[text] for text in present])
        return dict(zip(present, self.embeddings[rows].unbind(), strict=True))

    def save_pretrained(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        rows = [None] * len(self.index)
        for text, row in self.index.items():
            rows[row] = text
        (directory / "lape_index.json").write_text(json.dumps(rows) + "\n")
        save_file({"embeddings": self.embeddings}, directory / "lape.safetensors")

    @cached_property
    def index(self) -> dict[str, int]:
        rows = json.loads((self.directory / "lape_index.json").read_text())
        return {text: row for row, text in enumerate(rows)}

    @cached_property
    def embeddings(self) -> torch.Tensor:
        return load_file(self.directory / "lape.safetensors")["embeddings"]
