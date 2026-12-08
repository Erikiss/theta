import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from theta.lape import LAPEResolver, LAPEStore, layer_string
from theta.prompt import prepare_lape


def test_store_with_explicit_supplement_and_missing_error(tmp_path) -> None:
    state = nn.Linear(2, 1).state_dict()
    weight_text = layer_string("weight", tuple(state["weight"].shape))
    weight = torch.tensor([1.0, 0.0, 0.0, 0.0]).half()
    bias = torch.tensor([0.0, 1.0, 0.0, 0.0]).half()
    (tmp_path / "lape_index.json").write_text(json.dumps([weight_text]))
    save_file({"embeddings": weight.unsqueeze(0)}, tmp_path / "lape.safetensors")

    store = LAPEStore(tmp_path)
    store.save_pretrained(tmp_path / "saved")
    torch.testing.assert_close(
        LAPEStore(tmp_path / "saved").lookup([weight_text])[weight_text], weight
    )
    resolver = LAPEResolver(store)
    vectors = resolver.resolve(state, {"bias": bias})
    torch.testing.assert_close(vectors["weight"], weight)
    torch.testing.assert_close(vectors["bias"], bias)

    with pytest.raises(ValueError, match="Missing LAPE embedding.*quickstart.ipynb"):
        resolver.resolve(state)


def test_invalid_embedding_error() -> None:
    with pytest.raises(
        ValueError, match="Invalid LAPE embedding.*1D tensor.*quickstart.ipynb.*lape="
    ):
        prepare_lape(torch.randn(2, 4), 4)
