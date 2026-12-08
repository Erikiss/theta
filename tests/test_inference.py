import json
import warnings
from typing import TypedDict

import pytest
import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from theta import ThetaConfig, ThetaModel, WeightSpacePipeline
from theta.pipeline_weight_space import PIPELINE_CONFIG


def test_tokenizer_roundtrip() -> None:
    tokenizer = pipeline().tokenizer
    model, _ = model_and_signals(1)
    reference = model.state_dict()
    tokens, mask, positions = tokenizer.tokenize(reference)
    rebuilt = tokenizer.detokenize(tokens, mask, positions, reference)
    assert rebuilt.keys() == reference.keys()
    for key, value in reference.items():
        torch.testing.assert_close(rebuilt[key], value)


def test_encode_decode_preserves_native_state_dict_order() -> None:
    pipe = pipeline()
    model = nn.Module()
    model.add_module("z", nn.Linear(2, 1))
    model.add_module("a", nn.Linear(2, 1))
    lape = {key: torch.randn(512) for key in model.state_dict()}

    encoded = pipe.encode(model, lape)
    result = pipe.decode(encoded, lape)

    assert list(encoded.state_dict) == ["z.weight", "z.bias", "a.weight", "a.bias"]
    assert result.state_dict.keys() == model.state_dict().keys()


def test_pipeline_to_ignores_config_values() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        pipeline().to("cpu")


def test_encode_decode() -> None:
    pipe = pipeline()
    model, signals = model_and_signals(1)
    encoded = pipe.encode(model, signals["lape"])
    result = pipe.decode(encoded, signals["lape"], signals["description"])
    assert encoded["latents"] is encoded.latents
    assert result.state_dict.keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        assert result.state_dict[key].shape == value.shape


def test_latent_gradients_through_model_decode() -> None:
    pipe = pipeline()
    pipe.model.requires_grad_(False)
    input_model, signals = model_and_signals(1)
    encoded = pipe.encode(input_model, signals["lape"])
    window = pipe.prepare_state(encoded.state_dict, signals["lape"])[0]
    latent = encoded.latents[0].clone().requires_grad_(True)

    decoded = pipe.model.decode(
        latent.unsqueeze(0),
        window.pos,
        signals={name: value.unsqueeze(0) for name, value in window.signals.items()},
    )
    decoded.square().mean().backward()

    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all()
    assert torch.any(latent.grad != 0)


def test_model_decode_accepts_batched_positions() -> None:
    pipe = pipeline()
    pipe.model.requires_grad_(False)
    input_model, signals = model_and_signals(1)
    encoded = pipe.encode(input_model, signals["lape"])
    windows = pipe.prepare_state(encoded.state_dict, signals["lape"]) * 3
    latents = torch.stack(encoded.latents * 3).clone().requires_grad_(True)

    decoded = pipe.model.decode(
        latents,
        torch.stack([window.pos for window in windows]),
        signals={
            name: torch.stack([window.signals[name] for window in windows])
            for name in windows[0].signals
        },
        batch_size=1,
    )
    expected = torch.cat(
        [
            pipe.model.decode(
                latent.unsqueeze(0),
                window.pos,
                signals={
                    name: value.unsqueeze(0) for name, value in window.signals.items()
                },
            )
            for latent, window in zip(latents, windows, strict=True)
        ]
    )
    torch.testing.assert_close(decoded, expected)
    decoded.square().mean().backward()
    assert latents.grad is not None
    assert torch.any(latents.grad != 0)


def test_model_defaults_to_model_subfolder(tmp_path) -> None:
    ThetaModel(config()).save_pretrained(tmp_path / "model")
    (tmp_path / "model" / "config.json").write_text(
        json.dumps({"d_model": 128, "num_layers": 2})
    )
    loaded = ThetaModel.from_pretrained(tmp_path)
    assert loaded.config.model == config().model


def test_auto_classes_load_model_subfolder(tmp_path) -> None:
    ThetaModel(config()).save_pretrained(tmp_path / "model")
    loaded_config = AutoConfig.from_pretrained(tmp_path, subfolder="model")
    loaded = AutoModel.from_pretrained(tmp_path, subfolder="model")
    assert isinstance(loaded_config, ThetaConfig)
    assert isinstance(loaded, ThetaModel)


def test_model_missing_subfolder_message(tmp_path) -> None:
    with pytest.raises(ValueError, match="model/config.json") as error:
        ThetaModel.from_pretrained(tmp_path)
    assert "pass subfolder=''" in str(error.value)


def test_vae_posterior_mean_inference_and_save(tmp_path) -> None:
    model = ThetaModel(config()).eval()
    tokens = torch.randn(2, 8, 256)
    positions = torch.randn(1, 8, 3).expand(2, -1, -1)
    signals = {
        "description": torch.randn(2, 512),
        "lape": torch.randn(2, 8, 512),
    }

    sampler = model.autoencoder.sampler
    assert sampler is not None
    posterior_input = torch.randn(2, 8, 128)
    torch.testing.assert_close(
        sampler(posterior_input), sampler.fc_mean(posterior_input)
    )
    latents = model.encode(
        list(tokens),
        list(positions),
        signals=[
            {"description": signals["description"][i], "lape": signals["lape"][i]}
            for i in range(2)
        ],
    )
    stacked_latents = torch.stack(latents)
    decoded = model.decode(stacked_latents, positions[0], signals=signals)
    assert decoded.shape == tokens.shape

    model.save_pretrained(tmp_path / "model")
    loaded = ThetaModel.from_pretrained(tmp_path)
    assert loaded.autoencoder.sampler is not None
    torch.testing.assert_close(
        loaded.autoencoder.sampler.fc_mean.weight,
        model.autoencoder.sampler.fc_mean.weight,
    )


def test_hub_load(tmp_path, monkeypatch) -> None:
    source = pipeline()
    source.save_pretrained(tmp_path)
    monkeypatch.setattr(
        "theta.pipeline_weight_space.PIPELINE_CONFIG",
        {name: source.config[name] for name in PIPELINE_CONFIG},
    )

    def download(repo_id, filename, **kwargs):
        assert repo_id == "weightspacelabs/test"
        return str(tmp_path / filename)

    monkeypatch.setattr("theta.pipeline_weight_space.hf_hub_download", download)
    monkeypatch.setattr(
        ThetaModel,
        "from_pretrained",
        classmethod(lambda cls, repo_id, **kwargs: source.model),
    )
    loaded = WeightSpacePipeline.from_pretrained("weightspacelabs/test")
    assert loaded.config["tokenizer_config"]["tokenizer_class"] == "mixed"
    assert loaded.config["window_config"] == {"window_size": 8, "pad_windows": True}
    assert not loaded.config["use_amp"]
    assert loaded.tokenizer.dtype is torch.float32
    input_model, signals = model_and_signals(3)
    expected = source.decode(
        source.encode(input_model, signals["lape"]),
        signals["lape"],
        signals["description"],
    ).state_dict
    actual = loaded.decode(
        loaded.encode(input_model, signals["lape"]),
        signals["lape"],
        signals["description"],
    ).state_dict
    assert not loaded.model.training
    for key in expected:
        torch.testing.assert_close(expected[key], actual[key])


def test_pipeline_local_roundtrip(tmp_path, monkeypatch) -> None:
    source = pipeline()
    source.save_pretrained(tmp_path)
    monkeypatch.setattr(
        "theta.pipeline_weight_space.PIPELINE_CONFIG",
        {name: source.config[name] for name in PIPELINE_CONFIG},
    )

    def unexpected_download(*args, **kwargs):
        raise AssertionError("local loading must not download files")

    monkeypatch.setattr(
        "theta.pipeline_weight_space.hf_hub_download", unexpected_download
    )
    loaded = WeightSpacePipeline.from_pretrained(tmp_path)
    assert not loaded.model.training

    input_model, signals = model_and_signals(3)
    expected = source.decode(
        source.encode(input_model, signals["lape"]),
        signals["lape"],
        signals["description"],
    ).state_dict
    actual = loaded.decode(
        loaded.encode(input_model, signals["lape"]),
        signals["lape"],
        signals["description"],
    ).state_dict
    for key in expected:
        torch.testing.assert_close(expected[key], actual[key])


class Signals(TypedDict):
    description: torch.Tensor
    lape: dict[str, torch.Tensor]


def config() -> ThetaConfig:
    return ThetaConfig(d_model=128, num_layers=2)


def pipeline() -> WeightSpacePipeline:
    return WeightSpacePipeline(
        model=ThetaModel(config()).eval(),
        tokenizer_config={
            "tokenizer_class": "mixed",
            "tokensize": 256,
            "device": "cpu",
            "mode": "full_model",
            "padding": "zero",
            "concat_weight_bias": False,
            "weight_bias_names_only": False,
            "dtype": "float32",
            "positions": "row-col",
        },
        window_config={"window_size": 8, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
        use_amp=False,
    )


def model_and_signals(
    seed: int,
) -> tuple[nn.Module, Signals]:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4), nn.Linear(4, 2))
    lape = {
        key: torch.randn(512)
        for key, value in model.state_dict().items()
        if value.is_floating_point()
    }
    return model, {"description": torch.randn(512), "lape": lape}
