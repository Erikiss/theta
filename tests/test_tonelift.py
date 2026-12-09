import torch
import torch.nn.functional as F_
from torch import nn

from experiments.tonelift import anchored as A
from experiments.tonelift import tone
from tests.test_inference import pipeline
from theta.windowing import Window, to_state_dict


def anchored(shell: bool = True, batch_size: int = 2) -> A.AnchoredLatent:
    torch.manual_seed(0)
    pipe = pipeline()  # windows of 8 tokens
    pipe.model.requires_grad_(False)
    model = nn.Sequential(nn.Linear(300, 5), nn.LayerNorm(5), nn.Linear(5, 3))
    state = dict(model.state_dict())
    lape = {key: torch.randn(512) for key in state}
    return A.AnchoredLatent(pipe, state, lape, shell=shell, batch_size=batch_size)


def test_starts_exactly_at_the_original_weights() -> None:
    latent = anchored()
    assert len(latent.z) > 1 and latent.groups[-1][1] < 8  # several windows, last one short
    weights = latent.weights()
    for key, value in latent.w0.items():
        assert weights[key].shape == value.shape
        torch.testing.assert_close(weights[key], value, atol=1e-6, rtol=0)
    assert A.norm(latent.delta()) < 1e-5


def test_weight_lookup_matches_the_detokenizer() -> None:
    latent = anchored()
    pipe = pipeline()
    lape = {key: torch.randn(512) for key in latent.w0}
    windows = pipe.prepare_state({k: v.cpu() for k, v in latent.w0.items()}, lape)
    tokens = torch.randn(len(windows), 8, 256)
    expected = to_state_dict(
        [Window(value, window.mask, window.pos) for value, window in zip(tokens, windows)],
        latent.w0,
        pipe.tokenizer,
    )
    for key, index in latent.index.items():
        torch.testing.assert_close(tokens.view(-1)[index], expected[key])


def test_two_pass_gradient_equals_the_direct_one() -> None:
    latent = anchored()
    target = {key: torch.randn_like(value) for key, value in latent.w0.items()}

    def loss(weights):
        return sum((weights[key] * target[key]).sum() for key in weights)

    loss(latent.weights()).backward()
    direct = latent.z.grad.clone()
    latent.z.grad = None
    leaves = latent.leaf_weights()
    loss(leaves).backward()
    latent.pull_back(leaves)
    assert direct.abs().sum() > 0
    torch.testing.assert_close(latent.z.grad, direct, rtol=1e-4, atol=1e-6)


def test_latent_training_moves_weights_and_stays_on_shell() -> None:
    latent = anchored()
    optimizer = torch.optim.Adam([latent.z], lr=0.05)
    goal = {key: value + 0.1 for key, value in latent.w0.items()}
    losses = []
    for _ in range(5):
        weights = latent.weights()
        loss = sum((weights[key] - goal[key]).square().sum() for key in weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        latent.project()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert A.norm(latent.delta()) > 0
    torch.testing.assert_close(latent.z.norm(dim=-1), torch.full(latent.z.shape[:2], latent.radius))


def test_controls_match_the_norm_of_the_change() -> None:
    latent = anchored()
    generator = torch.Generator().manual_seed(0)
    delta = {key: 0.01 * torch.randn(value.shape, generator=generator) for key, value in latent.w0.items()}
    noise = A.random_weight_control(delta, generator)
    shuffled = A.shuffled_control(delta, generator)
    for key, value in delta.items():
        torch.testing.assert_close(noise[key].norm(), value.norm())
        torch.testing.assert_close(shuffled[key].flatten().sort().values, value.flatten().sort().values)
    target = 0.5 * A.norm(latent.delta(latent.z0 + torch.randn(latent.z0.shape, generator=generator)))
    control, step = A.random_latent_control(latent, target, generator, iterations=30)
    assert step > 0 and abs(A.norm(control) - target) < 0.05 * target


def test_subspace_overlap_and_rank() -> None:
    torch.manual_seed(0)
    u, v = torch.randn(40, 3), torch.randn(3, 30)
    low = u @ v
    same = A.subspace_overlap(low, 2 * low + 1e-6 * torch.randn(40, 30), rank=3)
    other = A.subspace_overlap(low, torch.randn(40, 3) @ torch.randn(3, 30), rank=3)
    assert same["left"] > 0.99 and same["right"] > 0.99
    assert other["left"] < 0.5 and other["right"] < 0.5
    assert 1 <= A.effective_rank(low) <= 3.01


def test_tone_scores_separate_tones_from_segments() -> None:
    reference = "Vǐ kpɛví malɛnu ví lɛ́ɛ tɔn."
    expected = tone.normalize("vǐ kpɛ ví ma lɛ nu ví lɛ́ ɛ tɔn").split()
    assert tone.syllables(tone.normalize(reference)) == expected
    perfect = tone.rates(tone.counts(reference, "vǐ kpɛví malɛnu ví lɛ́ɛ tɔn"))
    assert perfect["ser_tonal"] == perfect["tone_error"] == perfect["cer"] == 0
    toneless = tone.rates(tone.counts(reference, "vi kpɛvi malɛnu vi lɛɛ tɔn"))
    assert toneless["ser_toneless"] == 0 and toneless["ser_tonal"] == toneless["tone_error"] == 40
    segment = tone.rates(tone.counts(reference, "vǐ kpɛví malɛnu ví lɛ́ɛ tɔ"))
    assert segment["tone_error"] == 0 and segment["ser_toneless"] == segment["ser_tonal"] == 10
    # precomposed and combining tone marks, and the Greek epsilon of older corpora, are the same text
    assert tone.normalize("kpεví") == tone.normalize("kpɛví")


def test_unification_tells_shared_from_separate_tone_directions() -> None:
    import unicodedata

    from experiments.tonelift import factor

    chars = [v for v in factor.VOWELS] + [unicodedata.normalize("NFC", v + m) for v in factor.VOWELS for m in factor.TONES.values()]
    table = factor.tone_table({char: i for i, char in enumerate(chars)})
    assert table.shape == (5, 4) and table.unique().numel() == 20
    torch.manual_seed(0)
    vowels, tones = torch.randn(5, 1, 64), torch.randn(1, 4, 64)
    shared = torch.zeros(20, 64)
    shared[table] = vowels + tones
    separate = torch.randn(20, 64, requires_grad=True)
    assert factor.unification(shared, table) > 0.999
    assert 0.1 < factor.unification(separate, table) < 0.45
    assert all(value > 0.999 for value in factor.per_tone(shared, table).values())
    (1 - factor.unification(separate, table)).backward()
    stepped = separate.detach() - 5.0 * separate.grad
    assert factor.unification(stepped, table) > factor.unification(separate, table)

    # Rows moved along a direction the frames never take: the weights score changes, the function's does not.
    frames = torch.randn(200, 64)
    frames[:, 0] = 0
    moved = separate.detach().clone()
    moved[table[:, 1:].flatten(), 0] += 100.0
    assert factor.unification(moved, table) > 0.9
    torch.testing.assert_close(factor.unification(moved, table, frames), factor.unification(separate.detach(), table, frames))
    assert factor.unification(shared, table, frames) > 0.999
    logits = torch.full((50, 20), -5.0)
    tone_logits = torch.randn(50, 1, 4)
    logits[:, table.flatten()] = (torch.randn(50, 5, 1) + tone_logits).flatten(1)
    assert factor.tone_agreement(logits, table) > 0.999
    assert factor.tone_agreement(torch.randn(50, 20) * 4, table) < 0.9
    head, bias = torch.randn(20, 64), torch.randn(20)
    torch.testing.assert_close(factor.unification_logits(frames @ head.T + bias, table), factor.unification(head, table, frames), rtol=1e-4, atol=1e-6)


def test_wide_head_starts_at_zero_and_gates() -> None:
    from experiments.tonelift.run import WideHead

    torch.manual_seed(0)
    hidden = torch.randn(7, 16)
    for sparse in (False, True):
        head = WideHead(16, 32, 5, sparse)
        assert head(hidden).abs().max() == 0  # the model is unchanged at the start
        nn.init.normal_(head.up.weight)
        out = head(hidden)
        assert out.shape == (7, 5) and out.abs().sum() > 0
    assert head.gate.shape == (7, 32) and 0 < head.active < 1
    off = head.gate <= 0
    without = F_.linear(F_.leaky_relu(head.down(hidden) * head.scale.exp() + head.shift, 0.01) * ~off, head.up.weight, head.up.bias)
    torch.testing.assert_close(out, without)
    assert head.auxiliary.shape == (7, 5) and head.auxiliary.grad_fn is not None
