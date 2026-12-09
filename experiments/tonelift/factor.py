"""How unified and factored is the model's readout of tone?

After Kumar, Clune, Lehman and Stanley, "Questioning Representational Optimism
in Deep Learning: The Fractured Entangled Representation Hypothesis" (2025).
That paper contrasts a unified factored representation (UFR), where one
regularity is represented once and reused, with a fractured entangled one
(FER), where it is re-learned in pieces.  It gives no scalar for it; the score
here is one concrete reading of the idea for this model.

The CTC head has one row per character, and the vocabulary has every vowel
with every tone as its own character (a à á ǎ, e è é ě, ...).  Tone is one
regularity across vowels.  A unified readout adds the same "low", "high" and
"rising" direction to every vowel's row; a fractured one learns fifteen
unrelated rows.
"""

from __future__ import annotations

import unicodedata

import torch

VOWELS = "aeiou"
TONES = {"low": "̀", "high": "́", "rising": "̌"}


def tone_table(vocab: dict[str, int]) -> torch.Tensor:
    """Token ids as a (vowel, tone) table; column 0 is the vowel without a tone mark."""
    rows = []
    for vowel in VOWELS:
        marked = [unicodedata.normalize("NFC", vowel + mark) for mark in TONES.values()]
        rows.append([vocab[vowel]] + [vocab[char] for char in marked])
    return torch.tensor(rows)


def tone_directions(head: torch.Tensor, table: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
    """What each tone adds to each vowel's row of the head: (vowel, tone, features).

    With ``frames`` (hidden states entering the head, one per row), what it
    adds to the vowel's logit on each of those frames instead:
    (vowel, tone, frames).
    """
    rows = head[table]
    directions = rows[:, 1:] - rows[:, :1]
    if frames is None:
        return directions
    # Centered over the frames: a constant offset of a logit is a bias, not a representation.
    return directions @ (frames - frames.mean(dim=0, keepdim=True)).T


def unification(head: torch.Tensor, table: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
    """Share of the tone directions' energy that is common to all vowels.

    1 when every vowel gets exactly the same direction per tone (unified,
    factored), about ``1 / len(VOWELS)`` = 0.2 for unrelated directions
    (fractured).  Differentiable in ``head`` and ``frames``.

    Pass ``frames`` to measure it on the function.  On the weights alone the
    score can be driven to 0 or 1 without changing what the model computes,
    by moving the rows along directions the hidden states never take.
    """
    directions = tone_directions(head, table, frames)
    shared = directions.mean(dim=0, keepdim=True)
    return directions.shape[0] * shared.square().sum() / directions.square().sum().clamp_min(1e-30)


def per_tone(head: torch.Tensor, table: torch.Tensor, frames: torch.Tensor | None = None) -> dict[str, float]:
    """``unification`` separately for each tone."""
    directions = tone_directions(head, table, frames)
    shared = directions.mean(dim=0)
    share = directions.shape[0] * shared.square().sum(-1) / directions.square().sum((0, 2))
    return {name: float(value) for name, value in zip(TONES, share)}


def tone_agreement(logits: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """How far the tone the model hears is independent of the vowel it hears, in [0, 1].

    On the frames where the model emits a vowel, every vowel's four logits
    give a distribution over tones.  In a factored readout the five
    distributions agree.  Returns 1 minus their mean Jensen-Shannon divergence
    (in bits, which is at most log2(5)), averaged over those frames.  Unlike
    ``unification`` it is bounded per frame and ignores frames where vowel
    logits do not matter, so it cannot be moved by rescaling unused logits.
    """
    emitting = torch.isin(logits.argmax(-1), table.flatten())
    log_q = logits[emitting][:, table].log_softmax(-1)  # frames, vowels, tones
    mean = log_q.exp().mean(dim=1, keepdim=True)
    divergence = (log_q.exp() * (log_q - mean.clamp_min(1e-30).log())).sum(-1).mean(-1)
    return 1 - (divergence / torch.log(torch.tensor(2.0))).mean() / torch.log2(torch.tensor(5.0))


def unification_logits(logits: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``unification`` from the logits of some frames, for a head of any shape.

    For a linear head this equals ``unification(head, table, frames)``.
    """
    directions = logits[:, table[:, 1:]] - logits[:, table[:, :1]]  # frames, vowels, tones
    directions = directions - directions.mean(dim=0, keepdim=True)
    shared = directions.mean(dim=1, keepdim=True)
    return directions.shape[1] * shared.square().sum() / directions.square().sum().clamp_min(1e-30)
