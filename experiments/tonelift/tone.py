"""Scoring of tonal Fongbe transcriptions.

All texts are compared in NFD, so a tone is always its own combining mark.
The syllable segmentation is a simple (C)V(n) approximation; for a competition
submission, score with the organizers' own scripts.
"""

from __future__ import annotations

import re
import unicodedata

TONES = "̀́̂̄̆̌"  # grave acute circumflex macron breve caron
VOWELS = "aeiouɛɔ"
_TONE = re.compile(f"[{TONES}]")
_KEEP = re.compile(rf"[^a-zɛɔɖ{TONES}0-9 ]")
_SYLLABLE = re.compile(
    rf"[^{VOWELS}{TONES}]*[{VOWELS}][{TONES}]*(?:n(?![{VOWELS}]))?|[^{VOWELS}]+"
)


def normalize(text: str) -> str:
    """Lowercase NFD text with only letters, tone marks, digits and single spaces."""
    text = unicodedata.normalize("NFD", text.lower())
    text = text.replace("ε", "ɛ").replace("Ɛ", "ɛ").replace("-", " ")
    return " ".join(_KEEP.sub("", text).split())


def strip_tones(text: str) -> str:
    return _TONE.sub("", text)


def syllables(text: str) -> list[str]:
    """Syllables of a normalized text, word boundaries dropped."""
    return [s for word in text.split() for s in _SYLLABLE.findall(word)]


def align(ref: list[str], hyp: list[str]) -> tuple[int, list[tuple[int, int]]]:
    """Edit distance of two sequences and the index pairs it aligns as equal."""
    rows, cols = len(ref) + 1, len(hyp) + 1
    dist = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dist[i][0] = i
    for j in range(cols):
        dist[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            dist[i][j] = min(
                dist[i - 1][j] + 1,
                dist[i][j - 1] + 1,
                dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    matches, i, j = [], len(ref), len(hyp)
    while i and j:
        if dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]:
                matches.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif dist[i][j] == dist[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return dist[-1][-1], matches[::-1]


def counts(reference: str, hypothesis: str) -> dict[str, int]:
    """Error counts of one utterance; sum them over utterances, then use ``rates``.

    ``tone_errors`` out of ``tone_pairs``: the syllables that the alignment of
    the tone-stripped texts matches as the same segments, and how many of them
    carry different tone marks.  It measures tone independently of whether the
    segments were recognized.
    """
    ref, hyp = normalize(reference), normalize(hypothesis)
    ref_syl, hyp_syl = syllables(ref), syllables(hyp)
    ref_flat, hyp_flat = [strip_tones(s) for s in ref_syl], [strip_tones(s) for s in hyp_syl]
    flat_errors, pairs = align(ref_flat, hyp_flat)
    return {
        "syllables": len(ref_syl),
        "syllable_errors": align(ref_syl, hyp_syl)[0],
        "flat_errors": flat_errors,
        "tone_pairs": len(pairs),
        "tone_errors": sum(ref_syl[i] != hyp_syl[j] for i, j in pairs),
        "chars": len(ref),
        "char_errors": align(list(ref), list(hyp))[0],
        "words": len(ref.split()),
        "word_errors": align(ref.split(), hyp.split())[0],
    }


def rates(total: dict[str, int]) -> dict[str, float]:
    """Error rates in percent from summed ``counts``."""

    def percent(errors: str, units: str) -> float:
        return 100 * total[errors] / max(total[units], 1)

    return {
        "ser_tonal": percent("syllable_errors", "syllables"),
        "ser_toneless": percent("flat_errors", "syllables"),
        "tone_error": percent("tone_errors", "tone_pairs"),
        "cer": percent("char_errors", "chars"),
        "wer": percent("word_errors", "words"),
    }
