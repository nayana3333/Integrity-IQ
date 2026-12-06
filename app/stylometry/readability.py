"""Flesch reading ease with a small vowel-group syllable heuristic.

Implemented here instead of pulling in ``textstat``: textstat needs NLTK
corpora downloaded at runtime for syllable counting, and when they are
missing it fails - which, in a feature extractor that must never crash on
odd input, turns into a silently-zeroed feature. A 15-line heuristic is
deterministic, dependency-free and accurate enough for a style *fingerprint*
(we compare a writer against themselves, so a consistent bias cancels out).
"""

from __future__ import annotations

import re

_VOWEL_GROUPS = re.compile(r"[aeiouy]+")


def count_syllables(word: str) -> int:
    word = word.lower()
    count = len(_VOWEL_GROUPS.findall(word))
    # Silent trailing "e" ("make") but not "-le" ("table") or "-ee" ("agree").
    if count > 1 and word.endswith("e") and not word.endswith(("le", "ee")):
        count -= 1
    return max(count, 1)


def flesch_reading_ease(n_sentences: int, words: list[str]) -> float:
    if not words or n_sentences <= 0:
        return 0.0
    syllables = sum(count_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / n_sentences) - 84.6 * (syllables / len(words))
