"""Language-model-free features for AI-generated-text detection.

The GPT-2 perplexity backend is the stronger detector but needs PyTorch and
~500 MB of weights - far beyond a 512 MB free-tier container. This module
is the lightweight alternative: cheap, interpretable surface statistics
that differ systematically between LLM output and human writing.

  * **burstiness** - humans mix very short and very long sentences; LLM
    prose is smoother (low coefficient of variation of sentence length);
  * **lexical diversity** (MATTR, length-robust unlike a raw type/token
    ratio) and long-word share - LLMs favour a formal, evenly spread vocabulary;
  * **stock connectives / buzzwords** - "furthermore", "it is important to
    note", "multifaceted", "delve" ... overrepresented in LLM text;
  * **informality markers** - contractions, first person, questions and
    exclamations are rarer in LLM answers;
  * **repetitive sentence openers** - uniform paragraph structure.

None of these is conclusive alone, which is exactly why the detector's output
is only one input to the fused risk score (see ``app.fusion``) and never a verdict.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter

from app.ingestion.parser import split_sentences

LITE_FEATURE_NAMES = [
    "sent_len_cv",
    "mean_sent_len",
    "mattr",
    "long_word_ratio",
    "avg_word_len",
    "stock_phrase_rate",
    "contraction_rate",
    "first_person_rate",
    "question_exclaim_rate",
    "comma_rate",
    "repeat_opener_ratio",
]

_WORD_RE = re.compile(r"[a-z']+")
_CONTRACTION_RE = re.compile(r"\b\w+(?:n't|'re|'ve|'ll|'d|'m)\b")
_FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"})

_STOCK_PHRASES = (
    "furthermore", "moreover", "additionally", "in conclusion", "in summary", "overall,",
    "it is important to note", "it's important to note", "worth noting", "worth mentioning",
    "crucial", "vital", "pivotal", "delve", "landscape", "multifaceted", "comprehensive",
    "leverage", "foster", "enhance", "facilitate", "underscore", "ensure", "various",
    "a wide range of", "plays a", "ultimately", "in today's", "tapestry", "realm", "robust",
)  # fmt: skip
_STOCK_RE = re.compile("|".join(re.escape(p) for p in _STOCK_PHRASES))

_MATTR_WINDOW = 50


def _mattr(words: list[str], window: int = _MATTR_WINDOW) -> float:
    """Moving-average type/token ratio: average TTR over sliding windows, so
    the value does not shrink as documents get longer (raw TTR does)."""
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)
    ratios = [len(set(words[i : i + window])) / window for i in range(0, len(words) - window + 1, 5)]
    return sum(ratios) / len(ratios)


def extract_lite_features(text: str) -> dict[str, float]:
    normalized = text.replace("’", "'").replace("‘", "'")
    lowered = normalized.lower()
    words = _WORD_RE.findall(lowered)
    n_words = max(len(words), 1)
    sentences = split_sentences(normalized)

    sent_lens = [len(_WORD_RE.findall(s.lower())) for s in sentences] or [0]
    mean_len = statistics.fmean(sent_lens)
    sent_len_cv = statistics.pstdev(sent_lens) / mean_len if mean_len > 0 and len(sent_lens) > 1 else 0.0

    openers = [m.group(0) for s in sentences if (m := _WORD_RE.match(s.lower()))]
    repeat_opener_ratio = max(Counter(openers).values()) / len(openers) if len(openers) > 1 else 0.0

    per100 = 100.0 / n_words
    return {
        "sent_len_cv": sent_len_cv,
        "mean_sent_len": mean_len,
        "mattr": _mattr(words),
        "long_word_ratio": sum(len(w) >= 9 for w in words) / n_words,
        "avg_word_len": sum(len(w) for w in words) / n_words if words else 0.0,
        "stock_phrase_rate": len(_STOCK_RE.findall(lowered)) * per100,
        "contraction_rate": len(_CONTRACTION_RE.findall(lowered)) * per100,
        "first_person_rate": sum(w in _FIRST_PERSON for w in words) * per100,
        "question_exclaim_rate": (normalized.count("?") + normalized.count("!")) * per100,
        "comma_rate": normalized.count(",") * per100,
        "repeat_opener_ratio": repeat_opener_ratio,
    }
