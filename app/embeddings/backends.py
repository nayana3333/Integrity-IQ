"""Pluggable text-embedding backends behind one tiny interface.

Why three backends? The *same* detection pipeline has to run in two very
different places:

* on a developer laptop (or any 2 GB+ box) where we want the best semantic
  quality - ``minilm`` (sentence-transformers, PyTorch);
* on a 512 MB free-tier container (Render) where PyTorch alone would not
  even fit in memory - ``onnx`` (the same MiniLM weights through
  onnxruntime, ~5x lighter) or ``lexical`` (no model at all: hashed
  word/bigram vectors, ~0 MB, zero downloads, fully deterministic).

Every backend returns L2-normalised float32 vectors, so cosine similarity is
a plain dot product everywhere else in the codebase. Each one also declares
the cosine ``match_threshold`` at which two chunks should be considered "the
same content": neural embeddings put paraphrases around 0.8, while a
lexical vector for the same pair sits lower, so the threshold is a property
of the backend rather than a global constant.
"""

from __future__ import annotations

import itertools
import logging
import re
import zlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from app.core.config import Settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int
    match_threshold: float

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array of L2-normalised embeddings."""
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


# --------------------------------------------------------------------------
# Lexical (dependency-free) backend
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

_STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being
    between both but by can could did do does doing down during each few for from further had has
    have having he her here hers him his how i if in into is it its itself just me more most my no
    nor not now of off on once only or other our out over own same she should so some such than
    that the their them then there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your""".split()
)

_SUFFIX_RULES: tuple[tuple[str, str], ...] = (
    ("ies", "y"), ("ied", "y"), ("ings", ""), ("ing", ""), ("edly", ""), ("ed", ""),
    ("ers", ""), ("er", ""), ("es", ""), ("ly", ""), ("s", ""),
)  # fmt: skip


def _stem(token: str) -> str:
    """A deliberately tiny suffix stripper (plural/verb endings only).

    Good enough to make "plants"/"plant" and "converts"/"converted" collide;
    it is not a linguistically complete stemmer and doesn't need to be.
    """
    if len(token) <= 4 or token.endswith("ss"):
        return token
    for suffix, replacement in _SUFFIX_RULES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


def lexical_tokens(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class LexicalEmbedder:
    """Signed feature-hashing of content-word unigrams + bigrams.

    No model, no download, no training: tokens are hashed into a fixed
    number of buckets with a *stable* hash (``zlib.crc32`` - Python's own
    ``hash()`` is salted per process, which would silently invalidate every
    stored vector after a restart). Catches copied and lightly reworded
    text; unlike a neural embedder it cannot match a paraphrase that shares
    almost no vocabulary with the source.
    """

    name = "lexical"
    dim = 2048
    match_threshold = 0.40

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = lexical_tokens(text)
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for first, second in itertools.pairwise(tokens):
                bigram = f"{first} {second}"
                counts[bigram] = counts.get(bigram, 0) + 1
            for feature, count in counts.items():
                h = zlib.crc32(feature.encode("utf-8"))
                sign = 1.0 if (h >> 31) & 1 else -1.0
                matrix[row, h % self.dim] += sign * (1.0 + np.log(count))  # sublinear tf
        return _l2_normalize(matrix)


# --------------------------------------------------------------------------
# Neural backends (optional dependencies, imported lazily)
# --------------------------------------------------------------------------
_MINILM = "sentence-transformers/all-MiniLM-L6-v2"


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 via sentence-transformers (PyTorch). Best quality, ~1 GB RAM."""

    name = "minilm"
    dim = 384
    match_threshold = 0.80

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(list(texts), normalize_embeddings=True).astype(np.float32)


class OnnxMiniLMEmbedder:
    """The same MiniLM weights through onnxruntime (fastembed): no PyTorch needed."""

    name = "onnx"
    dim = 384
    match_threshold = 0.80

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=_MINILM)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(list(texts))), dtype=np.float32)
        return _l2_normalize(vectors)


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------
def build_embedder(settings: Settings) -> Embedder:
    """Pick an embedder from settings; in ``auto`` mode, the best installed one.

    An *explicitly* requested backend that cannot load raises (fail loudly,
    a misconfigured deploy should not silently degrade). ``auto`` falls
    through minilm -> onnx -> lexical and logs what it chose.
    """
    requested = settings.embedding_backend
    builders: dict[str, type] = {
        "minilm": MiniLMEmbedder,
        "onnx": OnnxMiniLMEmbedder,
        "lexical": LexicalEmbedder,
    }

    if requested != "auto":
        embedder = builders[requested]()
        logger.info("Embedding backend: %s (explicit)", embedder.name)
        return embedder

    for candidate in ("minilm", "onnx"):
        try:
            embedder = builders[candidate]()
        except Exception as exc:  # noqa: BLE001 - ImportError, download failure, OOM-adjacent errors
            logger.info("Embedding backend %r unavailable (%s: %s)", candidate, type(exc).__name__, exc)
            continue
        logger.info("Embedding backend: %s (auto)", embedder.name)
        return embedder

    logger.info("Embedding backend: lexical (auto fallback)")
    return LexicalEmbedder()
