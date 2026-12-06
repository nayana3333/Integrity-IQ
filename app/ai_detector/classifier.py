"""AI-generated-text detector: feature extraction + a small linear classifier.

Two backends share one interface (``predict_proba(text) -> (p, features)``):

* ``gpt2`` - perplexity/burstiness under GPT-2 (needs PyTorch; strongest);
* ``lite`` - language-model-free surface features (runs anywhere, ~0 MB).

Each can run in two modes. *Calibrated*: a logistic regression trained on the
HC3 human-vs-ChatGPT dataset (``python -m eval.scripts.train_ai_detector``)
is loaded from ``models/ai_detector_<backend>.json``. *Heuristic*: if no
trained artifact exists, a transparent hand-set prior is used instead - the
detector then reports ``is_calibrated = False`` so the API and dashboard can
say so rather than present a guess as a measurement.

The trained model is stored as plain JSON (feature scaling + coefficients)
rather than a pickled scikit-learn object, so it is human-readable, safe to
load, and immune to scikit-learn version drift between machines.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Literal

from app.core.config import Settings

from .lite_features import LITE_FEATURE_NAMES, extract_lite_features

logger = logging.getLogger(__name__)

Backend = Literal["gpt2", "lite"]
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"


def model_path_for(backend: Backend) -> Path:
    return MODELS_DIR / f"ai_detector_{backend}.json"


def _sigmoid(z: float) -> float:
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


class AITextDetector:
    def __init__(self, backend: Backend = "lite", model_path: str | Path | None = None):
        self.backend: Backend = backend
        self.feature_names = LITE_FEATURE_NAMES if backend == "lite" else _gpt2_feature_names()
        self._artifact: dict | None = None

        path = Path(model_path) if model_path else model_path_for(backend)
        if path.exists():
            self._artifact = json.loads(path.read_text(encoding="utf-8"))
            if self._artifact["feature_names"] != self.feature_names:
                raise ValueError(f"{path} was trained on different features than backend {backend!r} uses")
        else:
            logger.warning(
                "No trained AI-detector model at %s - using the uncalibrated %s heuristic. "
                "Run `python -m eval.scripts.train_ai_detector --backend %s` for calibrated scores.",
                path, backend, backend,
            )  # fmt: skip

    @property
    def is_calibrated(self) -> bool:
        return self._artifact is not None

    @property
    def label(self) -> str:
        return f"{self.backend}-{'trained' if self.is_calibrated else 'heuristic'}"

    def extract_features(self, text: str) -> dict[str, float]:
        if self.backend == "lite":
            return extract_lite_features(text)
        from .gpt2_features import extract_gpt2_features

        return extract_gpt2_features(text)

    def predict_proba(self, text: str) -> tuple[float, dict[str, float]]:
        """Returns ``(probability_ai_generated, raw_features)``."""
        features = self.extract_features(text)
        if self._artifact is not None:
            return _linear_proba(self._artifact, features), features
        return _heuristic_proba(self.backend, features), features


def _gpt2_feature_names() -> list[str]:
    from .gpt2_features import GPT2_FEATURE_NAMES

    return list(GPT2_FEATURE_NAMES)


def _linear_proba(artifact: dict, features: dict[str, float]) -> float:
    z = artifact["intercept"]
    for name, mean, scale, coef in zip(
        artifact["feature_names"], artifact["mean"], artifact["scale"], artifact["coef"], strict=True
    ):
        z += coef * (features[name] - mean) / (scale or 1.0)
    return _sigmoid(z)


def _heuristic_proba(backend: Backend, features: dict[str, float]) -> float:
    if backend == "gpt2":
        # Lower perplexity + lower burstiness => more LLM-like. Anchored loosely on
        # typical GPT-2 perplexity (human prose ~40-80, fluent LLM output ~10-30).
        score = -0.06 * (features["mean_perplexity"] - 35) - 0.8 * (features["burstiness"] - 1.2)
        return _sigmoid(score)

    # Lite prior: each term is (value - typical human value) / spread, signed so
    # that "more LLM-like" pushes the score up. Anchors are rough, documented
    # ranges - a prior to be replaced by the trained model, not a measurement.
    f = features
    score = -1.2
    score += 0.9 * (f["stock_phrase_rate"] - 1.0) / 1.5  # buzzword / connective density
    score -= 0.7 * (f["sent_len_cv"] - 0.55) / 0.25  # burstiness: humans vary more
    score -= 0.6 * f["contraction_rate"] / 1.0  # LLM answers rarely contract
    score -= 0.8 * f["first_person_rate"] / 2.0  # ... or speak in first person
    score -= 0.5 * f["question_exclaim_rate"] / 1.0
    score += 0.5 * (f["long_word_ratio"] - 0.10) / 0.05  # formal vocabulary
    score += 0.4 * (f["repeat_opener_ratio"] - 0.15) / 0.10
    return _sigmoid(score)


def build_ai_detector(settings: Settings) -> AITextDetector:
    """Pick the backend from settings; ``auto`` uses GPT-2 when PyTorch is installed."""
    backend = settings.ai_detector_backend
    if backend == "auto":
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401

            backend = "gpt2"
        except ImportError:
            backend = "lite"
    detector = AITextDetector(backend=backend)
    logger.info("AI-text detector: %s", detector.label)
    return detector
