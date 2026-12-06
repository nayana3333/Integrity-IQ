"""Fuses the three independent detection signals into one calibrated,
per-submission risk score - and *learns* how to weight them per course from
instructor feedback instead of using fixed hand-tuned weights forever.

Why fusion instead of three separate flags: each signal alone is weak.
Semantic similarity alone flags legitimate common phrasing shared by a whole
class. Perplexity alone is fooled by a student who writes plainly. Style
drift alone is noisy for students with only one or two prior submissions.
Combined, and calibrated against real instructor verdicts, they are far more
reliable than any one of them - the same "ensemble of weak, cheap signals
beats one strong, expensive one" idea used in production fraud detection.

Cold start: a brand-new course has no feedback, so the model uses a fixed,
documented default weighting until at least ``MIN_LABELS_TO_TRAIN``
instructor verdicts exist, at which point ``retrain()`` fits a logistic
regression (numpy only - no scikit-learn at runtime) and stores the learned weights (plain numbers, via a
``FusionStore`` - no pickled model objects, so they live safely in the
database and survive restarts).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

FEATURE_NAMES = ["max_similarity", "flagged_chunk_ratio", "ai_proba", "style_drift"]

# Fixed default weights (sigmoid(w . x + b)), hand-set from the relative
# reliability of each signal for a cold-start course. Deliberately
# conservative - biased toward *not* over-flagging - because a false
# accusation is a worse failure than a missed detection.
DEFAULT_WEIGHTS: dict[str, float] = {
    "max_similarity": 3.2,
    "flagged_chunk_ratio": 1.8,
    "ai_proba": 2.4,
    "style_drift": 1.0,
}
DEFAULT_BIAS = -2.6

MIN_LABELS_TO_TRAIN = 25
MIN_PER_CLASS = 3


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class RiskReport:
    submission_id: str
    probability: float
    severity: Severity
    components: dict[str, float]
    is_calibrated: bool  # True once a per-course learned model is in use


@dataclass
class LearnedWeights:
    weights: dict[str, float]
    bias: float
    n_samples: int


class FusionStore(Protocol):
    def load(self, course_id: str) -> LearnedWeights | None: ...
    def save(self, course_id: str, learned: LearnedWeights) -> None: ...


class InMemoryFusionStore:
    def __init__(self) -> None:
        self._data: dict[str, LearnedWeights] = {}

    def load(self, course_id: str) -> LearnedWeights | None:
        return self._data.get(course_id)

    def save(self, course_id: str, learned: LearnedWeights) -> None:
        self._data[course_id] = learned


def severity_from_probability(p: float) -> Severity:
    if p >= 0.85:
        return Severity.CRITICAL
    if p >= 0.6:
        return Severity.HIGH
    if p >= 0.3:
        return Severity.MEDIUM
    return Severity.LOW


def _sigmoid(z: float) -> float:
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


PRIOR_STRENGTH = 0.25  # pull towards the defaults, in units of "pseudo-observations" per parameter


def fit_map_logistic(
    X: np.ndarray,
    y: np.ndarray,
    prior: np.ndarray,
    strength: float = PRIOR_STRENGTH,
    *,
    iterations: int = 5000,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """MAP logistic regression with a Gaussian prior centred on ``prior``.

    ``prior`` is ``[w_1..w_k, bias]``; the last column of the design matrix is the intercept.
    Weights are constrained to be >= 0 (more evidence must never lower the risk) by projected
    gradient descent with backtracking - a handful of parameters, so this is instant, convex,
    and needs no scikit-learn/scipy at runtime.

    Why a prior on the defaults rather than plain (or L2-to-zero) regression: a course starts
    with tens of verdicts, mostly on submissions that were *already flagged*, so the labelled
    data over-represents suspicious work. Shrinking towards the documented defaults keeps a
    handful of verdicts from wrecking the calibration, while the data still wins as it grows.
    """
    design = np.hstack([X, np.ones((len(X), 1))])
    lower = np.append(np.zeros(X.shape[1]), -np.inf)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        z = design @ theta
        loss = float(np.sum(np.logaddexp(0.0, z) - y * z)) + 0.5 * strength * float(np.sum((theta - prior) ** 2))
        probability = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        gradient = design.T @ (probability - y) + strength * (theta - prior)
        return loss, gradient

    theta = np.maximum(prior.astype(float), lower)
    value, gradient = objective(theta)
    step = 1.0
    for _ in range(iterations):
        while True:
            candidate = np.maximum(theta - step * gradient, lower)
            candidate_value, candidate_gradient = objective(candidate)
            if candidate_value <= value - 1e-4 * float(gradient @ (theta - candidate)) or step < 1e-12:
                break
            step *= 0.5
        moved = float(np.linalg.norm(candidate - theta))
        theta, value, gradient = candidate, candidate_value, candidate_gradient
        step = min(step * 2.0, 1.0)
        if moved < tolerance:
            break
    return theta


class RiskFusionModel:
    """One instance per course; state lives in the injected ``FusionStore``."""

    def __init__(
        self,
        course_id: str,
        store: FusionStore | None = None,
        min_labels: int = MIN_LABELS_TO_TRAIN,
    ):
        self.course_id = course_id
        self._store: FusionStore = store or InMemoryFusionStore()
        self.min_labels = min_labels
        self._learned = self._store.load(course_id)

    @property
    def is_calibrated(self) -> bool:
        return self._learned is not None

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._learned.weights) if self._learned else dict(DEFAULT_WEIGHTS)

    @property
    def bias(self) -> float:
        return self._learned.bias if self._learned else DEFAULT_BIAS

    @property
    def n_training_samples(self) -> int:
        return self._learned.n_samples if self._learned else 0

    def score(
        self,
        submission_id: str,
        max_similarity: float,
        flagged_chunk_ratio: float,
        ai_proba: float,
        style_drift: float,
    ) -> RiskReport:
        components = {
            "max_similarity": max_similarity,
            "flagged_chunk_ratio": flagged_chunk_ratio,
            "ai_proba": ai_proba,
            "style_drift": style_drift,
        }
        weights = self.weights
        z = self.bias + sum(weights[name] * components[name] for name in FEATURE_NAMES)
        probability = _sigmoid(z)
        return RiskReport(
            submission_id=submission_id,
            probability=probability,
            severity=severity_from_probability(probability),
            components=components,
            is_calibrated=self.is_calibrated,
        )

    def contributions(self, components: dict[str, float]) -> dict[str, float]:
        """Each signal's additive contribution (weight x value) to the log-odds -
        what the dashboard shows as "why this score"."""
        weights = self.weights
        return {name: weights[name] * components.get(name, 0.0) for name in FEATURE_NAMES}

    def retrain(self, X: list[list[float]], y: list[int]) -> dict:
        """Fit this course's weights from instructor verdicts.

        ``X`` rows are ``[max_similarity, flagged_chunk_ratio, ai_proba,
        style_drift]``; ``y`` is 1 for a confirmed flag, 0 for a false positive.
        """
        n_pos, n_neg = sum(y), len(y) - sum(y)
        if len(y) < self.min_labels:
            return {"trained": False, "reason": f"Need {self.min_labels} labeled verdicts, have {len(y)}."}
        if min(n_pos, n_neg) < MIN_PER_CLASS:
            return {
                "trained": False,
                "reason": f"Need at least {MIN_PER_CLASS} confirmed and {MIN_PER_CLASS} "
                f"false-positive verdicts (have {n_pos} and {n_neg}).",
            }

        previous = self.weights
        prior = np.array([DEFAULT_WEIGHTS[name] for name in FEATURE_NAMES] + [DEFAULT_BIAS], dtype=float)
        theta = fit_map_logistic(np.asarray(X, dtype=float), np.asarray(y, dtype=float), prior)
        learned = {name: float(value) for name, value in zip(FEATURE_NAMES, theta[:-1], strict=True)}
        self._learned = LearnedWeights(weights=learned, bias=float(theta[-1]), n_samples=len(y))
        self._store.save(self.course_id, self._learned)

        return {
            "trained": True,
            "n_samples": len(y),
            "n_confirmed": n_pos,
            "n_false_positive": n_neg,
            "learned_weights": learned,
            "previous_weights": previous,
        }
