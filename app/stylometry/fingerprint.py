"""Per-student writing-style fingerprints with online (streaming) updates.

We keep a running mean/variance per feature per student using Welford's
algorithm instead of storing every past essay - this keeps the profile
O(1) in space regardless of submission history length, and lets us update
it incrementally as new (confirmed-original) submissions come in.

Drift is scored as a diagonal Mahalanobis distance (root-mean-square of
per-feature z-scores). A full-covariance Mahalanobis distance would be more
precise, but needs far more samples than a single course ever produces
(80+ features vs. a handful of essays per student) - the diagonal
approximation is the standard practical compromise for small-sample
stylometry and is explicit about that tradeoff rather than hiding it.

Small-sample safeguard: with only 3 baseline essays, a feature's sample
variance can be near zero by pure chance, which turns an ordinary
fluctuation into a z-score of 30+ and drowns the signal. Each feature's
standard deviation is therefore floored at a fraction of its own mean (a
writer's habits don't vary by less than ~25% from piece to piece) and at a
small absolute amount (so a word the writer has simply never used yet can't
produce a 30-sigma spike). Measured on real literary text this lifts
same-vs-different-author ROC-AUC from 0.63 to 0.90 (700-word texts) - see
``eval/scripts/eval_style_variance_floor.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .features import _WORD_RE, FEATURE_NAMES, extract_style_vector

RELATIVE_STD_FLOOR = 0.25
ABSOLUTE_STD_FLOOR = 0.5


def expected_same_author_drift(n_words: int) -> float:
    """Typical drift of an ordinary same-author text of this length.

    Short texts are noisy, so even a genuine essay sits further from its
    author's baseline. Measured on real prose the median same-author drift is
    ~1.23 at 100 words, ~1.04 at 200, ~0.89 at 350 and ~0.72 at 700
    (``eval/scripts/eval_style_variance_floor.py --sweep``); ``0.45 + 8/sqrt(n)``
    tracks those points, so a score can be judged *relative to what is normal
    for its length* instead of against one fixed cut-off.
    """
    return 0.45 + 8.0 / math.sqrt(max(n_words, 50))


@dataclass
class StyleProfile:
    student_id: str
    n_samples: int = 0
    mean: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FEATURE_NAMES, 0.0))
    m2: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FEATURE_NAMES, 0.0))

    @property
    def variance(self) -> dict[str, float]:
        if self.n_samples < 2:
            return dict.fromkeys(FEATURE_NAMES, 0.0)
        return {f: self.m2[f] / (self.n_samples - 1) for f in FEATURE_NAMES}

    def update(self, text: str) -> dict[str, float]:
        """Welford's online mean/variance update. Returns the extracted vector."""
        vec = extract_style_vector(text)
        self.n_samples += 1
        for f in FEATURE_NAMES:
            x = vec[f]
            delta = x - self.mean[f]
            self.mean[f] += delta / self.n_samples
            delta2 = x - self.mean[f]
            self.m2[f] += delta * delta2
        return vec

    def score(
        self,
        text: str,
        min_samples_for_confidence: int = 3,
        relative_std_floor: float = RELATIVE_STD_FLOOR,
        absolute_std_floor: float = ABSOLUTE_STD_FLOOR,
    ) -> DriftResult:
        vec = extract_style_vector(text)
        variance = self.variance
        z_scores: dict[str, float] = {}
        for f in FEATURE_NAMES:
            std = max(math.sqrt(variance[f]), relative_std_floor * abs(self.mean[f]), absolute_std_floor)
            z_scores[f] = (vec[f] - self.mean[f]) / std

        # Diagonal Mahalanobis-style distance, normalized by sqrt(n_features)
        # so the score sits in a roughly comparable range regardless of how
        # many features we're tracking.
        raw = math.sqrt(sum(z * z for z in z_scores.values()) / len(FEATURE_NAMES))

        top_contributors = sorted(z_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]

        confidence = min(1.0, self.n_samples / min_samples_for_confidence)

        return DriftResult(
            student_id=self.student_id,
            drift_score=raw,
            confidence=confidence,
            n_baseline_samples=self.n_samples,
            top_contributors=top_contributors,
            n_words=len(_WORD_RE.findall(text)),
        )

    def to_dict(self) -> dict:
        return {
            "student_id": self.student_id,
            "n_samples": self.n_samples,
            "mean": self.mean,
            "m2": self.m2,
        }

    @classmethod
    def from_dict(cls, data: dict) -> StyleProfile:
        profile = cls(student_id=data["student_id"], n_samples=data["n_samples"])
        profile.mean = data["mean"]
        profile.m2 = data["m2"]
        return profile


@dataclass
class DriftResult:
    student_id: str
    drift_score: float
    confidence: float  # 0-1, low when the baseline has too few samples to trust
    n_baseline_samples: int
    top_contributors: list[tuple[str, float]]
    n_words: int = 0

    @property
    def is_reliable(self) -> bool:
        return self.confidence >= 1.0 and self.length_reliability >= 0.5

    @property
    def length_reliability(self) -> float:
        """0 below ~50 words, 1 from ~350 words: authorship statistics need volume."""
        return min(max((self.n_words - 50) / 300.0, 0.0), 1.0)

    @property
    def normalized_drift(self) -> float:
        """Drift relative to what is normal for a same-author text of this length (1.0 = typical)."""
        return self.drift_score / expected_same_author_drift(self.n_words)

    def evidence(self) -> float:
        """Bounded 0..1 evidence of "this is not the usual author", for the fusion model.

        Zero until the text is clearly more distant than a same-author text of
        its length typically is (ratio 1.25 - the 90th percentile of genuine
        same-author texts), saturating at 2.0x; then discounted by baseline
        size and text length so a weak basis can only whisper.
        """
        excess = min(max((self.normalized_drift - 1.25) / 0.75, 0.0), 1.0)
        return excess * self.confidence * self.length_reliability

    def explain(self) -> str:
        if self.n_baseline_samples == 0:
            return "no earlier submissions are on file for this student, so there is no writing baseline yet."
        if self.confidence < 1.0:
            return (
                f"only {self.n_baseline_samples} earlier submission(s) on file for this student - "
                f"the style comparison is informational only until there are at least 3."
            )
        if self.length_reliability < 0.5:
            return "this submission is too short for a reliable writing-style comparison."
        parts = []
        for name, z in self.top_contributors[:3]:
            label = f'use of "{name[3:]}"' if name.startswith("fw_") else name.replace("_", " ")
            direction = "higher" if z > 0 else "lower"
            parts.append(f"{label} ({direction} than usual, z={z:+.1f})")
        verdict = (
            "noticeably different from"
            if self.evidence() > 0.5
            else "within the normal range of"
            if self.normalized_drift < 1.25
            else "somewhat different from"
        )
        return (
            f"writing style is {verdict} this student's own baseline "
            f"(drift {self.normalized_drift:.1f}x typical); largest deviations: " + "; ".join(parts) + "."
        )
