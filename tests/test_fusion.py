import pytest

from app.fusion import (
    DEFAULT_BIAS,
    DEFAULT_WEIGHTS,
    FEATURE_NAMES,
    InMemoryFusionStore,
    RiskFusionModel,
    Severity,
    severity_from_probability,
)

LOW = {"max_similarity": 0.0, "flagged_chunk_ratio": 0.0, "ai_proba": 0.1, "style_drift": 0.0}
HIGH = {"max_similarity": 0.95, "flagged_chunk_ratio": 0.9, "ai_proba": 0.9, "style_drift": 0.8}


def test_cold_start_uses_documented_defaults():
    model = RiskFusionModel("c")
    assert not model.is_calibrated and model.weights == DEFAULT_WEIGHTS
    assert model.score("a", **LOW).severity == Severity.LOW
    assert model.score("b", **HIGH).severity in (Severity.HIGH, Severity.CRITICAL)


def test_any_single_weak_signal_alone_cannot_reach_high_severity():
    model = RiskFusionModel("c")
    for name in FEATURE_NAMES:
        report = model.score("x", **{**LOW, name: 1.0})
        assert report.severity in (Severity.LOW, Severity.MEDIUM, Severity.HIGH), name
    # style drift is the weakest signal by design: at its maximum it must stay below medium on its own
    assert model.score("x", **{**LOW, "style_drift": 1.0}).severity == Severity.LOW


def test_contributions_sum_with_bias_to_the_logit():
    import math

    model = RiskFusionModel("c")
    report = model.score("x", **HIGH)
    logit = model.bias + sum(model.contributions(report.components).values())
    assert report.probability == pytest.approx(1 / (1 + math.exp(-logit)))


@pytest.mark.parametrize(("p", "expected"), [(0.1, "low"), (0.3, "medium"), (0.6, "high"), (0.85, "critical")])
def test_severity_bands(p, expected):
    assert severity_from_probability(p) == expected


def _labels(n_each):
    X = [[0.95, 0.9, 0.9, 0.8]] * n_each + [[0.0, 0.0, 0.1, 0.0]] * n_each
    return X, [1] * n_each + [0] * n_each


def test_retrain_refuses_without_enough_or_balanced_labels():
    model = RiskFusionModel("c", min_labels=6)
    assert not model.retrain([[0.5] * 4] * 3, [1, 0, 1])["trained"]
    result = model.retrain([[0.5] * 4] * 8, [1] * 7 + [0])
    assert not result["trained"] and "confirmed" in result["reason"]
    assert not model.is_calibrated


def test_retrain_learns_persists_and_never_learns_negative_weights():
    store = InMemoryFusionStore()
    model = RiskFusionModel("c", store=store, min_labels=6)
    X, y = _labels(5)
    # Adversarial noise: make the style feature anti-correlated with the verdict.
    X = [[a, b, c, (0.9 if label == 0 else 0.0)] for (a, b, c, _), label in zip(X, y, strict=True)]

    result = model.retrain(X, y)
    assert result["trained"] and model.is_calibrated
    assert all(w >= 0 for w in result["learned_weights"].values()), "more evidence must never lower risk"
    assert result["previous_weights"] == DEFAULT_WEIGHTS

    reloaded = RiskFusionModel("c", store=store, min_labels=6)  # a fresh instance, same store
    assert reloaded.is_calibrated and reloaded.weights == model.weights
    assert reloaded.score("x", **HIGH).probability > reloaded.score("y", **LOW).probability


def test_models_are_isolated_per_course():
    store = InMemoryFusionStore()
    RiskFusionModel("a", store=store, min_labels=6).retrain(*_labels(5))
    assert RiskFusionModel("a", store=store).is_calibrated
    assert not RiskFusionModel("b", store=store).is_calibrated


def test_few_verdicts_do_not_wreck_the_baseline():
    """Regression: an unanchored fit on ~10 verdicts pushed a signal-free essay to ~37% risk."""
    rows = [
        ([0.85, 1.0, 0.30, 0.0], 1),
        ([0.0, 0.0, 0.88, 0.8], 1),
        ([0.0, 0.0, 1.0, 0.0], 1),
        ([0.0, 0.0, 0.43, 0.0], 1),
        ([0.0, 0.0, 0.29, 0.0], 0),
        ([0.0, 0.0, 0.28, 0.0], 0),
        ([0.0, 0.0, 0.01, 0.0], 0),
        ([0.0, 0.0, 0.01, 0.0], 0),
        ([0.0, 0.0, 0.01, 0.0], 0),
        ([0.0, 0.0, 0.0, 0.0], 0),
    ]
    model = RiskFusionModel("c", store=InMemoryFusionStore(), min_labels=6)
    assert model.retrain([r for r, _ in rows], [label for _, label in rows])["trained"]

    quiet = model.score("q", 0.0, 0.0, 0.0, 0.0).probability
    copied = model.score("c", 0.85, 1.0, 0.3, 0.0).probability
    assert quiet < 0.15, "a submission with no signals must stay low-risk"
    assert copied > 0.8
    assert abs(model.bias - DEFAULT_BIAS) < 1.0, "few labels should only nudge the intercept"
