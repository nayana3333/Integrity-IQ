import json

import pytest

from app.ai_detector import LITE_FEATURE_NAMES, AITextDetector, extract_lite_features

from .samples import CASUAL_HUMAN, LLM_STYLE, PLAIN_ESSAY


@pytest.fixture()
def heuristic_detector(tmp_path):
    return AITextDetector(backend="lite", model_path=tmp_path / "missing.json")


def test_features_cover_every_named_feature():
    features = extract_lite_features(LLM_STYLE)
    assert list(features) == LITE_FEATURE_NAMES
    assert features["stock_phrase_rate"] > extract_lite_features(CASUAL_HUMAN)["stock_phrase_rate"]
    assert extract_lite_features(CASUAL_HUMAN)["contraction_rate"] > 0
    assert all(v == v for v in extract_lite_features("").values())  # no NaNs on empty input


def test_heuristic_ranks_llm_style_above_human_text(heuristic_detector):
    ai, _ = heuristic_detector.predict_proba(LLM_STYLE)
    human, _ = heuristic_detector.predict_proba(CASUAL_HUMAN)
    plain, _ = heuristic_detector.predict_proba(PLAIN_ESSAY)
    assert 0.0 <= human < ai <= 1.0
    assert plain < ai
    assert not heuristic_detector.is_calibrated
    assert heuristic_detector.label == "lite-heuristic"


def test_trained_artifact_is_loaded_and_used(tmp_path):
    # A hand-built model: probability rises with stock-phrase rate, nothing else.
    artifact = {
        "feature_names": LITE_FEATURE_NAMES,
        "mean": [0.0] * len(LITE_FEATURE_NAMES),
        "scale": [1.0] * len(LITE_FEATURE_NAMES),
        "coef": [4.0 if n == "stock_phrase_rate" else 0.0 for n in LITE_FEATURE_NAMES],
        "intercept": -2.0,
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact))
    detector = AITextDetector(backend="lite", model_path=path)

    assert detector.is_calibrated and detector.label == "lite-trained"
    high, _ = detector.predict_proba(LLM_STYLE)
    low, _ = detector.predict_proba(CASUAL_HUMAN)
    assert high > 0.9 > 0.5 > low


def test_artifact_with_wrong_features_is_rejected(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps({"feature_names": ["something_else"], "mean": [0], "scale": [1], "coef": [1], "intercept": 0})
    )
    with pytest.raises(ValueError, match="different features"):
        AITextDetector(backend="lite", model_path=path)
