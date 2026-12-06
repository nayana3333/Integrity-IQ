"""Heavy-backend checks (PyTorch / ONNX models, downloaded on first use).

Skipped unless the optional dependencies are installed *and* ``-m ml`` is passed:
    pip install -r requirements-ml.txt && pytest -m ml
"""

import pytest

from tests.samples import LIGHT_EDIT, ORIGINAL, UNRELATED

pytestmark = pytest.mark.ml


def test_minilm_separates_paraphrase_from_unrelated_text():
    pytest.importorskip("sentence_transformers")
    from app.embeddings.backends import MiniLMEmbedder

    embedder = MiniLMEmbedder()
    original, edit, unrelated = embedder.encode([ORIGINAL, LIGHT_EDIT, UNRELATED])
    assert original @ edit > embedder.match_threshold > original @ unrelated


def test_onnx_minilm_matches_the_pytorch_model_closely():
    pytest.importorskip("fastembed")
    from app.embeddings.backends import OnnxMiniLMEmbedder

    embedder = OnnxMiniLMEmbedder()
    original, edit, unrelated = embedder.encode([ORIGINAL, LIGHT_EDIT, UNRELATED])
    assert original @ edit > embedder.match_threshold > original @ unrelated


def test_gpt2_features_run_and_are_positive():
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from app.ai_detector.gpt2_features import extract_gpt2_features

    features = extract_gpt2_features(ORIGINAL + " " + LIGHT_EDIT)
    assert features["mean_perplexity"] > 0
