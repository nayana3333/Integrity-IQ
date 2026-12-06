import numpy as np
import pytest

from app.embeddings import InMemoryChunkRepository, LexicalEmbedder, VectorStore, anchored_similarity
from app.ingestion.parser import chunk_text

from .samples import LIGHT_EDIT, ORIGINAL, SAME_TOPIC_INDEPENDENT, UNRELATED


@pytest.fixture()
def embedder():
    return LexicalEmbedder()


def test_vectors_are_unit_length_and_deterministic(embedder):
    first = embedder.encode([ORIGINAL, UNRELATED])
    second = embedder.encode([ORIGINAL, UNRELATED])
    assert first.shape == (2, embedder.dim)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(first, second)  # stable hashing: vectors survive a process restart


def test_empty_text_does_not_produce_nan(embedder):
    assert not np.isnan(embedder.encode([""])).any()


def test_similarity_ordering(embedder):
    original, edit, same_topic, unrelated = embedder.encode([ORIGINAL, LIGHT_EDIT, SAME_TOPIC_INDEPENDENT, UNRELATED])
    threshold = embedder.match_threshold
    assert original @ edit > 0.7
    assert original @ edit > original @ same_topic
    assert original @ same_topic < threshold, "independent essays on one topic must not be flagged as copies"
    assert original @ unrelated < 0.05


def _store(embedder):
    return VectorStore(embedder, InMemoryChunkRepository())


def test_store_flags_copy_but_not_unrelated_or_same_topic(embedder):
    store = _store(embedder)
    store.add_submission("c1", "sub-original", "alice", chunk_text(ORIGINAL, 2, 0))

    copied = store.find_similar(chunk_text(LIGHT_EDIT, 2, 0), "c1", "sub-new", exclude_student_id="bob")
    assert copied, "a lightly reworded copy must be found"
    assert copied[0][0].matched_student_id == "alice"

    for text in (UNRELATED, SAME_TOPIC_INDEPENDENT):
        assert not store.find_similar(chunk_text(text, 2, 0), "c1", "sub-new", exclude_student_id="bob")


def test_store_ignores_own_earlier_work_and_other_courses(embedder):
    store = _store(embedder)
    store.add_submission("c1", "sub-1", "alice", chunk_text(ORIGINAL, 2, 0))
    chunks = chunk_text(LIGHT_EDIT, 2, 0)

    assert not store.find_similar(chunks, "c1", "sub-2", exclude_student_id="alice")
    assert not store.find_similar(chunks, "other-course", "sub-2", exclude_student_id="bob")
    assert store.find_similar(chunks, "c1", "sub-2")  # without the student filter it would match


def test_re_adding_a_submission_replaces_its_chunks(embedder):
    store = _store(embedder)
    store.add_submission("c1", "sub-1", "alice", chunk_text(ORIGINAL, 2, 0))
    store.add_submission("c1", "sub-1", "alice", chunk_text(UNRELATED, 2, 0))  # re-analysis
    assert not store.find_similar(chunk_text(LIGHT_EDIT, 2, 0), "c1", "sub-2")


def test_anchored_similarity_maps_threshold_to_point_eight():
    assert anchored_similarity(0.40, 0.40) == pytest.approx(0.8)
    assert anchored_similarity(1.00, 0.40) == pytest.approx(1.0)
    assert anchored_similarity(0.39, 0.40) == 0.0
    assert anchored_similarity(0.90, 0.80) == pytest.approx(0.9)  # neural backends: identity-ish
