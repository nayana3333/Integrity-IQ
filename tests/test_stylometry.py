import math

from app.stylometry import StyleProfile, expected_same_author_drift, extract_style_vector
from app.stylometry.readability import count_syllables, flesch_reading_ease

from .samples import CASUAL_HUMAN, FORMAL_ESSAY, PLAIN_ESSAY


def test_syllable_counter_handles_common_shapes():
    assert [count_syllables(w) for w in ("cat", "make", "table", "agree", "beautiful")] == [1, 1, 2, 2, 3]


def test_readability_is_higher_for_simpler_text():
    simple = flesch_reading_ease(2, "the cat sat on the mat it was happy".split())
    dense = flesch_reading_ease(1, "institutional capacity necessitates comprehensive reconsideration".split())
    assert simple > 60 > dense


def test_feature_vector_is_complete_and_finite():
    vector = extract_style_vector(PLAIN_ESSAY)
    assert len(vector) == 85
    assert all(math.isfinite(v) for v in vector.values())
    assert extract_style_vector("")["avg_sentence_len"] == 0.0  # degenerate input must not raise


def test_welford_online_update_matches_batch_statistics():
    texts = [PLAIN_ESSAY, CASUAL_HUMAN, FORMAL_ESSAY, PLAIN_ESSAY + " " + CASUAL_HUMAN]
    profile = StyleProfile("s")
    for text in texts:
        profile.update(text)
    feature = "avg_word_len"
    values = [extract_style_vector(t)[feature] for t in texts]
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    assert math.isclose(profile.mean[feature], mean, rel_tol=1e-9)
    assert math.isclose(profile.variance[feature], variance, rel_tol=1e-9)


def test_profile_roundtrips_through_dict():
    profile = StyleProfile("s")
    profile.update(PLAIN_ESSAY)
    clone = StyleProfile.from_dict(profile.to_dict())
    assert clone.n_samples == 1 and clone.mean == profile.mean


def test_drift_confidence_grows_with_baseline_size():
    profile = StyleProfile("s")
    assert profile.score(PLAIN_ESSAY).confidence == 0.0
    for _ in range(3):
        profile.update(PLAIN_ESSAY)
    assert profile.score(PLAIN_ESSAY).confidence == 1.0


def test_different_writer_scores_more_drift_than_same_writer():
    profile = StyleProfile("s")
    for text in (PLAIN_ESSAY, CASUAL_HUMAN, PLAIN_ESSAY + " Also I like trees."):
        profile.update(text)
    same = profile.score(PLAIN_ESSAY + " I also think buses are good.")
    different = profile.score(FORMAL_ESSAY)
    assert different.drift_score > same.drift_score


def test_std_floor_prevents_sigma_spikes_from_identical_baselines():
    # Three identical baseline essays => zero sample variance everywhere. Without a
    # floor, any ordinary difference becomes an absurd z-score.
    profile = StyleProfile("s")
    for _ in range(3):
        profile.update(PLAIN_ESSAY)
    result = profile.score(PLAIN_ESSAY + " Also, I really like trees; they are nice, and green, and calm.")
    assert max(abs(z) for _, z in result.top_contributors) < 15


def test_evidence_is_bounded_and_discounted_by_weak_baselines():
    profile = StyleProfile("s")
    long_formal = " ".join([FORMAL_ESSAY] * 3)
    assert profile.score(long_formal).evidence() == 0.0  # no baseline => no evidence
    for _ in range(3):
        profile.update(" ".join([PLAIN_ESSAY] * 3))
    assert 0.0 < profile.score(long_formal).evidence() <= 1.0
    assert profile.score(FORMAL_ESSAY[:100]).evidence() == 0.0  # too short to judge


def test_expected_drift_decreases_with_length():
    assert expected_same_author_drift(100) > expected_same_author_drift(700)
