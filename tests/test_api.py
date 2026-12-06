import io

import pytest
from docx import Document

from app.db import SessionLocal
from app.db.models import ChunkEmbedding, StyleProfileRecord

from .samples import CASUAL_HUMAN, FORMAL_ESSAY, LIGHT_EDIT, ORIGINAL, PLAIN_ESSAY

LONG_PLAIN = " ".join([PLAIN_ESSAY] * 2)


def _add_student(client, auth, course_id, ext="S1", name="Student"):
    response = client.post(f"/courses/{course_id}/students", json={"external_id": ext, "name": name}, headers=auth)
    assert response.status_code == 201, response.text
    return response.json()


def _submit_text(client, auth, course_id, student_id, text, title="HW"):
    return client.post(
        f"/courses/{course_id}/students/{student_id}/submissions/text",
        json={"text": text, "assignment_title": title},
        headers=auth,
    )


# --- system & auth -----------------------------------------------------------
def test_health_and_system_status(client):
    assert client.get("/health").json() == {"status": "ok"}
    status = client.get("/system/status").json()
    assert status["embedder"] == "lexical" and status["ai_detector"] == "lite-heuristic"
    assert status["report_engine"] == "template" and status["ai_calibrated"] is False


def test_register_login_me_and_validation(client):
    body = {"email": "Ada@Example.com", "password": "analytical-engine", "name": "Ada"}
    assert client.post("/auth/register", json=body).status_code == 201
    assert (
        client.post("/auth/register", json={**body, "email": "ada@example.com"}).status_code == 409
    )  # case-insensitive
    assert (
        client.post("/auth/register", json={**body, "email": "b@example.com", "password": "short"}).status_code == 422
    )
    assert client.post("/auth/register", json={**body, "email": "not-an-email"}).status_code == 422

    assert (
        client.post("/auth/login", data={"username": "ada@example.com", "password": "wrong-password"}).status_code
        == 401
    )
    token = client.post("/auth/login", data={"username": "ADA@example.com", "password": "analytical-engine"}).json()[
        "access_token"
    ]
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).json()["email"] == "ada@example.com"


@pytest.mark.parametrize("path", ["/courses", "/auth/me", "/submissions/x", "/demo/course"])
def test_protected_routes_reject_anonymous_and_garbage_tokens(client, path):
    method = client.post if path == "/demo/course" else client.get
    assert method(path).status_code == 401
    assert method(path, headers={"Authorization": "Bearer not.a.jwt"}).status_code == 401


# --- courses & students -------------------------------------------------------
def test_course_and_student_crud_with_conflicts_and_isolation(client, auth):
    course = client.post("/courses", json={"code": "CS1", "name": "Intro"}, headers=auth).json()
    assert client.post("/courses", json={"code": "CS1", "name": "Dup"}, headers=auth).status_code == 409
    _add_student(client, auth, course["id"], "R1", "Asha")
    assert (
        client.post(
            f"/courses/{course['id']}/students", json={"external_id": "R1", "name": "Other"}, headers=auth
        ).status_code
        == 409
    )
    assert [s["name"] for s in client.get(f"/courses/{course['id']}/students", headers=auth).json()] == ["Asha"]

    # A second instructor cannot see or touch the first one's data - and gets 404, not 403.
    other = client.post("/auth/register", json={"email": "other@x.com", "password": "password-123", "name": "O"})
    assert other.status_code == 201
    token = client.post("/auth/login", data={"username": "other@x.com", "password": "password-123"}).json()[
        "access_token"
    ]
    intruder = {"Authorization": f"Bearer {token}"}
    assert client.get("/courses", headers=intruder).json() == []
    for url in (
        f"/courses/{course['id']}/students",
        f"/courses/{course['id']}/summary",
        f"/courses/{course['id']}/submissions",
    ):
        assert client.get(url, headers=intruder).status_code == 404
    assert client.delete(f"/courses/{course['id']}", headers=intruder).status_code == 404

    assert client.delete(f"/courses/{course['id']}", headers=auth).status_code == 204
    assert client.get(f"/courses/{course['id']}/students", headers=auth).status_code == 404


# --- submissions -----------------------------------------------------------------
def test_text_submission_end_to_end(client, auth, course, student):
    response = _submit_text(client, auth, course["id"], student["id"], ORIGINAL * 2, "Photosynthesis")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "processed" and body["assignment_title"] == "Photosynthesis"
    assert body["student_name"] == "Test Student" and body["word_count"] > 40
    assert 0 <= body["risk_probability"] <= 1 and body["severity"] in ("low", "medium", "high", "critical")
    assert set(body["components"]) == {"max_similarity", "flagged_chunk_ratio", "ai_proba", "style_drift"}
    assert body["analysis_meta"]["embedder"] == "lexical" and body["explanation"]
    assert set(body["contributions"]) == set(body["components"])
    assert client.get(f"/submissions/{body['id']}", headers=auth).json()["id"] == body["id"]


def test_file_uploads_pdf_free_formats(client, auth, course, student):
    url = f"/courses/{course['id']}/students/{student['id']}/submissions"
    txt = client.post(url, files={"file": ("essay.txt", LONG_PLAIN.encode(), "text/plain")}, headers=auth)
    assert txt.status_code == 201 and txt.json()["filename"] == "essay.txt"

    buffer = io.BytesIO()
    document = Document()
    document.add_paragraph(LONG_PLAIN)
    document.save(buffer)
    docx = client.post(
        url, files={"file": ("essay.docx", buffer.getvalue())}, params={"assignment_title": "Doc"}, headers=auth
    )
    assert docx.status_code == 201 and docx.json()["assignment_title"] == "Doc"


def test_upload_validation_errors(client, auth, course, student):
    url = f"/courses/{course['id']}/students/{student['id']}/submissions"
    assert client.post(url, files={"file": ("virus.exe", b"x" * 100)}, headers=auth).status_code == 400
    assert client.post(url, files={"file": ("short.txt", b"far too short")}, headers=auth).status_code == 422
    assert (
        client.post(url, files={"file": ("big.txt", b"a " * 700_000)}, headers=auth).status_code == 413
    )  # limit is 1 MB in tests
    assert (
        client.post(url.replace(student["id"], "nope"), files={"file": ("a.txt", b"x")}, headers=auth).status_code
        == 404
    )
    assert _submit_text(client, auth, course["id"], student["id"], "   ").status_code == 422


def test_copying_a_classmate_is_flagged_with_names_and_sorted_first(client, auth, course):
    alice = _add_student(client, auth, course["id"], "A", "Alice")
    bob = _add_student(client, auth, course["id"], "B", "Bob")
    carol = _add_student(client, auth, course["id"], "C", "Carol")
    _submit_text(client, auth, course["id"], alice["id"], ORIGINAL * 2)
    copied = _submit_text(client, auth, course["id"], bob["id"], LIGHT_EDIT * 2).json()
    _submit_text(client, auth, course["id"], carol["id"], CASUAL_HUMAN)

    assert copied["similarity_flags"], "reworded copy should be flagged"
    assert copied["similarity_flags"][0]["matched_student_name"] == "Alice"
    assert "Alice" in copied["explanation"]

    listing = client.get(f"/courses/{course['id']}/submissions", headers=auth).json()
    assert listing[0]["id"] == copied["id"], "highest risk first"
    risks = [s["risk_probability"] for s in listing]
    assert risks == sorted(risks, reverse=True)
    assert "explanation" not in listing[0]  # list view stays light


def test_students_are_not_flagged_for_reusing_their_own_text(client, auth, course, student):
    _submit_text(client, auth, course["id"], student["id"], ORIGINAL * 2, "A1")
    again = _submit_text(client, auth, course["id"], student["id"], ORIGINAL * 2, "A2").json()
    assert again["similarity_flags"] == []


def test_failed_analysis_is_rolled_back_and_recorded(client, auth, course, student, monkeypatch):
    from app.services import analysis

    def boom(*_, **__):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(analysis, "run_integrity_check", boom)
    response = _submit_text(client, auth, course["id"], student["id"], LONG_PLAIN)
    assert response.status_code == 500 and "model exploded" not in response.text  # no internals leaked

    listing = client.get(f"/courses/{course['id']}/submissions", headers=auth).json()
    assert [s["status"] for s in listing] == ["error"]
    with SessionLocal() as db:  # nothing half-written: no index rows, no style baseline
        assert db.query(ChunkEmbedding).filter_by(course_id=course["id"]).count() == 0
        assert db.query(StyleProfileRecord).filter_by(student_id=student["id"]).count() == 0


# --- feedback, baselines, retraining ------------------------------------------------
def _baseline_samples(db, student_id):
    record = db.query(StyleProfileRecord).filter_by(student_id=student_id).one_or_none()
    return record.n_samples if record else 0


def test_confirmed_misconduct_is_removed_from_the_style_baseline(client, auth, course, student):
    ids = [
        _submit_text(client, auth, course["id"], student["id"], t).json()["id"]
        for t in (LONG_PLAIN, CASUAL_HUMAN * 2, FORMAL_ESSAY * 2)
    ]
    with SessionLocal() as db:
        assert _baseline_samples(db, student["id"]) == 3

    assert (
        client.post(f"/submissions/{ids[2]}/feedback", json={"verdict": "confirmed"}, headers=auth).status_code == 201
    )
    with SessionLocal() as db:
        assert _baseline_samples(db, student["id"]) == 2, "a confirmed ghostwritten essay must leave the baseline"

    client.post(
        f"/submissions/{ids[2]}/feedback", json={"verdict": "false_positive", "notes": "she wrote it"}, headers=auth
    )
    with SessionLocal() as db:
        assert _baseline_samples(db, student["id"]) == 3, "changing the verdict puts it back"

    assert client.delete(f"/submissions/{ids[0]}", headers=auth).status_code == 204
    with SessionLocal() as db:
        assert _baseline_samples(db, student["id"]) == 2
        assert db.query(ChunkEmbedding).filter_by(submission_id=ids[0]).count() == 0


def test_feedback_validation_and_ownership(client, auth, course, student):
    sub = _submit_text(client, auth, course["id"], student["id"], LONG_PLAIN).json()
    url = f"/submissions/{sub['id']}/feedback"
    assert client.post(url, json={"verdict": "guilty"}, headers=auth).status_code == 422
    assert client.post(url, json={"verdict": "confirmed", "notes": "x" * 3000}, headers=auth).status_code == 422
    assert client.post(url, json={"verdict": "confirmed", "notes": " copied "}, headers=auth).status_code == 201

    detail = client.get(f"/submissions/{sub['id']}", headers=auth).json()
    assert detail["verdict"] == "confirmed" and detail["verdict_notes"] == "copied"
    assert client.delete(url, headers=auth).status_code == 204
    assert client.get(f"/submissions/{sub['id']}", headers=auth).json()["verdict"] is None


def test_demo_course_then_adaptive_retraining(client, auth):
    demo = client.post("/demo/course", headers=auth)
    assert demo.status_code == 201
    cid = demo.json()["id"]
    assert client.post("/demo/course", headers=auth).status_code == 409

    summary = client.get(f"/courses/{cid}/summary", headers=auth).json()
    assert summary["n_students"] == 4 and summary["n_submissions"] == 9 and not summary["risk_model_calibrated"]

    listing = client.get(f"/courses/{cid}/submissions", headers=auth).json()
    top = client.get(f"/submissions/{listing[0]['id']}", headers=auth).json()
    assert top["student_name"] == "Diya Nair" and top["severity"] == "critical"
    assert top["similarity_flags"][0]["matched_student_name"] == "Aarav Mehta"

    status = client.get(f"/courses/{cid}/model", headers=auth).json()
    assert not status["calibrated"] and status["labels_needed"] == 6 and status["n_labeled"] == 0
    early = client.post(f"/courses/{cid}/retrain", headers=auth).json()
    assert early["trained"] is False and "Need 6" in early["reason"]

    flagged = {s["id"] for s in listing if s["risk_probability"] >= 0.4}
    assert len(flagged) >= 3
    for sub in listing:  # an instructor reviews everything: the risky ones are genuine, the rest are not
        verdict = "confirmed" if sub["id"] in flagged else "false_positive"
        client.post(f"/submissions/{sub['id']}/feedback", json={"verdict": verdict}, headers=auth)

    trained = client.post(f"/courses/{cid}/retrain", headers=auth).json()
    assert trained["trained"] and trained["n_confirmed"] == len(flagged)
    assert all(w >= 0 for w in trained["learned_weights"].values())

    status = client.get(f"/courses/{cid}/model", headers=auth).json()
    assert status["calibrated"] and status["weights"] == trained["learned_weights"]
    after = client.get(f"/courses/{cid}/summary", headers=auth).json()
    assert after["risk_model_calibrated"] and after["n_labeled"] == 9 and after["n_awaiting_review"] == 0

    # New submissions in this course are now scored by the learned, course-specific model.
    student = client.get(f"/courses/{cid}/students", headers=auth).json()[0]
    new = _submit_text(client, auth, cid, student["id"], CASUAL_HUMAN * 2).json()
    assert new["analysis_meta"]["fusion_calibrated"] is True


def test_deleting_a_course_removes_everything(client, auth):
    cid = client.post("/demo/course", headers=auth).json()["id"]
    assert client.delete(f"/courses/{cid}", headers=auth).status_code == 204
    with SessionLocal() as db:
        assert db.query(ChunkEmbedding).filter_by(course_id=cid).count() == 0
    assert client.post("/demo/course", headers=auth).status_code == 201  # the code is free again
