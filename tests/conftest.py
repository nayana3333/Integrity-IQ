"""Test configuration.

Environment is pinned *before* any ``app`` module is imported (settings are
read once, at import): a throwaway SQLite database, the dependency-free
backends (so the suite needs no model downloads and runs in seconds), and a
low label threshold so the adaptive-retraining flow is testable with a
handful of verdicts.

Set ``TEST_DATABASE_URL`` (e.g. ``postgresql://user:pw@localhost/db``) to run the
very same suite against Postgres instead of SQLite - CI does this in a separate job.
"""

import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="integrityiq-tests-")
os.environ.update(
    {
        "ENVIRONMENT": "test",
        "DATABASE_URL": os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{_TMP}/test.db",
        "EMBEDDING_BACKEND": "lexical",
        "AI_DETECTOR_BACKEND": "lite",
        "GRANITE_BACKEND": "template",
        "MIN_LABELS_TO_TRAIN": "6",
        "MIN_SUBMISSION_WORDS": "40",
        "MAX_UPLOAD_MB": "1",
    }
)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="session")
def client():
    from app.api.main import app

    with TestClient(app) as test_client:  # runs the lifespan => applies the Alembic migrations
        yield test_client


@pytest.fixture()
def auth(client):
    """A freshly registered instructor: returns (headers, email)."""
    import uuid

    email = f"prof-{uuid.uuid4().hex[:8]}@school.edu"
    client.post("/auth/register", json={"email": email, "password": "correct-horse", "name": "Prof Test"})
    token = client.post("/auth/login", data={"username": email, "password": "correct-horse"}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def course(client, auth):
    import uuid

    response = client.post("/courses", json={"code": f"C{uuid.uuid4().hex[:6]}", "name": "Test course"}, headers=auth)
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture()
def student(client, auth, course):
    import uuid

    response = client.post(
        f"/courses/{course['id']}/students",
        json={"external_id": f"S{uuid.uuid4().hex[:6]}", "name": "Test Student"},
        headers=auth,
    )
    assert response.status_code == 201, response.text
    return response.json()
