"""Thin, UI-agnostic HTTP client for the IntegrityIQ API.

The dashboard holds no detection logic: every number it shows comes from
this client. Keeping the client free of Streamlit imports makes it easy to
unit-test and to reuse from scripts.

Two deployment realities shape the retry policy:

* On Render's free tier the API sleeps after ~15 minutes idle and takes about
  a minute to wake. Requests made meanwhile get a 502/503 from the proxy or a
  refused connection - none of which means the request was processed, so they
  are safe to retry for every HTTP method.
* A *read timeout* is different: the server may have acted on the request.
  Only idempotent GETs are retried after one.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import requests

log = logging.getLogger(__name__)

CONNECT_TIMEOUT = 6
READ_TIMEOUT = 30
ANALYSIS_READ_TIMEOUT = 180  # a first analysis may load models
RETRYABLE_STATUS = {502, 503, 504}
RETRY_BUDGET_SECONDS = 45


class ApiError(Exception):
    """The API answered with an error (or could not be understood)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class ApiUnavailable(ApiError):
    """The API could not be reached at all (sleeping, down, or network issue)."""


class AuthExpired(ApiError):
    """The stored token was rejected - the user must log in again."""


def _detail(response: requests.Response) -> str:
    """Turn FastAPI's error body into one readable sentence."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:300] or f"HTTP {response.status_code}"
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):  # pydantic validation errors
        parts = []
        for item in detail:
            where = ".".join(str(p) for p in item.get("loc", ())[1:])
            parts.append(f"{where}: {item.get('msg', 'invalid')}" if where else item.get("msg", "invalid"))
        return "; ".join(parts) or "Invalid request"
    return f"HTTP {response.status_code}"


@dataclass
class ApiClient:
    base_url: str
    token: str | None = None
    session: requests.Session | None = None

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.session = self.session or requests.Session()

    # -- transport ---------------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        *,
        read_timeout: int = READ_TIMEOUT,
        authenticated: bool = True,
        budget: int = RETRY_BUDGET_SECONDS,
        **kwargs: Any,
    ) -> requests.Response:
        headers = kwargs.pop("headers", {})
        if authenticated and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        deadline = time.monotonic() + budget
        delay = 1.0
        while True:
            try:
                assert self.session is not None
                response = self.session.request(
                    method,
                    f"{self.base_url}{path}",
                    headers=headers,
                    timeout=(CONNECT_TIMEOUT, read_timeout),
                    **kwargs,
                )
            except requests.ReadTimeout as exc:
                if method != "GET" or time.monotonic() + delay > deadline:
                    raise ApiUnavailable("The API took too long to respond.") from exc
            except requests.RequestException as exc:  # connection refused / DNS / connect timeout
                if time.monotonic() + delay > deadline:
                    raise ApiUnavailable("Cannot reach the IntegrityIQ API.") from exc
            else:
                if response.status_code not in RETRYABLE_STATUS:
                    return response
                if time.monotonic() + delay > deadline:
                    raise ApiUnavailable("The API is starting up - try again in a moment.")
            log.info("retrying %s %s in %.0fs", method, path, delay)
            time.sleep(delay)
            delay = min(delay * 2, 8.0)

    def _json(self, method: str, path: str, *, expect: tuple[int, ...] = (200, 201), **kwargs: Any) -> Any:
        authenticated = kwargs.get("authenticated", True)
        response = self._request(method, path, **kwargs)
        if response.status_code == 401 and authenticated and self.token:
            raise AuthExpired("Your session has expired - please log in again.", 401)
        if response.status_code not in expect:
            raise ApiError(_detail(response), response.status_code)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # -- health & system ---------------------------------------------------------------
    def is_up(self) -> bool:
        """One quick liveness probe (no retries)."""
        try:
            return self._request("GET", "/health", budget=0, authenticated=False).status_code == 200
        except ApiError:
            return False

    def wake(self, timeout: int = 100, on_tick=None) -> bool:
        """Poll /health until it answers (used to ride out a cold start)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_up():
                return True
            if on_tick:
                on_tick(max(0, int(deadline - time.monotonic())))
            time.sleep(3)
        return False

    def system_status(self) -> dict:
        return self._json("GET", "/system/status", read_timeout=ANALYSIS_READ_TIMEOUT)

    # -- auth ---------------------------------------------------------------
    def login(self, email: str, password: str) -> str:
        data = self._json("POST", "/auth/login", data={"username": email, "password": password}, authenticated=False)
        return data["access_token"]

    def register(self, name: str, email: str, password: str) -> dict:
        return self._json(
            "POST", "/auth/register", json={"name": name, "email": email, "password": password}, authenticated=False
        )

    def me(self) -> dict:
        return self._json("GET", "/auth/me")

    # -- courses & students ---------------------------------------------------------------
    def courses(self) -> list[dict]:
        return self._json("GET", "/courses")

    def create_course(self, code: str, name: str) -> dict:
        return self._json("POST", "/courses", json={"code": code, "name": name})

    def delete_course(self, course_id: str) -> None:
        self._json("DELETE", f"/courses/{course_id}", expect=(204,))

    def course_summary(self, course_id: str) -> dict:
        return self._json("GET", f"/courses/{course_id}/summary")

    def students(self, course_id: str) -> list[dict]:
        return self._json("GET", f"/courses/{course_id}/students")

    def create_student(self, course_id: str, external_id: str, name: str) -> dict:
        return self._json("POST", f"/courses/{course_id}/students", json={"external_id": external_id, "name": name})

    def load_demo_course(self) -> dict:
        return self._json("POST", "/demo/course", read_timeout=ANALYSIS_READ_TIMEOUT)

    # -- submissions ---------------------------------------------------------------
    def submissions(self, course_id: str) -> list[dict]:
        return self._json("GET", f"/courses/{course_id}/submissions")

    def submission(self, submission_id: str) -> dict:
        return self._json("GET", f"/submissions/{submission_id}")

    def delete_submission(self, submission_id: str) -> None:
        self._json("DELETE", f"/submissions/{submission_id}", expect=(204,))

    def upload_submission(
        self, course_id: str, student_id: str, filename: str, content: bytes, assignment_title: str
    ) -> dict:
        return self._json(
            "POST",
            f"/courses/{course_id}/students/{student_id}/submissions",
            files={"file": (filename, content)},
            params={"assignment_title": assignment_title},
            read_timeout=ANALYSIS_READ_TIMEOUT,
        )

    def submit_text(self, course_id: str, student_id: str, text: str, assignment_title: str, label: str) -> dict:
        return self._json(
            "POST",
            f"/courses/{course_id}/students/{student_id}/submissions/text",
            json={"text": text, "assignment_title": assignment_title, "label": label},
            read_timeout=ANALYSIS_READ_TIMEOUT,
        )

    # -- feedback & model ---------------------------------------------------------------
    def set_verdict(self, submission_id: str, verdict: str, notes: str | None = None) -> dict:
        return self._json(
            "POST", f"/submissions/{submission_id}/feedback", json={"verdict": verdict, "notes": notes or None}
        )

    def clear_verdict(self, submission_id: str) -> None:
        self._json("DELETE", f"/submissions/{submission_id}/feedback", expect=(204,))

    def model_status(self, course_id: str) -> dict:
        return self._json("GET", f"/courses/{course_id}/model")

    def retrain(self, course_id: str) -> dict:
        return self._json("POST", f"/courses/{course_id}/retrain")
