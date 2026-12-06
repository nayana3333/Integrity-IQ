"""Session helpers shared by the app shell and every page."""

from __future__ import annotations

import os
import time

import requests
import streamlit as st
from api_client import ApiClient, ApiError
from theme import empty_state

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")


@st.cache_resource
def _http_session() -> requests.Session:
    return requests.Session()  # connection pooling across reruns


def get_client() -> ApiClient:
    return ApiClient(API_BASE_URL, token=st.session_state.get("token"), session=_http_session())


# -- one-shot messages that survive st.rerun() -----------------------------------------
def flash(message: str, icon: str = ":material/check_circle:") -> None:
    st.session_state["_flash"] = (message, icon)


def show_flash() -> None:
    if pending := st.session_state.pop("_flash", None):
        st.toast(pending[0], icon=pending[1])


# -- selected course ---------------------------------------------------------------
def select_course(course_id: str | None) -> None:
    st.session_state["course_id"] = course_id
    for key in ("analyze_result_id", "focus_submission_id"):
        st.session_state.pop(key, None)


def current_course() -> dict | None:
    return st.session_state.get("course")


def require_course() -> dict:
    """Return the selected course or show a friendly prompt and stop the page."""
    course = current_course()
    if course is None:
        empty_state("🏫", "Select or create a course in the sidebar - or load the demo course from Overview.")
        st.stop()
    return course


def system_status(client: ApiClient, ttl: int = 120) -> dict | None:
    """Detection-backend info, cached briefly per session (the first call builds the models)."""
    cached = st.session_state.get("_system_status")
    if cached and time.monotonic() - cached[0] < ttl:
        return cached[1]
    try:
        data = client.system_status()
    except ApiError:
        return None
    st.session_state["_system_status"] = (time.monotonic(), data)
    return data
