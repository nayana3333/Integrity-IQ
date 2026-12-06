"""Analyze: pick a student, submit an essay, read the result."""

from __future__ import annotations

import streamlit as st
from api_client import ApiError
from components import render_submission, student_dialog, student_form
from state import get_client, require_course
from theme import empty_state, page_header

SOURCES = ["Upload file", "Paste text"]


def student_picker(client, course: dict) -> dict | None:
    students = client.students(course["id"])
    if not students:
        st.caption("This course has no students yet - add the first one.")
        student_form(client, course["id"], "first_student")
        return None

    wanted = st.session_state.get("student_id")
    ids = [s["id"] for s in students]
    index = ids.index(wanted) if wanted in ids else 0
    select, add = st.columns([4, 1], vertical_alignment="bottom")
    chosen = select.selectbox(
        "Student",
        students,
        index=index,
        format_func=lambda s: f"{s['name']} ({s['external_id']})",
    )
    if add.button("Add student", icon=":material/person_add:", width="stretch"):
        student_dialog(client, course["id"])
    st.session_state["student_id"] = chosen["id"]
    return chosen


def render() -> None:
    client = get_client()
    course = require_course()
    page_header("Analyze a submission", f"{course['code']} — checks run against everything already in this course.")

    with st.container(border=True):
        student = student_picker(client, course)
        if student is None:
            return

        title = st.text_input("Assignment title", value="Assignment 1", max_chars=120)
        source = st.segmented_control("Source", SOURCES, default=SOURCES[0], required=True, key="analyze_source")
        uploaded = pasted = None
        if source == SOURCES[0]:
            uploaded = st.file_uploader("Essay file", type=["pdf", "docx", "txt"], help="PDF, DOCX or TXT, up to 5 MB.")
        else:
            pasted = st.text_area("Essay text", height=220, placeholder="Paste the essay here…")
            st.caption(f"{len((pasted or '').split()):,} words")
        ready = bool(uploaded) if source == SOURCES[0] else bool((pasted or "").strip())
        run = st.button(
            "Run integrity check",
            type="primary",
            icon=":material/search_insights:",
            disabled=not ready,
            width="stretch",
        )

    if run:
        st.session_state.pop("analyze_result_id", None)  # never show a stale result next to a new attempt
        failure = None
        with st.status("Analysing submission…", expanded=True) as progress:
            st.write(
                "Comparing against earlier work, checking AI-text and writing-style signals, then drafting the report. "
                "The first run after a quiet period can take a little longer."
            )
            assignment = title.strip() or "Untitled assignment"
            try:
                if source == SOURCES[0] and uploaded is not None:
                    result = client.upload_submission(
                        course["id"], student["id"], uploaded.name, uploaded.getvalue(), assignment
                    )
                else:
                    result = client.submit_text(
                        course["id"], student["id"], (pasted or "").strip(), assignment, "pasted-text.txt"
                    )
            except ApiError as exc:
                failure = str(exc)
                progress.update(label="Analysis failed", state="error", expanded=False)
            else:
                progress.update(label="Analysis complete", state="complete", expanded=False)
                st.session_state["analyze_result_id"] = result["id"]
                st.toast("Analysis complete.", icon=":material/check_circle:")
        if failure:
            st.error(failure)

    result_id = st.session_state.get("analyze_result_id")
    if not result_id:
        return
    try:
        submission = client.submission(result_id)
    except ApiError:
        st.session_state.pop("analyze_result_id", None)
        empty_state("🗂️", "That result is no longer available.")
        return
    st.divider()
    render_submission(submission, client, key="analyze")


render()
