"""Submissions: filterable list of everything analysed, with drill-down and verdicts."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from api_client import ApiError
from components import VERDICT_LABELS, fmt_date, render_submission
from state import flash, get_client, require_course
from theme import SEVERITY_ORDER, empty_state, page_header

REVIEW_FILTERS = ["All", "Awaiting review", "Confirmed", "False positive"]


def _matches_review(sub: dict, choice: str) -> bool:
    return {
        "All": True,
        "Awaiting review": sub["verdict"] is None,
        "Confirmed": sub["verdict"] == "confirmed",
        "False positive": sub["verdict"] == "false_positive",
    }[choice]


def filter_submissions(submissions: list[dict]) -> list[dict]:
    severity, review, student, search = st.columns([3, 2, 2, 3], vertical_alignment="bottom")
    severities = severity.multiselect("Severity", SEVERITY_ORDER, default=SEVERITY_ORDER, format_func=str.title)
    review_choice = review.selectbox("Review status", REVIEW_FILTERS)
    names = sorted({s["student_name"] for s in submissions})
    student_choice = student.selectbox("Student", ["All students", *names])
    query = search.text_input("Search", placeholder="File or assignment…").strip().lower()

    def keep(sub: dict) -> bool:
        if sub["severity"] is not None and sub["severity"] not in severities:
            return False
        if sub["severity"] is None and severities != SEVERITY_ORDER:
            return False
        if not _matches_review(sub, review_choice):
            return False
        if student_choice != "All students" and sub["student_name"] != student_choice:
            return False
        return not query or query in f"{sub['filename']} {sub['assignment_title']}".lower()

    return [s for s in submissions if keep(s)]


def to_frame(submissions: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Risk": [s["risk_probability"] for s in submissions],
            "Severity": [(s["severity"] or "error").title() for s in submissions],
            "Student": [s["student_name"] for s in submissions],
            "Assignment": [s["assignment_title"] for s in submissions],
            "Words": [s["word_count"] for s in submissions],
            "Review": [VERDICT_LABELS[s["verdict"]] for s in submissions],
            "Submitted": [fmt_date(s["submitted_at"]) for s in submissions],
        }
    )


def render() -> None:
    client = get_client()
    course = require_course()
    page_header("Submissions", f"{course['code']} — highest risk first. Tick a row's checkbox to open it.")

    submissions = client.submissions(course["id"])
    if not submissions:
        empty_state("📭", "Nothing analysed yet - head to Analyze to add the first submission.")
        return

    filtered = filter_submissions(submissions)
    if not filtered:
        empty_state("🔎", "No submissions match these filters.")
        return

    frame = to_frame(filtered)
    event = st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        height=min(380, 38 + 35 * len(frame)),
        on_select="rerun",
        selection_mode="single-row",
        key="submissions_table",
        column_config={
            "Risk": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0, format="percent"),
            "Words": st.column_config.NumberColumn("Words", format="%d"),
        },
    )
    st.download_button(
        "Export CSV",
        frame.to_csv(index=False),
        file_name=f"{course['code']}-submissions.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    # An explicit row click wins; otherwise keep whatever was opened before (or arrived from Overview).
    rows = list(event.selection.rows)
    if rows != st.session_state.get("_table_selection"):
        st.session_state["_table_selection"] = rows
        if rows:
            st.session_state["focus_submission_id"] = filtered[rows[0]]["id"]
    opened = st.session_state.get("focus_submission_id")
    if opened not in {s["id"] for s in filtered}:
        st.caption("Tick a row above to see its report and record a verdict.")
        return

    st.divider()
    try:
        submission = client.submission(opened)
    except ApiError as exc:
        st.session_state.pop("focus_submission_id", None)
        st.error(str(exc))
        return
    render_submission(submission, client, key="subs")

    with st.expander("Delete this submission"):
        st.caption("Removes the essay's analysis and takes it out of the student's style baseline.")
        if st.button("Delete submission", icon=":material/delete:", key=f"delete_{opened}"):
            try:
                client.delete_submission(opened)
            except ApiError as exc:
                st.error(str(exc))
                return
            st.session_state.pop("focus_submission_id", None)
            flash("Submission deleted.")
            st.rerun()


render()
