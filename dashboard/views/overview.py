"""Overview: course health at a glance, the review queue and system status."""

from __future__ import annotations

import streamlit as st
from api_client import ApiError
from components import course_form, severity_figure
from state import current_course, flash, get_client, select_course, system_status
from theme import chip, chips, empty_state, esc, page_header, severity_badge_html, stat_card, stat_row

QUEUE_SIZE = 5


def onboarding() -> None:
    client = get_client()
    page_header("Welcome to IntegrityIQ", "Adaptive academic-integrity checks that learn from your verdicts.")
    demo, own = st.columns(2, gap="large")
    with demo, st.container(border=True):
        st.markdown("#### Try it with sample data")
        st.write(
            "Loads a fictional course with four students and nine essays - one reworded copy, one AI-style essay "
            "and one sudden style change - analysed by the real detection pipeline."
        )
        if st.button("Load demo course", type="primary", icon=":material/science:", width="stretch"):
            with st.spinner("Analysing nine essays…"):
                try:
                    course = client.load_demo_course()
                except ApiError as exc:
                    st.error(str(exc))
                else:
                    select_course(course["id"])
                    flash("Demo course loaded.")
                    st.rerun()
    with own, st.container(border=True):
        st.markdown("#### Start your own course")
        course_form(client, "onboarding_course")
    st.markdown("#### How it works")
    st.markdown(
        "1. **Add students and upload essays** (PDF, DOCX, TXT or pasted text).\n"
        "2. **Three signals are fused into one risk score** - similarity to other students' work, "
        "AI-text likelihood, and drift from the student's own writing style.\n"
        "3. **Confirm or dismiss flags.** Once you have enough verdicts, the course's model retrains itself."
    )


def review_queue(submissions: list[dict]) -> None:
    queue = [s for s in submissions if s["verdict"] is None and s["severity"] in {"medium", "high", "critical"}]
    st.markdown("##### Needs your review")
    if not queue:
        st.caption("Nothing is waiting - every medium-or-higher submission has a verdict.")
        return
    for sub in queue[:QUEUE_SIZE]:
        badge, text, risk, button = st.columns([1.3, 4, 1, 1.2], vertical_alignment="center")
        badge.markdown(severity_badge_html(sub["severity"]), unsafe_allow_html=True)
        text.markdown(
            f'<div class="iq-queue-title">{esc(sub["student_name"])}</div>'
            f'<div class="iq-queue-sub">{esc(sub["assignment_title"])} · {esc(sub["filename"])}</div>',
            unsafe_allow_html=True,
        )
        risk.markdown(f'<div class="iq-queue-risk">{sub["risk_probability"]:.0%}</div>', unsafe_allow_html=True)
        if button.button("Open", key=f"open_{sub['id']}", width="stretch"):
            st.session_state["focus_submission_id"] = sub["id"]
            st.switch_page("views/submissions.py")
    if len(queue) > QUEUE_SIZE:
        st.caption(f"+ {len(queue) - QUEUE_SIZE} more in Submissions.")


def course_settings(client, course: dict) -> None:
    with st.expander("Course settings"):
        st.caption("Deleting a course permanently removes its students, submissions, verdicts and trained model.")
        confirmed = st.checkbox("I understand this cannot be undone", key=f"del_ok_{course['id']}")
        if st.button("Delete course", icon=":material/delete:", disabled=not confirmed, key=f"del_{course['id']}"):
            try:
                client.delete_course(course["id"])
            except ApiError as exc:
                st.error(str(exc))
                return
            select_course(None)
            flash(f"Deleted {course['code']}.")
            st.rerun()


def render() -> None:
    course = current_course()
    if course is None:
        onboarding()
        return

    client = get_client()
    summary = client.course_summary(course["id"])
    page_header("Overview", f"{course['code']} — {course['name']}")

    stat_row(
        [
            stat_card("Students", str(summary["n_students"])),
            stat_card("Submissions analysed", str(summary["n_submissions"])),
            stat_card("High or critical", str(summary["n_flagged"]), "worth a close look"),
            stat_card("Awaiting review", str(summary["n_awaiting_review"]), "medium and above, no verdict yet"),
        ]
    )

    if summary["n_submissions"] == 0:
        empty_state("📄", "No submissions yet. Add a student and analyse the first essay.")
        if st.button("Analyze a submission", type="primary", icon=":material/upload_file:"):
            st.switch_page("views/analyze.py")
    else:
        submissions = client.submissions(course["id"])
        chart, queue = st.columns([5, 6], gap="large")
        with chart:
            st.markdown("##### Risk distribution")
            st.plotly_chart(
                severity_figure(summary["severity_counts"]), width="stretch", config={"displayModeBar": False}
            )
        with queue:
            review_queue(submissions)

    st.markdown("##### Risk model")
    labeled, needed = summary["n_labeled"], summary["labels_needed"]
    st.progress(
        min(labeled / needed, 1.0),
        text=f"{labeled} of {needed} verdicts collected"
        + (" - model is tuned to this course" if summary["risk_model_calibrated"] else " - using default weights"),
    )

    status = system_status(client)
    if status:
        st.markdown("##### Detection engine")
        chips(
            [
                chip("Similarity", status["embedder"]),
                chip(
                    "AI-text",
                    status["ai_detector"],
                    "ok" if status["ai_calibrated"] else "warn",
                ),
                chip("Reports", status["report_engine"]),
                chip("API", f"v{status['version']}"),
            ]
        )
        if not status["ai_calibrated"]:
            st.caption(
                "The AI-text signal is a rule-based heuristic until a trained model file is deployed with the API."
            )

    course_settings(client, course)


render()
