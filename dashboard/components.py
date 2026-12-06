"""Reusable pieces shared by several dashboard pages."""

from __future__ import annotations

import datetime as dt

import plotly.graph_objects as go
import streamlit as st
from api_client import ApiClient, ApiError
from state import flash, select_course
from theme import (
    CHART_COLORS,
    SEVERITY_ORDER,
    SEVERITY_STYLE,
    chip,
    chips,
    esc,
    severity_badge_html,
    stat_card,
    stat_row,
    style_figure,
)

SIGNAL_LABELS = {
    "max_similarity": "Similarity to peers",
    "flagged_chunk_ratio": "Share of text matched",
    "ai_proba": "AI-text likelihood",
    "style_drift": "Style break vs. own history",
}
SIGNAL_HELP = {
    "max_similarity": "Closest match between any passage and another student's work (meaning-based, not exact words).",
    "flagged_chunk_ratio": "Fraction of this submission's passages that match another student's work.",
    "ai_proba": "How much the writing looks machine-generated.",
    "style_drift": "How far the writing style moved away from this student's own earlier essays.",
}
VERDICT_LABELS = {None: "Awaiting review", "confirmed": "Confirmed", "false_positive": "False positive"}


def pct(value: float | None) -> str:
    """Percent text for a probability; an estimate is never shown as exactly 0% or 100%."""
    if value is None:
        return "—"
    if value >= 0.995:
        return ">99%"
    if 0 < value < 0.005:
        return "<1%"
    return f"{value:.0%}"


def fmt_date(value: str | dt.datetime | None) -> str:
    if not value:
        return "—"
    parsed = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed.strftime("%d %b %Y, %H:%M")


def verdict_chip(verdict: str | None) -> str:
    kind = {"confirmed": "warn", "false_positive": "ok"}.get(verdict, "")
    return chip(VERDICT_LABELS.get(verdict, "Awaiting review"), kind=kind)


# -- charts ---------------------------------------------------------------------
def severity_figure(counts: dict[str, int]) -> go.Figure:
    values = [counts.get(s, 0) for s in SEVERITY_ORDER]
    fig = go.Figure(
        go.Bar(
            x=[s.title() for s in SEVERITY_ORDER],
            y=values,
            marker_color=[SEVERITY_STYLE[s][0] for s in SEVERITY_ORDER],
            text=values,
            textposition="outside",
            cliponaxis=False,
            width=0.5,
            hovertemplate="%{x}: %{y} submission(s)<extra></extra>",
        )
    )
    style_figure(fig, height=260)
    fig.update_yaxes(visible=False, rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig


def contributions_figure(contributions: dict[str, float]) -> go.Figure:
    names = list(SIGNAL_LABELS)
    values = [contributions.get(n, 0.0) for n in names]
    fig = go.Figure(
        go.Bar(
            y=[SIGNAL_LABELS[n] for n in names],
            x=values,
            orientation="h",
            marker_color=CHART_COLORS[0],
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            width=0.5,
            hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>",
        )
    )
    style_figure(fig, height=220)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Push towards “suspicious” (log-odds)", rangemode="tozero")
    return fig


# -- submission detail ---------------------------------------------------------------
def render_flagged_passages(flags: list[dict], *, limit: int = 6) -> None:
    if not flags:
        st.caption("No passages matched another student's work.")
        return
    st.markdown(f"**{len(flags)} matching passage(s)** — closest first")
    ordered = sorted(flags, key=lambda f: f["similarity"], reverse=True)
    for flag in ordered[:limit]:
        title = (
            f"Passage {flag['chunk_index'] + 1} · {flag['similarity']:.0%} similar to {flag['matched_student_name']}"
        )
        with st.expander(title):
            left, right = st.columns(2)
            left.markdown(
                '<div class="iq-diff-label">This submission</div>'
                f'<div class="iq-diff-text">{esc(flag["query_text"])}</div>',
                unsafe_allow_html=True,
            )
            right.markdown(
                f'<div class="iq-diff-label">{esc(flag["matched_student_name"])}</div>'
                f'<div class="iq-diff-text">{esc(flag["matched_text"])}</div>',
                unsafe_allow_html=True,
            )
    if len(ordered) > limit:
        st.caption(f"+ {len(ordered) - limit} more lower-similarity passages not shown.")


def render_verdict_controls(sub: dict, client: ApiClient, key: str) -> None:
    sid = sub["id"]
    st.markdown("##### Your verdict")
    st.caption(
        "Verdicts teach this course's risk model what to trust, "
        "and confirmed cases are kept out of the student's style baseline."
    )
    notes = st.text_area(
        "Notes (optional)", value=sub.get("verdict_notes") or "", key=f"{key}_notes_{sid}", height=72, max_chars=2000
    )
    confirm, false_pos, clear = st.columns(3)
    action = None
    if confirm.button(
        "Confirm misconduct",
        icon=":material/gavel:",
        key=f"{key}_confirm_{sid}",
        width="stretch",
        type="primary" if sub.get("verdict") != "confirmed" else "secondary",
    ):
        action = ("set", "confirmed", "Marked as confirmed misconduct.")
    if false_pos.button("False positive", icon=":material/check_circle:", key=f"{key}_fp_{sid}", width="stretch"):
        action = ("set", "false_positive", "Marked as a false positive.")
    if clear.button(
        "Clear verdict",
        icon=":material/undo:",
        key=f"{key}_clear_{sid}",
        width="stretch",
        disabled=sub.get("verdict") is None,
    ):
        action = ("clear", None, "Verdict cleared.")
    if action is None:
        return
    try:
        if action[0] == "set":
            client.set_verdict(sid, action[1], notes)
        else:
            client.clear_verdict(sid)
    except ApiError as exc:
        st.error(str(exc))
        return
    flash(action[2])
    st.rerun()


def render_submission(sub: dict, client: ApiClient, key: str) -> None:
    """Full read-out of one analysed submission (used on Analyze and Submissions)."""
    meta = sub.get("analysis_meta") or {}
    comps = sub.get("components") or {}

    st.markdown(f"### {sub['filename']}")
    chips(
        [
            chip("Student", sub["student_name"]),
            chip("Assignment", sub["assignment_title"]),
            chip("Words", f"{sub['word_count']:,}"),
            chip("Submitted", fmt_date(sub["submitted_at"])),
            verdict_chip(sub.get("verdict")),
        ]
    )

    if sub["status"] != "processed" or sub.get("risk_probability") is None:
        st.error("The analysis for this submission failed, so there is no risk score. Delete it and upload again.")
        return

    drift = meta.get("style_drift_normalized")
    baseline = meta.get("style_baseline_samples") or 0
    ai_note = "heuristic, uncalibrated" if meta.get("ai_calibrated") is False else str(meta.get("ai_detector", ""))
    stat_row(
        [
            stat_card("Risk score", pct(sub["risk_probability"]), "fused from all four signals"),
            stat_card("Severity", severity_badge_html(sub["severity"]), "from the fused score", value_html=True),
            stat_card(
                "Similarity", pct(comps.get("max_similarity")), f"{meta.get('n_matches', 0)} matching passage(s)"
            ),
            stat_card("AI-text likelihood", pct(comps.get("ai_proba")), ai_note),
            stat_card(
                "Style drift",
                "—" if drift is None else f"{drift:.1f}×",
                "no baseline yet" if drift is None else f"vs. {baseline} earlier essay(s) (1× = typical)",
            ),
        ]
    )

    with st.container(border=True):
        engine = meta.get("report_engine", "")
        st.markdown(
            f'<div class="iq-panel-label"><span>Instructor report</span><span>{esc(engine)}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(sub.get("explanation") or "_No report was generated._")

    evidence, why, details = st.tabs(["Evidence", "Why this score", "How it was analysed"])
    with evidence:
        render_flagged_passages(sub.get("similarity_flags") or [])
    with why:
        contributions = sub.get("contributions")
        if contributions:
            st.plotly_chart(contributions_figure(contributions), width="stretch", config={"displayModeBar": False})
            total = sum(contributions.values())
            bias = meta.get("bias", 0.0)
            st.caption(
                f"The model adds each signal's weighted contribution to a starting bias of {bias:+.2f} "
                f"(sum of signals {total:+.2f}) and squashes the result into a probability: "
                f"{pct(sub['risk_probability'])}."
            )
            for name, text in SIGNAL_HELP.items():
                st.markdown(f"- **{SIGNAL_LABELS[name]}** — {text}")
        else:
            st.caption("No breakdown stored for this submission.")
    with details:
        chips(
            [
                chip("Similarity engine", str(meta.get("embedder", "?"))),
                chip("AI detector", str(meta.get("ai_detector", "?")), "" if meta.get("ai_calibrated") else "warn"),
                chip(
                    "Risk weights",
                    "learned from your verdicts" if meta.get("fusion_calibrated") else "defaults",
                    "ok" if meta.get("fusion_calibrated") else "",
                ),
                chip("Report", str(meta.get("report_engine", "?"))),
            ]
        )
        if meta.get("ai_calibrated") is False:
            st.caption(
                "The AI-text detector is running as a rule-based heuristic (no trained model file is loaded), "
                "so treat that signal as a weak hint rather than a measurement."
            )
        st.json(meta, expanded=False)

    st.divider()
    render_verdict_controls(sub, client, key)


# -- small forms ---------------------------------------------------------------
def course_form(client: ApiClient, key: str) -> None:
    with st.form(key, clear_on_submit=True, border=False):
        code = st.text_input("Course code", placeholder="CS301", max_chars=30)
        name = st.text_input("Course name", placeholder="Intro to Algorithms", max_chars=120)
        submitted = st.form_submit_button("Create course", type="primary", width="stretch")
    if not submitted:
        return
    if not code.strip() or not name.strip():
        st.error("Enter both a course code and a name.")
        return
    try:
        course = client.create_course(code.strip(), name.strip())
    except ApiError as exc:
        st.error(str(exc))
        return
    select_course(course["id"])
    flash(f"Created {course['code']}.")
    st.rerun()


def student_form(client: ApiClient, course_id: str, key: str) -> None:
    with st.form(key, clear_on_submit=True, border=False):
        external_id = st.text_input("Roll number / ID", placeholder="T001", max_chars=40)
        name = st.text_input("Full name", placeholder="Alex Rivera", max_chars=120)
        submitted = st.form_submit_button("Add student", type="primary", width="stretch")
    if not submitted:
        return
    if not external_id.strip() or not name.strip():
        st.error("Enter both an ID and a name.")
        return
    try:
        student = client.create_student(course_id, external_id.strip(), name.strip())
    except ApiError as exc:
        st.error(str(exc))
        return
    st.session_state["student_id"] = student["id"]
    flash(f"Added {student['name']}.")
    st.rerun()


@st.dialog("New course")
def course_dialog(client: ApiClient) -> None:
    course_form(client, "dialog_course")


@st.dialog("Add a student")
def student_dialog(client: ApiClient, course_id: str) -> None:
    student_form(client, course_id, "dialog_student")
