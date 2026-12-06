"""Style trends: how each student's writing moves relative to their own history."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from components import fmt_date
from state import get_client, require_course
from theme import CHART_COLORS, empty_state, page_header, style_figure

TYPICAL = 1.0
EVIDENCE_STARTS = 1.25


def build_points(submissions: list[dict]) -> list[dict]:
    """One point per scored essay, numbered per student in submission order."""
    by_student: dict[str, list[dict]] = {}
    for sub in sorted(submissions, key=lambda s: s["submitted_at"]):
        by_student.setdefault(sub["student_id"], []).append(sub)
    points = []
    for student_subs in by_student.values():
        for number, sub in enumerate(student_subs, start=1):
            points.append({**sub, "essay_number": number})
    return points


def trend_figure(points: list[dict], students: list[str], colors: dict[str, str]) -> go.Figure:
    fig = go.Figure()
    for name in students:
        mine = [p for p in points if p["student_name"] == name and p["style_drift_normalized"] is not None]
        if not mine:
            continue
        fig.add_trace(
            go.Scatter(
                x=[p["essay_number"] for p in mine],
                y=[p["style_drift_normalized"] for p in mine],
                name=name,
                mode="lines+markers",
                line={"color": colors[name], "width": 2},
                marker={"color": colors[name], "size": 10, "line": {"width": 2, "color": "#141922"}},
                customdata=[[p["filename"], p["assignment_title"]] for p in mine],
                hovertemplate="<b>%{fullData.name}</b> · essay %{x}<br>%{y:.2f}× typical drift"
                "<br>%{customdata[1]} (%{customdata[0]})<extra></extra>",
            )
        )
    fig.add_hline(
        y=TYPICAL,
        line={"color": "rgba(255,255,255,0.25)", "width": 1, "dash": "dot"},
        annotation_text="typical for the same author",
        annotation_position="bottom right",
        annotation_font={"size": 11, "color": "#9099ab"},
    )
    fig.add_hline(
        y=EVIDENCE_STARTS,
        line={"color": "#fbb315", "width": 1, "dash": "dash"},
        annotation_text="counts as evidence above this",
        annotation_position="top right",
        annotation_font={"size": 11, "color": "#fbb315"},
    )
    style_figure(fig, height=380)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Essay number for that student", dtick=1, showgrid=False)
    fig.update_yaxes(title="Style drift (× typical)", rangemode="tozero")
    return fig


def render() -> None:
    client = get_client()
    course = require_course()
    page_header(
        "Style trends",
        "Each essay is compared with the same student's earlier work - not with other students.",
    )
    points = build_points(client.submissions(course["id"]))
    scored = [p for p in points if p["style_drift_normalized"] is not None]
    if not scored:
        empty_state(
            "📈",
            "No style comparisons yet. Drift needs at least one earlier essay from the same student "
            "(three or more gives a reliable baseline).",
        )
        return

    names = sorted({p["student_name"] for p in scored})
    colors = {name: CHART_COLORS[i % len(CHART_COLORS)] for i, name in enumerate(names)}
    peak = {n: max(p["style_drift_normalized"] for p in scored if p["student_name"] == n) for n in names}
    default = sorted(names, key=lambda n: peak[n], reverse=True)[:4]
    chosen = st.multiselect("Students", names, default=sorted(default), max_selections=8)
    if not chosen:
        st.caption("Pick at least one student.")
        return

    st.plotly_chart(trend_figure(points, chosen, colors), width="stretch", config={"displayModeBar": False})
    st.caption(
        "1× means the essay is as far from the student's past style as their earlier essays were from each other. "
        "Short essays and short histories are noisy, so the score is discounted until there is enough text to trust."
    )

    st.markdown("##### Essays behind the chart")
    rows = [
        {
            "Student": p["student_name"],
            "Essay #": p["essay_number"],
            "Assignment": p["assignment_title"],
            "Drift (×)": "—" if p["style_drift_normalized"] is None else f"{p['style_drift_normalized']:.2f}",
            "Earlier essays used": p["style_baseline_samples"],
            "Words": p["word_count"],
            "Submitted": fmt_date(p["submitted_at"]),
        }
        for p in points
        if p["student_name"] in chosen
    ]
    st.dataframe(rows, hide_index=True, width="stretch")


render()
