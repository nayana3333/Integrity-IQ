"""Model: how the course's risk model weighs signals, and retraining from verdicts."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from api_client import ApiError
from components import SIGNAL_LABELS
from state import flash, get_client, require_course
from theme import CHART_COLORS, page_header, stat_card, stat_row, style_figure


def weights_figure(status: dict) -> go.Figure:
    names = list(SIGNAL_LABELS)
    labels = [SIGNAL_LABELS[n] for n in names]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=[status["default_weights"][n] for n in names],
            name="Defaults",
            orientation="h",
            marker_color=CHART_COLORS[0],
            width=0.32,
            hovertemplate="%{y}<br>default weight %{x:.2f}<extra></extra>",
        )
    )
    if status["calibrated"]:
        fig.add_trace(
            go.Bar(
                y=labels,
                x=[status["weights"][n] for n in names],
                name="Learned for this course",
                orientation="h",
                marker_color=CHART_COLORS[1],
                width=0.32,
                hovertemplate="%{y}<br>learned weight %{x:.2f}<extra></extra>",
            )
        )
    style_figure(fig, height=300)
    fig.update_layout(barmode="group", bargap=0.35)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Weight (higher = trusted more)", rangemode="tozero")
    return fig


def retrain_panel(client, course: dict, status: dict) -> None:
    labeled, needed = status["n_labeled"], status["labels_needed"]
    st.progress(
        min(labeled / needed, 1.0),
        text=f"{labeled} of {needed} verdicts needed before this course can retrain"
        if labeled < needed
        else f"{labeled} verdicts collected - enough to retrain",
    )
    if labeled < needed:
        st.caption("Confirm or dismiss flagged submissions on the Submissions page to teach the model.")
    elif st.button("Retrain on my verdicts", type="primary", icon=":material/model_training:"):
        with st.spinner("Fitting weights…"):
            try:
                result = client.retrain(course["id"])
            except ApiError as exc:
                st.error(str(exc))
                return
        st.session_state["last_retrain"] = (course["id"], result)
        if result["trained"]:
            flash("Model retrained.")
        st.rerun()

    saved = st.session_state.get("last_retrain")
    if not saved or saved[0] != course["id"]:
        return
    result = saved[1]
    if not result["trained"]:
        st.warning(result.get("reason") or "Not enough varied verdicts to retrain yet.")
        return
    st.success(
        f"Retrained on {result['n_samples']} verdicts "
        f"({result['n_confirmed']} confirmed, {result['n_false_positive']} false positives)."
    )
    before, after = result.get("previous_weights") or {}, result["learned_weights"]
    st.dataframe(
        [
            {"Signal": SIGNAL_LABELS[n], "Before": f"{before.get(n, 0.0):.2f}", "After": f"{after[n]:.2f}"}
            for n in SIGNAL_LABELS
        ],
        hide_index=True,
        width="stretch",
    )


def render() -> None:
    client = get_client()
    course = require_course()
    page_header("Risk model", f"{course['code']} — how the four signals are weighed for this course.")
    status = client.model_status(course["id"])

    stat_row(
        [
            stat_card(
                "Weights",
                "Learned" if status["calibrated"] else "Defaults",
                f"fit on {status['n_training_samples']} verdicts"
                if status["calibrated"]
                else "not yet tuned to this course",
            ),
            stat_card("Verdicts given", str(status["n_labeled"]), f"{status['labels_needed']} needed to retrain"),
            stat_card("Confirmed", str(status["n_confirmed"]), f"at least {status['min_per_class']} per kind needed"),
            stat_card(
                "False positives",
                str(status["n_false_positive"]),
                f"at least {status['min_per_class']} per kind needed",
            ),
        ]
    )

    chart, panel = st.columns([6, 5], gap="large")
    with chart:
        st.markdown("##### Signal weights")
        st.plotly_chart(weights_figure(status), width="stretch", config={"displayModeBar": False})
    with panel:
        st.markdown("##### Retrain")
        retrain_panel(client, course, status)

    with st.expander("How the score is computed"):
        st.markdown(
            "Every submission yields four numbers between 0 and 1 - similarity to peers, share of text matched, "
            "AI-text likelihood and style break. The risk score is a **logistic blend**:\n\n"
            "`risk = sigmoid(bias + Σ weight × signal)`\n\n"
            "Severity bands: **low** < 30%, **medium** 30-60%, **high** 60-85%, **critical** ≥ 85%.\n\n"
            "Retraining fits the weights to your confirmed / false-positive verdicts. Weights can never go negative "
            "(more evidence can never lower the risk) and each kind of verdict is needed at least "
            f"{status['min_per_class']} times so the model does not just learn one answer."
        )


render()
