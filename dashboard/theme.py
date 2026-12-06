"""Design system for the IntegrityIQ dashboard.

Streamlit's default widgets are functional but generic, so this module layers a
small design system on top (colour tokens, cards, badges) through one CSS
injection plus a few HTML snippet builders - rather than fighting widgets one
by one.

Colours: the dark surface values here mirror `.streamlit/config.toml` (which
themes Streamlit's own widgets); the severity colours are a fixed status
palette so a "critical" red never doubles as a data-series colour. Charts use
`CHART_COLORS`, a categorical order validated for colour-blind separation on
this dark surface.

**Security note:** every `*_html` builder here escapes its text arguments.
Student names, file names and essay passages are untrusted input and are
rendered with `unsafe_allow_html=True`, so they must never reach the page raw.
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / "assets"

# severity -> (colour, glyph). The glyph + label mean colour is never the only cue.
SEVERITY_STYLE = {
    "low": ("#0aac23", "✓"),
    "medium": ("#fbb315", "!"),
    "high": ("#f18a59", "▲"),
    "critical": ("#dc3c3d", "✕"),
}
SEVERITY_ORDER = ["low", "medium", "high", "critical"]
_NEUTRAL = ("#9ca3af", "–")

# categorical series order (validated: adjacent colour-blind separation on the dark surface)
CHART_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

SURFACE = "#141922"
TEXT_DIM = "#9099ab"
GRID = "rgba(255,255,255,0.07)"


def esc(value: object) -> str:
    """HTML-escape any value (use for everything user-supplied)."""
    return html.escape(str(value), quote=True)


def inject_css(*, hide_sidebar: bool = False) -> None:
    hide = (
        'section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }'
        if hide_sidebar
        else ""
    )
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {{
            --iq-bg: #0b0e14;
            --iq-surface: #141922;
            --iq-surface-2: #1a2029;
            --iq-border: rgba(255,255,255,0.08);
            --iq-border-strong: rgba(255,255,255,0.14);
            --iq-text: #e6e8ee;
            --iq-text-dim: #9099ab;
            --iq-text-faint: #7a8498;
            --iq-primary: #6366f1;
            --iq-primary-dim: #4f52d6;
            --iq-radius-sm: 8px;
            --iq-radius: 12px;
            --iq-shadow: 0 1px 2px rgba(0,0,0,0.24), 0 8px 24px -12px rgba(0,0,0,0.5);
        }}
        html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
        code, .iq-mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}

        .stApp {{ background: var(--iq-bg); }}
        header[data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{ padding-top: 2.25rem; max-width: 1180px; }}
        {hide}

        section[data-testid="stSidebar"] {{ background: var(--iq-surface); border-right: 1px solid var(--iq-border); }}
        h1, h2, h3, h4 {{ font-weight: 700 !important; letter-spacing: -0.02em; }}
        h3 {{ font-size: 1.1rem !important; }}

        /* Buttons */
        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
            border-radius: var(--iq-radius-sm); font-weight: 600;
            border: 1px solid var(--iq-border-strong);
            transition: transform 0.06s ease, border-color 0.15s ease;
        }}
        .stButton > button:hover, .stFormSubmitButton > button:hover {{ border-color: var(--iq-primary); transform: translateY(-1px); }}
        button[kind="primary"], button[kind="primaryFormSubmit"] {{ background: var(--iq-primary) !important; border-color: var(--iq-primary) !important; }}
        button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {{ background: var(--iq-primary-dim) !important; }}

        /* Inputs */
        .stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div {{
            border-radius: var(--iq-radius-sm) !important;
            background: var(--iq-surface-2) !important;
            border: 1px solid var(--iq-border-strong) !important;
        }}

        /* Bordered containers, expanders and the uploader -> cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: var(--iq-radius) !important; border-color: var(--iq-border) !important; background: var(--iq-surface); }}
        div[data-testid="stExpander"] {{ border-radius: var(--iq-radius) !important; border-color: var(--iq-border) !important; background: var(--iq-surface); overflow: hidden; }}
        div[data-testid="stExpander"] summary {{ padding: 0.8rem 1rem !important; font-weight: 500; }}
        [data-testid="stFileUploaderDropzone"] {{ background: var(--iq-surface-2) !important; border: 1.5px dashed var(--iq-border-strong) !important; border-radius: var(--iq-radius) !important; }}
        div[data-testid="stDataFrame"] {{ border: 1px solid var(--iq-border); border-radius: var(--iq-radius); overflow: hidden; }}
        hr {{ border-color: var(--iq-border) !important; }}

        /* ---- custom components ---- */
        .iq-page-title {{ font-size: 1.7rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.15; margin: 0; }}
        .iq-page-sub {{ color: var(--iq-text-dim); font-size: 0.92rem; margin: 4px 0 0 0; }}
        .iq-page-head {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 1.25rem; }}

        .iq-chip {{
            display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
            background: var(--iq-surface-2); border: 1px solid var(--iq-border-strong);
            border-radius: 999px; padding: 4px 11px; font-size: 0.78rem; color: var(--iq-text-dim);
        }}
        .iq-chip b {{ color: var(--iq-text); font-weight: 600; }}
        .iq-chip.warn {{ border-color: rgba(251,179,21,0.5); color: #fbb315; }}
        .iq-chip.ok {{ border-color: rgba(10,172,35,0.5); }}
        .iq-chips {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 0.25rem 0 0.5rem 0; }}

        .iq-badge {{
            display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
            border: 1px solid currentColor; white-space: nowrap;
        }}

        .iq-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 0.5rem 0 1rem 0; }}
        .iq-stat {{ background: var(--iq-surface); border: 1px solid var(--iq-border); border-radius: var(--iq-radius); padding: 14px 16px; }}
        .iq-stat-label {{ font-size: 0.72rem; color: var(--iq-text-faint); font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; }}
        .iq-stat-value {{ font-size: 1.65rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2; }}
        .iq-stat-sub {{ font-size: 0.78rem; color: var(--iq-text-dim); margin-top: 3px; }}

        .iq-panel {{
            background: var(--iq-surface-2); border: 1px solid var(--iq-border); border-left: 3px solid var(--iq-primary);
            border-radius: var(--iq-radius); padding: 14px 18px; margin: 0.5rem 0 1rem 0; line-height: 1.6;
        }}
        .iq-panel-label {{ font-size: 0.72rem; font-weight: 700; color: #a5a8ff; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; display: flex; justify-content: space-between; gap: 8px; }}

        .iq-diff-label {{ font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--iq-text-faint); margin-bottom: 6px; }}
        .iq-diff-text {{ background: var(--iq-surface-2); border: 1px solid var(--iq-border); border-radius: var(--iq-radius-sm); padding: 10px 12px; font-size: 0.87rem; line-height: 1.55; color: var(--iq-text-dim); }}

        .iq-empty {{ text-align: center; padding: 2.5rem 1rem; margin-bottom: 1rem; color: var(--iq-text-dim); border: 1px dashed var(--iq-border-strong); border-radius: var(--iq-radius); }}
        .iq-empty .iq-empty-icon {{ font-size: 2rem; margin-bottom: 6px; }}

        .iq-queue-row {{ display: flex; align-items: center; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--iq-border); }}
        .iq-queue-row:last-child {{ border-bottom: none; }}
        .iq-queue-main {{ flex: 1; min-width: 0; }}
        .iq-queue-title {{ font-weight: 600; font-size: 0.92rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .iq-queue-sub {{ font-size: 0.78rem; color: var(--iq-text-dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .iq-queue-risk {{ font-weight: 800; font-size: 1.05rem; min-width: 44px; text-align: right; }}

        /* auth */
        .iq-auth-brand {{ text-align: center; margin: 4vh 0 1.5rem 0; }}
        .iq-mark {{ width: 56px; height: 56px; border-radius: 15px; margin: 0 auto 14px auto; background: linear-gradient(145deg, var(--iq-primary), #8b5cf6);
            display: flex; align-items: center; justify-content: center; font-size: 28px; box-shadow: 0 8px 24px -6px rgba(99,102,241,0.55); }}
        .iq-auth-brand h1 {{ font-size: 1.7rem !important; margin: 0 !important; }}
        .iq-auth-brand p {{ color: var(--iq-text-dim); font-size: 0.92rem; margin-top: 4px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(severity: str | None) -> str:
    color, glyph = SEVERITY_STYLE.get(severity or "", _NEUTRAL)
    label = esc(severity or "n/a").upper()
    return (
        f'<span class="iq-badge" style="color:{color}; background:{color}1f;">'
        f'<span aria-hidden="true">{glyph}</span>{label}</span>'
    )


def stat_card(label: str, value: str, sub: str = "", *, value_html: bool = False) -> str:
    """`value` is escaped unless `value_html` is set (used for severity badges)."""
    shown = value if value_html else esc(value)
    sub_html = f'<div class="iq-stat-sub">{esc(sub)}</div>' if sub else ""
    return (
        f'<div class="iq-stat"><div class="iq-stat-label">{esc(label)}</div>'
        f'<div class="iq-stat-value">{shown}</div>{sub_html}</div>'
    )


def stat_row(cards: list[str]) -> None:
    st.markdown(f'<div class="iq-stats">{"".join(cards)}</div>', unsafe_allow_html=True)


def chip(label: str, value: str = "", kind: str = "") -> str:
    inner = f"{esc(label)} <b>{esc(value)}</b>" if value else esc(label)
    return f'<span class="iq-chip {kind}">{inner}</span>'


def chips(items: list[str]) -> None:
    st.markdown(f'<div class="iq-chips">{"".join(items)}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", right_html: str = "") -> None:
    sub = f'<p class="iq-page-sub">{esc(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="iq-page-head"><div><h1 class="iq-page-title">{esc(title)}</h1>{sub}</div>'
        f"<div>{right_html}</div></div>",
        unsafe_allow_html=True,
    )


def empty_state(icon: str, text: str) -> None:
    st.markdown(
        f'<div class="iq-empty"><div class="iq-empty-icon">{icon}</div>{esc(text)}</div>',
        unsafe_allow_html=True,
    )


def style_figure(fig, *, height: int = 300):
    """Apply the shared dark, minimal Plotly look (recessive grid, no chart junk)."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": TEXT_DIM, "size": 12},
        margin={"l": 8, "r": 8, "t": 40, "b": 8},
        legend={"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "x": 0, "y": 1.12, "yanchor": "bottom"},
        hoverlabel={"bgcolor": "#0b0e14", "font": {"family": "Inter, sans-serif", "color": "#e6e8ee"}},
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig
