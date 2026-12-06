"""IntegrityIQ instructor dashboard - app shell.

A deliberately thin Streamlit client over the FastAPI backend: it holds no
detection logic, it only calls the API (see `api_client.py`) and renders the
results. The shell handles three cross-cutting concerns - waking a sleeping
API, authentication, and course selection - then hands over to one of the
pages in `views/`.

Run with:  streamlit run dashboard/app.py   (API_BASE_URL points at the API)
"""

from __future__ import annotations

import streamlit as st
from api_client import ApiError, ApiUnavailable, AuthExpired
from components import course_dialog
from state import API_BASE_URL, get_client, select_course, show_flash
from theme import ASSETS, esc, inject_css

st.set_page_config(page_title="IntegrityIQ", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

PAGES = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/analyze.py", title="Analyze", icon=":material/upload_file:"),
    st.Page("views/submissions.py", title="Submissions", icon=":material/fact_check:"),
    st.Page("views/style_trends.py", title="Style trends", icon=":material/show_chart:"),
    st.Page("views/model.py", title="Risk model", icon=":material/tune:"),
]


def brand_block(subtitle: str) -> None:
    st.markdown(
        f'<div class="iq-auth-brand"><div class="iq-mark">🛡️</div><h1>IntegrityIQ</h1><p>{esc(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def logout(notice: str | None = None) -> None:
    st.session_state.clear()
    if notice:
        st.session_state["_auth_notice"] = notice
    st.rerun()


def ensure_api_ready(client) -> bool:
    """Free-tier hosts sleep when idle; wait for the API instead of failing with a stack trace."""
    if st.session_state.get("api_ready"):
        return True
    if client.is_up():
        st.session_state["api_ready"] = True
        return True

    _, centre, _ = st.columns([1, 2, 1])
    with centre:
        brand_block("Connecting to the server…")
        with st.status("Waking the IntegrityIQ API…", expanded=True) as status:
            note = st.empty()
            note.write("Free hosting puts the server to sleep when idle - this usually takes under a minute.")
            ready = client.wake(timeout=100, on_tick=lambda left: note.write(f"Still starting… (up to {left}s more)"))
            if ready:
                status.update(label="Connected", state="complete")
            else:
                status.update(label="Could not connect", state="error")
        if ready:
            st.session_state["api_ready"] = True
            st.rerun()
        st.error(f"The API at {API_BASE_URL} is not responding.")
        st.button("Try again", type="primary", on_click=st.rerun)
    return False


def auth_screen(client) -> None:
    _, centre, _ = st.columns([1, 1.5, 1])
    with centre:
        brand_block("Adaptive academic-integrity assistant")
        if notice := st.session_state.pop("_auth_notice", None):
            st.info(notice)
        with st.container(border=True):
            login_tab, register_tab = st.tabs(["Log in", "Create account"])
            with login_tab, st.form("login_form", border=False):
                email = st.text_input("Email", placeholder="you@school.edu")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Log in", type="primary", width="stretch")
            if submitted:
                _sign_in(client, email.strip(), password)
            with register_tab, st.form("register_form", border=False):
                name = st.text_input("Name", placeholder="Jane Doe")
                new_email = st.text_input("Email", key="register_email", placeholder="you@school.edu")
                new_password = st.text_input(
                    "Password", type="password", key="register_password", help="At least 8 characters."
                )
                created = st.form_submit_button("Create account", type="primary", width="stretch")
            if created:
                try:
                    client.register(name.strip(), new_email.strip(), new_password)
                except ApiError as exc:
                    st.error(str(exc))
                else:
                    _sign_in(client, new_email.strip(), new_password)


def _sign_in(client, email: str, password: str) -> None:
    if not email or not password:
        st.error("Enter your email and password.")
        return
    try:
        token = client.login(email, password)
    except ApiError as exc:
        st.error(str(exc))
        return
    st.session_state["token"] = token
    st.session_state["email"] = email
    st.rerun()


def sidebar(client) -> None:
    courses = client.courses()
    with st.sidebar:
        st.markdown("**Course**")
        if courses:
            ids = [c["id"] for c in courses]
            wanted = st.session_state.get("course_id")
            chosen = st.selectbox(
                "Course",
                courses,
                index=ids.index(wanted) if wanted in ids else 0,
                format_func=lambda c: f"{c['code']} — {c['name']}",
                label_visibility="collapsed",
            )
            if chosen["id"] != wanted:
                select_course(chosen["id"])
            st.session_state["course"] = chosen
        else:
            st.session_state["course"] = None
            st.caption("No courses yet.")
        if st.button("New course", icon=":material/add:", width="stretch"):
            course_dialog(client)
        st.divider()
        # A zero-width space after "@" stops Streamlit's markdown from auto-linking the address.
        shown = esc(st.session_state.get("email", "")).replace("@", "@\u200b")
        st.markdown(f'<span class="iq-chip">{shown}</span>', unsafe_allow_html=True)
        if st.button("Log out", icon=":material/logout:", width="stretch"):
            logout()


def main() -> None:
    client = get_client()
    logged_in = bool(st.session_state.get("token"))
    inject_css(hide_sidebar=not logged_in)
    st.logo(str(ASSETS / "logo.svg"), size="large")

    if not ensure_api_ready(client):
        return
    if not logged_in:
        auth_screen(client)
        return

    try:
        sidebar(client)
        show_flash()
        st.navigation(PAGES).run()
    except AuthExpired:
        logout("Your session expired - please log in again.")
    except ApiUnavailable:
        st.session_state["api_ready"] = False
        st.error("Lost the connection to the API. It may be restarting.")
        st.button("Reconnect", type="primary", on_click=st.rerun)
    except ApiError as exc:
        st.error(f"Something went wrong: {exc}")


main()
