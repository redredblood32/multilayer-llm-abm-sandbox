"""Canonical page registry for the Reflection Engine Streamlit app."""

from __future__ import annotations

from pathlib import Path

import streamlit as st


UI_ROOT = Path(__file__).resolve().parent
NAVIGATION_SECTION = "Reflection Engine"
NAV_ITEMS = (
    ("reflection_landing.py", "Start Reflection", True),
    ("pages/reflection_dashboard.py", "Reflection Dashboard", False),
    ("pages/3_report.py", "Export", False),
)


def build_navigation_pages() -> dict[str, list[st.Page]]:
    """Return the single native sidebar section in its fixed display order."""

    return {
        NAVIGATION_SECTION: [
            st.Page(
                UI_ROOT / source,
                title=label,
                default=is_default,
            )
            for source, label, is_default in NAV_ITEMS
        ]
    }


def register_cold_route():
    """Replace Streamlit's initial directory scan on a server's first deep link."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    ctx = get_script_run_ctx()
    if not ctx or Path(ctx.main_script_path).resolve() != UI_ROOT / "app.py":
        return
    if any(info.get("script_path") == ctx.main_script_path for info in ctx.pages_manager.get_pages().values()):
        page = st.navigation(build_navigation_pages(), position="sidebar", expanded=True)
        if page.url_path == "":
            st.switch_page(page)
