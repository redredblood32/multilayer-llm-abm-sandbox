"""Canonical Streamlit entry point for the Reflection Engine UI."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st


UI_ROOT = Path(__file__).resolve().parent
if str(UI_ROOT) not in sys.path:
    sys.path.insert(0, str(UI_ROOT))

from navigation import build_navigation_pages


# Reflection_engine_UI -> reflection_engine -> repo root
_LOGO_PATH = Path(__file__).resolve().parents[2] / "logo.jpeg"
if _LOGO_PATH.is_file():
    st.set_page_config(page_icon=str(_LOGO_PATH))


st.navigation(
    build_navigation_pages(),
    position="sidebar",
    expanded=True,
).run()
