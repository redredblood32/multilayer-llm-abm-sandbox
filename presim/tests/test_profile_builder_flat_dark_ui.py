from __future__ import annotations

import ast
from pathlib import Path


PRESIM_ROOT = Path(__file__).resolve().parents[1]
PROFILE_BUILDER_UI = (
    PRESIM_ROOT / "pre_simulation" / "profile_builder" / "ui.py"
)


def _source() -> str:
    return PROFILE_BUILDER_UI.read_text(encoding="utf-8")


def _literal_assignment(name: str) -> str:
    tree = ast.parse(_source())
    node = next(
        item
        for item in tree.body
        if (
            isinstance(item, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == name
                for target in item.targets
            )
        )
        or (
            isinstance(item, ast.AnnAssign)
            and isinstance(item.target, ast.Name)
            and item.target.id == name
        )
    )
    value = ast.literal_eval(node.value)
    assert isinstance(value, str)
    return value


def _function_source(name: str) -> str:
    source = _source()
    tree = ast.parse(source)
    node = next(
        item
        for item in tree.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and item.name == name
    )
    return ast.get_source_segment(source, node) or ""


def test_flat_dark_css_is_page_scoped_and_mounted() -> None:
    css = _literal_assignment("PROFILE_BUILDER_FLAT_DARK_CSS")
    theme_renderer = _function_source("_render_profile_builder_flat_dark_theme")
    app_renderer = _function_source("render_app")

    assert ".stApp:has(.profile-builder-flat-page-marker)" in css
    assert "profile-builder-flat-page-marker" in theme_renderer
    assert "unsafe_allow_html=True" in theme_renderer
    assert "_render_profile_builder_flat_dark_theme()" in app_renderer
    assert ".stApp {" not in css


def test_flat_dark_css_uses_the_canonical_visual_contract() -> None:
    css = _literal_assignment("PROFILE_BUILDER_FLAT_DARK_CSS")
    required_tokens = (
        "--profile-flat-bg: #000000",
        "--profile-flat-surface: #050505",
        "--profile-flat-raised: #090909",
        "--profile-flat-border: #242424",
        "--profile-flat-border-strong: #343434",
        "--profile-flat-text: #f5f5f5",
        "--profile-flat-soft: #c8c8c8",
        "--profile-flat-muted: #8d8d8d",
        "--profile-flat-accent: #8fb7ff",
        "border-radius: 2px",
        "box-shadow: none",
        "outline: 2px solid var(--profile-flat-accent)",
        "background: var(--profile-flat-text)",
        "background: #141414",
    )
    for token in required_tokens:
        assert token in css

    lowered = css.casefold()
    assert "gradient" not in lowered
    assert "backdrop-filter" not in lowered
    assert "#ff4b4b" not in lowered


def test_flat_dark_css_covers_profile_builder_native_states() -> None:
    css = _literal_assignment("PROFILE_BUILDER_FLAT_DARK_CSS")
    required_selectors = (
        'section[data-testid="stSidebar"]',
        'div[data-testid="stVerticalBlockBorderWrapper"]',
        'div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"]',
        'div[data-testid="stButton"] button:hover',
        'div[data-testid="stButton"] button:disabled',
        'section[data-testid="stFileUploaderDropzone"]',
        '[data-testid="stDataFrame"]',
        '[data-testid="stDataFrameResizable"]',
        '[data-testid="stDataEditor"]',
        '[data-testid="stMetric"]',
        '[data-testid="stBadge"]',
        '[data-testid="stAlert"]',
        'button[role="tab"][aria-selected="true"]',
        'button[role="switch"][aria-checked="true"]',
        '[data-testid="stSliderThumbValue"]',
        '[data-testid="stElementToolbarButtonContainer"]',
        ".mp-run-card",
    )
    for selector in required_selectors:
        assert selector in css


def test_flat_dark_css_does_not_target_charts_or_change_responsive_layout() -> None:
    css = _literal_assignment("PROFILE_BUILDER_FLAT_DARK_CSS").casefold()

    assert "plotly" not in css
    assert "stplotlychart" not in css
    assert ".js-plotly-plot" not in css
    assert "@media" not in css
    assert "grid-template" not in css
    assert "flex-wrap" not in css


def test_active_profile_builder_sidebar_item_is_pale_with_dark_text() -> None:
    css = _literal_assignment("PROFILE_BUILDER_FLAT_DARK_CSS")

    assert '[data-testid="stSidebarNav"] a[aria-current="page"] {' in css
    assert "background: var(--profile-flat-text);" in css
    assert '[data-testid="stSidebarNav"] a[aria-current="page"] p' in css
    assert "color: #000000 !important;" in css
