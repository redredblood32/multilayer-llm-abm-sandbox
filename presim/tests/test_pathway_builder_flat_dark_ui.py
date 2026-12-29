from __future__ import annotations

import ast
import re
from pathlib import Path


INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "pre_simulation"
    / "pathway_builder"
    / "memory_pathway_ui.py"
)


def _interface_source() -> str:
    return INTERFACE_PATH.read_text(encoding="utf-8")


def _flat_dark_css() -> str:
    tree = ast.parse(_interface_source())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name)
            and target.id == "PATHWAY_BUILDER_FLAT_DARK_CSS"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("Pathway Builder flat-dark CSS constant is missing")


def _profile_chat_history_css() -> str:
    tree = ast.parse(_interface_source())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name)
            and target.id == "PROFILE_CHAT_HISTORY_CSS"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("Profile chat history CSS constant is missing")


def _css_properties(css: str) -> list[str]:
    return [
        match.group(1)
        for match in re.finditer(r"^\s*([\w-]+)\s*:", css, flags=re.MULTILINE)
        if not match.group(1).startswith("--")
    ]


def test_flat_dark_css_is_page_scoped_and_mounted_once() -> None:
    source = _interface_source()
    css = _flat_dark_css()

    assert ".stApp:has(.pathway-builder-flat-page-marker)" in css
    assert "body:has(.pathway-builder-flat-page-marker)" in css
    assert source.count('class="pathway-builder-flat-page-marker"') == 1
    assert source.count("+ PATHWAY_BUILDER_FLAT_DARK_CSS") == 1


def test_flat_dark_css_uses_the_canonical_visual_contract() -> None:
    css = _flat_dark_css()

    for declaration in (
        "--pathway-flat-bg: #000000",
        "--pathway-flat-surface: #050505",
        "--pathway-flat-raised: #090909",
        "--pathway-flat-border: #242424",
        "--pathway-flat-border-strong: #343434",
        "--pathway-flat-text: #f5f5f5",
        "--pathway-flat-soft: #c8c8c8",
        "--pathway-flat-muted: #8d8d8d",
        "--pathway-flat-accent: #8fb7ff",
        "border-radius: 2px",
        "background: #141414",
        "outline: 2px solid var(--pathway-flat-accent)",
    ):
        assert declaration in css

    lowered = css.casefold()
    assert "linear-gradient" not in lowered
    assert "radial-gradient" not in lowered
    assert "backdrop-filter" not in lowered
    assert "#ff4b4b" not in lowered
    shadow_values = re.findall(r"box-shadow\s*:\s*([^;]+);", css)
    assert shadow_values
    assert {value.strip() for value in shadow_values} == {"none"}


def test_flat_dark_css_does_not_change_existing_geometry() -> None:
    css = _flat_dark_css()
    forbidden_properties = {
        "width",
        "height",
        "min-width",
        "max-width",
        "min-height",
        "max-height",
        "margin",
        "margin-top",
        "margin-right",
        "margin-bottom",
        "margin-left",
        "padding",
        "padding-top",
        "padding-right",
        "padding-bottom",
        "padding-left",
        "gap",
        "row-gap",
        "column-gap",
        "position",
        "top",
        "right",
        "bottom",
        "left",
        "flex",
        "flex-basis",
        "flex-grow",
        "flex-shrink",
        "grid-template-columns",
        "grid-template-rows",
        "font-size",
        "line-height",
        "letter-spacing",
        "text-transform",
        "transform",
    }

    assert not (forbidden_properties & set(_css_properties(css)))


def test_profile_chat_history_is_bounded_and_scrollable() -> None:
    source = _interface_source()
    css = _profile_chat_history_css()

    # The transcript container opts into the keyed class and stays stretched.
    assert 'key="profile_chat_history"' in source
    assert 'height="stretch"' in source
    # autoscroll is guarded for Streamlit installs older than 1.56.
    assert '"autoscroll" in inspect.signature(st.container).parameters' in source

    # The bounding CSS is mounted separately from the flat-dark constant.
    assert "st.markdown(PROFILE_CHAT_HISTORY_CSS" in source

    assert (
        ".stApp:has(.pathway-builder-flat-page-marker) .st-key-profile_chat_history"
        in css
    )
    assert "max-height: calc(100vh - 160px)" in css
    assert "overflow-y: auto" in css
    assert "scrollbar-color: #555555 #111111" in css


def test_flat_dark_css_covers_native_widget_and_overlay_states() -> None:
    css = _flat_dark_css()

    for selector in (
        'div[data-testid="stButton"] button',
        'div[data-testid="stFormSubmitButton"] button',
        'button:disabled',
        'button:focus-visible',
        '[data-testid="stSelectbox"] [role="group"]',
        '[data-testid="stTextInputRootElement"]',
        '[data-testid="stNumberInputContainer"]',
        '[data-testid="stFileUploaderDropzone"]',
        '[data-testid="stCheckbox"] button[role="switch"]',
        'label:has(input[role="switch"]) > div:first-of-type',
        '[data-testid="stSlider"] [role="slider"]',
        '[data-testid="stMetric"]',
        '[data-testid="stAlert"]',
        ".stMarkdownBadge",
        '[role="listbox"]',
        '[data-testid="stDialog"] [role="dialog"]',
        '[data-testid="stToast"]',
        ".mp-run-card",
    ):
        assert selector in css

    for low_emphasis_selector in (
        'st-key-edit_pathway_order_',
        'st-key-move_up_pathway_order_',
        'st-key-move_down_pathway_order_',
        'st-key-delete_pathway_order_',
        '[data-testid="stDataFrame"] button',
    ):
        assert low_emphasis_selector in css


def test_chart_and_graph_hosts_are_exclusion_only() -> None:
    css = _flat_dark_css()
    css_without_exclusions = re.sub(
        r":not\(\s*:has\(.*?\)\s*\)",
        "",
        css,
        flags=re.DOTALL,
    )

    for protected_token in (
        '[data-testid="stPlotlyChart"]',
        '[data-testid="stIFrame"]',
        "iframe",
        ".js-plotly-plot",
        "canvas",
    ):
        assert protected_token in css
        assert protected_token not in css_without_exclusions

    assert "svg" not in css.casefold()
    assert ".plot-container" not in css
    assert ".vis-network" not in css
    assert "[data-testid=\"stPlotlyChart\"] {" not in css
    assert "[data-testid=\"stIFrame\"] {" not in css


def test_theme_mount_does_not_modify_chart_rendering_calls() -> None:
    source = _interface_source()

    for existing_rendering_contract in (
        "st.plotly_chart(",
        "components.html(",
        'template="plotly_white"',
        "fig.update_layout(",
        "def render_graph(",
        "def _render_pathway_graph(",
    ):
        assert existing_rendering_contract in source
