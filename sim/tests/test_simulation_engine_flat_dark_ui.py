from __future__ import annotations

import ast
import re
from pathlib import Path


INTERFACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "simulation_engine"
    / "interface_designs"
    / "interface_v0.0004_1.py"
)


def _interface_source() -> str:
    return INTERFACE_PATH.read_text(encoding="utf-8")


def _flat_dark_css() -> str:
    source = _interface_source()
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name)
            and target.id == "SIMULATION_ENGINE_FLAT_DARK_CSS"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("Simulation Engine flat-dark CSS constant is missing")


def test_flat_dark_css_is_page_scoped_and_mounted() -> None:
    source = _interface_source()
    css = _flat_dark_css()

    assert ".stApp:has(.simulation-engine-flat-page-marker)" in css
    assert "body:has(.simulation-engine-flat-page-marker)" in css
    assert 'class="simulation-engine-flat-page-marker"' in source
    assert "+ SIMULATION_ENGINE_FLAT_DARK_CSS" in source


def test_flat_dark_css_uses_the_canonical_visual_contract() -> None:
    css = _flat_dark_css()

    for declaration in (
        "--sim-flat-bg: #000000",
        "--sim-flat-surface: #050505",
        "--sim-flat-raised: #090909",
        "--sim-flat-border: #242424",
        "--sim-flat-border-strong: #343434",
        "--sim-flat-text: #f5f5f5",
        "--sim-flat-soft: #c8c8c8",
        "--sim-flat-muted: #8d8d8d",
        "--sim-flat-accent: #8fb7ff",
        "border-radius: 2px",
        "background: #f5f5f5",
        "background: #141414",
        "outline: 2px solid var(--sim-flat-accent)",
    ):
        assert declaration in css

    assert "linear-gradient" not in css
    assert "radial-gradient" not in css
    assert "#ff4b4b" not in css.casefold()
    shadow_values = re.findall(r"box-shadow\s*:\s*([^;]+);", css)
    assert shadow_values
    assert {value.strip() for value in shadow_values} == {"none"}


def test_flat_dark_css_covers_native_widget_states_only() -> None:
    css = _flat_dark_css()

    for selector in (
        'div[data-testid="stButton"] button',
        'div[data-testid="stFormSubmitButton"] button',
        'button:disabled',
        'button:focus-visible',
        'div[data-baseweb="select"] > div',
        '[data-testid="stCheckbox"]',
        'button[role="switch"]',
        'div[data-baseweb="slider"] [role="slider"]',
        'div[data-testid="stDataFrame"]',
        '[data-testid="stAlert"]',
        '[data-testid="stBadge"]',
        '[data-testid="stDialog"] [role="dialog"]',
        '[role="dialog"] div[data-testid="stTextInputRootElement"]',
        '[role="dialog"] div[data-testid="stFormSubmitButton"] button',
        '[data-testid="stToast"]',
    ):
        assert selector in css

    for excluded_custom_surface in (
        ".mp-",
        ".sim-loop-config",
        ".js-plotly",
        ".mermaid",
    ):
        assert excluded_custom_surface not in css


def test_lifecycle_exposure_workspace_stacks_on_narrow_screens() -> None:
    source = _interface_source()

    assert "@media (max-width: 700px)" in source
    assert ".st-key-lifecycle_exposure_workspace" in source
    assert '>[data-testid="stHorizontalBlock"]' in source.replace(" ", "")
    assert "flex-direction: column" in source


def test_llm_provider_and_role_workspace_stacks_on_narrow_screens() -> None:
    source = _interface_source()

    assert "@media (max-width: 700px)" in source
    assert ".st-key-sim_engine_llm_split" in source
    assert '>[data-testid="stHorizontalBlock"]' in source.replace(" ", "")
    assert "flex-direction: column" in source
