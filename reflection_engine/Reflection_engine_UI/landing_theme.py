"""Page-scoped flat dark styling for Start Reflection.

Keep shared widgets and progress presenters unchanged: this theme is active only
while the landing marker is present, including for body-mounted select menus.
"""

import streamlit as st


_PAGE = ".stApp:has(.reflection-landing-marker)"
_PORTAL = "body:has(.reflection-landing-marker)"

LANDING_CSS = """
<style>
SCOPE {
    --flat-bg: #000000;
    --flat-surface: #050505;
    --flat-raised: #090909;
    --flat-border: #242424;
    --flat-border-strong: #343434;
    --flat-text: #f5f5f5;
    --flat-soft: #c8c8c8;
    --flat-muted: #8d8d8d;
    --flat-accent: #8fb7ff;
    background: var(--flat-bg); color: var(--flat-text);
    color-scheme: dark;
}
SCOPE header[data-testid="stHeader"],
SCOPE section[data-testid="stSidebar"],
SCOPE [data-testid="stAppViewContainer"],
SCOPE [data-testid="stMain"] {
    background: var(--flat-bg); color: var(--flat-text);
}
SCOPE section[data-testid="stSidebar"] { border-right: 1px solid var(--flat-border); }
SCOPE .block-container {
    max-width: none; padding-top: 4.5rem; padding-bottom: 3.25rem;
}
SCOPE [data-testid="stElementContainer"]:has(.reflection-landing-marker) { display: none; }
SCOPE h1 {
    color: var(--flat-text); font-size: 1.5rem; font-weight: 650;
    letter-spacing: -.02em; line-height: 1.2; padding-bottom: .35rem;
}
SCOPE h3 { font-size: 1rem; font-weight: 650; line-height: 1.4; }
SCOPE h4 { font-size: .78rem; font-weight: 650; color: var(--flat-soft); }
SCOPE [data-testid="stCaptionContainer"] {
    color: var(--flat-muted); font-size: .8rem; line-height: 1.6;
}
SCOPE [data-testid="stMarkdownContainer"],
SCOPE [data-testid="stCaptionContainer"] { overflow-wrap: anywhere; }
SCOPE hr { border-color: var(--flat-border); margin: .8rem 0; }
SCOPE .st-key-reflection_landing_setup,
SCOPE .st-key-reflection_landing_history { min-width: 0; }
SCOPE .st-key-reflection_landing_history {
    border-left: 1px solid var(--flat-border); padding-left: 1.35rem;
}
SCOPE [data-testid="stVerticalBlockBorderWrapper"],
SCOPE [class*="st-key-reflection_landing_saved_"],
SCOPE [class*="st-key-reflection_landing_execution_"],
SCOPE [class*="st-key-reflection_landing_live_"],
SCOPE [data-testid="stExpander"],
SCOPE details {
    border-color: var(--flat-border); border-radius: 2px;
    background: var(--flat-surface); box-shadow: none;
}
SCOPE [data-testid="stExpander"] summary {
    border-radius: 2px; background: var(--flat-raised); color: var(--flat-soft);
}
SCOPE [data-testid="stExpander"] summary:hover { color: var(--flat-text); }
SCOPE [data-testid="stTextInput"] label p,
SCOPE [data-testid="stNumberInput"] label p,
SCOPE [data-testid="stSelectbox"] label p,
SCOPE [data-testid="stMultiSelect"] label p,
SCOPE [data-testid="stSlider"] label p,
SCOPE [data-testid="stFileUploader"] label p {
    color: var(--flat-muted); font-size: .64rem; font-weight: 750;
    letter-spacing: .06em; text-transform: uppercase;
}
SCOPE [data-baseweb="input"],
SCOPE [data-baseweb="base-input"],
SCOPE [data-baseweb="select"] > div,
SCOPE [data-testid="stTextInputRootElement"],
SCOPE [data-testid="stNumberInputContainer"],
SCOPE .react-aria-ComboBox > [role="group"],
SCOPE .react-aria-NumberField > [role="group"],
SCOPE [data-testid="stNumberInput"] > div,
SCOPE textarea {
    background: var(--flat-raised); color: var(--flat-text);
    border-color: var(--flat-border-strong); border-radius: 2px; box-shadow: none;
}
SCOPE input, SCOPE textarea { color: var(--flat-text); caret-color: var(--flat-accent); }
SCOPE [data-testid="stTextInputField"], SCOPE [data-testid="stNumberInputField"],
SCOPE [role="combobox"] { background: transparent; }
SCOPE input::placeholder, SCOPE textarea::placeholder { color: var(--flat-muted); }
SCOPE input:disabled, SCOPE textarea:disabled { color: #606060; }
SCOPE [data-baseweb="input"]:focus-within,
SCOPE [data-testid="stTextInputRootElement"]:focus-within,
SCOPE [data-testid="stNumberInputContainer"]:focus-within,
SCOPE .react-aria-ComboBox > [role="group"]:focus-within,
SCOPE [data-baseweb="select"] > div:focus-within {
    border-color: var(--flat-accent); box-shadow: none;
}
SCOPE [data-baseweb="input"]:hover,
SCOPE [data-testid="stTextInputRootElement"]:hover,
SCOPE .react-aria-ComboBox > [role="group"]:hover,
SCOPE [data-baseweb="select"] > div:hover { border-color: #505050; }
SCOPE [data-testid="stNumberInputContainer"] button {
    background: transparent; color: var(--flat-soft); border-radius: 2px; box-shadow: none;
}
SCOPE [data-testid="stNumberInputContainer"] button:hover {
    background: #171717; color: var(--flat-text);
}
SCOPE [data-testid="stNumberInputContainer"] button:disabled { color: #606060; }
/* Native slider positions and value labels carry the value; keep its rail flat. */
SCOPE [data-testid="stSlider"] [role="group"] > [data-orientation="horizontal"] > div:first-child {
    background: var(--flat-border-strong); border-radius: 2px; box-shadow: none;
}
SCOPE [data-testid="stSlider"] [role="group"] > [data-orientation="horizontal"] > div[data-rac] {
    background: var(--flat-accent); box-shadow: none;
}
SCOPE [data-testid="stSliderThumbValue"] { color: var(--flat-accent); }
SCOPE [data-testid="stSlider"] div[data-rac]:has(> div > input:focus-visible) {
    outline: 2px solid var(--flat-accent); outline-offset: 3px;
}
SCOPE input[type="checkbox"], SCOPE input[type="radio"] { accent-color: var(--flat-accent); }
SCOPE [data-testid="stFileUploaderDropzone"] {
    border: 1px dashed var(--flat-border-strong); border-radius: 2px;
    background: var(--flat-raised); color: var(--flat-soft);
    box-shadow: none; padding: 1rem;
}
SCOPE [data-testid="stFileUploaderFile"] {
    background: var(--flat-surface); border-radius: 2px;
}
SCOPE [data-testid="stButton"] button,
SCOPE [data-testid="stFormSubmitButton"] button,
SCOPE [data-testid="stDownloadButton"] button,
SCOPE [data-testid="stFileUploaderDropzone"] button {
    min-height: 2.35rem; border: 1px solid var(--flat-text); border-radius: 2px;
    background: var(--flat-text); color: #000000; box-shadow: none;
    font-size: .74rem; font-weight: 780;
}
SCOPE [data-testid="stButton"] button:hover,
SCOPE [data-testid="stFormSubmitButton"] button:hover,
SCOPE [data-testid="stDownloadButton"] button:hover,
SCOPE [data-testid="stFileUploaderDropzone"] button:hover {
    border-color: #ffffff; background: #ffffff; color: #000000;
}
SCOPE [class*="st-key-delete_"] button,
SCOPE [class*="st-key-cancel_"] button {
    background: transparent; color: var(--flat-soft); border-color: var(--flat-border-strong);
    font-weight: 650;
}
SCOPE [class*="st-key-delete_"] button:hover,
SCOPE [class*="st-key-cancel_"] button:hover {
    background: #171717; border-color: #505050; color: var(--flat-text);
}
SCOPE [class*="st-key-confirm_delete_"] button {
    background: transparent; color: #ff9898; border-color: #734545;
}
SCOPE [class*="st-key-confirm_delete_"] button:hover {
    background: #171717; color: #ff9898; border-color: #ff9898;
}
SCOPE [data-testid="stButton"] button:disabled,
SCOPE [data-testid="stFormSubmitButton"] button:disabled,
SCOPE [data-testid="stDownloadButton"] button:disabled,
SCOPE [data-testid="stFileUploaderDropzone"] button:disabled {
    border-color: #303030; background: #141414; color: #606060; cursor: not-allowed;
}
SCOPE button:focus-visible,
SCOPE input:focus-visible,
SCOPE textarea:focus-visible,
SCOPE summary:focus-visible,
SCOPE a:focus-visible {
    outline: 2px solid var(--flat-accent); outline-offset: 2px; box-shadow: none;
}
SCOPE [role="tab"][data-focus-visible="true"] {
    outline: 2px solid var(--flat-accent); outline-offset: -2px;
}
SCOPE [role="tablist"] { border-bottom: 1px solid var(--flat-border); gap: 1rem; }
SCOPE [role="tab"] {
    background: transparent; color: var(--flat-muted); font-size: .78rem;
    border-radius: 2px; box-shadow: none; white-space: normal; height: auto; min-height: 2.5rem;
}
SCOPE [role="tab"][aria-selected="true"] { color: var(--flat-text); }
SCOPE [data-baseweb="tab-highlight"] { background: var(--flat-accent); }
SCOPE .react-aria-SelectionIndicator { background: var(--flat-accent); }
SCOPE [data-baseweb="tab-border"] { background: var(--flat-border); }
SCOPE [data-testid="stSidebarNav"] a[aria-current="page"] {
    background: #090909; color: var(--flat-text); border-radius: 2px;
}
SCOPE [data-testid="stAlert"], SCOPE [data-testid="stMetric"],
SCOPE [data-testid="stDataFrame"], SCOPE [data-testid="stJson"] {
    background: #080808; border: 1px solid var(--flat-border);
    border-radius: 2px; box-shadow: none;
}
SCOPE [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
SCOPE [data-baseweb="tag"] {
    background: var(--flat-text); color: #000000;
    border: 1px solid #d8d8d8; border-radius: 2px;
}
SCOPE [data-baseweb="tag"] span, SCOPE [data-baseweb="tag"] svg { color: #000000; }
SCOPE [data-testid="stBadge"] { border-radius: 2px; }
SCOPE .mp-run-card, SCOPE .mp-run-activity {
    background: var(--flat-surface); border: 1px solid var(--flat-border);
    border-radius: 2px; box-shadow: none;
}
SCOPE .mp-major-label, SCOPE .mp-minor-label { color: var(--flat-text); }
SCOPE .mp-description, SCOPE .mp-detail { color: var(--flat-muted); }
SCOPE .mp-spinner { border-color: var(--flat-border-strong); border-top-color: var(--flat-accent); }
SCOPE .mp-success, SCOPE .mp-check { background: #82d9bd; color: #000000; }
SCOPE .mp-waiting { background: #e2bd72; color: #000000; }
SCOPE .mp-error { background: #ff9898; color: #000000; }
SCOPE .mp-cancelled { background: #8d8d8d; color: #000000; }
/* Decision-rule setup sits inside the narrower setup column on wide screens. */
SCOPE .st-key-reflection_rule_setup { gap: .65rem; }
SCOPE .rule-source { display: grid; gap: .15rem; margin: 0 0 .45rem; overflow-wrap: anywhere; }
SCOPE .rule-source strong { color: var(--flat-soft); font-size: .84rem; font-weight: 550; }
SCOPE .rule-source span { color: var(--flat-muted); font-size: .75rem; }
/* Study design: parallel worlds builder under the source line. */
SCOPE .st-key-rule_worlds { gap: .35rem; padding: .1rem 0 .2rem .75rem; border-left: 1px solid var(--flat-border-strong); }
SCOPE .st-key-rule_worlds [data-testid="stSelectbox"] { max-width: 22rem; }
SCOPE [class*="st-key-rule_world_row_"] { column-gap: .9rem; flex-wrap: nowrap; }
/* Size the row's two element containers, not the widgets inside them, so every name field (the
   control's included) starts at the same left edge and has the same width. */
SCOPE [class*="st-key-rule_world_row_"] > :first-child { flex: 0 0 15rem; width: 15rem; min-width: 0; overflow-wrap: anywhere; }
SCOPE [class*="st-key-rule_world_row_"] > :last-child { flex: 1 1 10rem; width: auto; min-width: 6rem; }
SCOPE .rule-confirmed { display: flex; align-items: center; gap: .55rem; color: var(--flat-soft); font-size: .78rem;
  font-variant-numeric: tabular-nums; }
SCOPE .rule-confirmed code { color: var(--flat-muted); background: none; padding: 0; font-size: .74rem; }
SCOPE .rule-badge { border: 1px solid #2f5a4c; border-radius: 2px; color: #82d9bd; font-size: .7rem; font-weight: 700;
  padding: 0 .4rem; letter-spacing: .02em; }
SCOPE .rule-worlds-match { color: var(--flat-soft); font-size: .78rem; margin: .1rem 0 .15rem; }
SCOPE .rule-worlds-match strong { color: var(--flat-text); font-weight: 600; }
SCOPE .rule-worlds-match ul { margin: .25rem 0 0; padding-left: 1rem; color: #e2bd72; }
SCOPE .rule-worlds-match li { margin: .05rem 0; }
@media (max-width: 640px) {
  SCOPE [class*="st-key-rule_world_row_"] { flex-wrap: wrap; }
  SCOPE [class*="st-key-rule_world_row_"] > :first-child { flex-basis: 100%; width: 100%; }
}
SCOPE .st-key-rule_family_heading { justify-content: space-between; }
SCOPE .st-key-rule_family_heading h4 { font-size: .97rem; padding: 0; color: var(--flat-text); }
SCOPE .st-key-reflection_rule_setup [data-testid="stButtonGroup"] button,
SCOPE .st-key-reflection_rule_setup [data-testid="stPopover"] button,
SCOPE .st-key-rule_setup_actions [data-testid="stBaseButton-secondary"] {
    background: var(--flat-raised); color: var(--flat-soft); border: 1px solid var(--flat-border-strong);
    border-radius: 2px; box-shadow: none; min-height: 2.1rem;
}
SCOPE .st-key-reflection_rule_setup [data-testid="stButtonGroup"] button:hover,
SCOPE .st-key-reflection_rule_setup [data-testid="stPopover"] button:hover,
SCOPE .st-key-rule_setup_actions [data-testid="stBaseButton-secondary"]:hover {
    background: #171717; color: var(--flat-text); border-color: #505050;
}
SCOPE .st-key-reflection_rule_setup [data-testid="stButtonGroup"] button[aria-pressed="true"],
SCOPE .st-key-reflection_rule_setup [data-testid="stButtonGroup"] button[aria-checked="true"],
SCOPE .st-key-reflection_rule_setup [data-testid="stButtonGroup"] button[kind*="Active"] {
    background: #111820; color: var(--flat-accent); border-color: var(--flat-accent);
}
SCOPE .st-key-reflection_rule_setup [data-testid="stCaptionContainer"] p { color: var(--flat-soft); }
SCOPE .st-key-rule_context_row { column-gap: 1rem; align-items: end; }
SCOPE .st-key-rule_context_row [data-testid="stCheckbox"] { padding-bottom: .2rem; }
SCOPE .st-key-rule_setup_actions { border-top: 1px solid var(--flat-border); padding-top: .8rem; }
SCOPE .st-key-reflection_rule_setup [data-testid="stButtonGroup"] > div { flex-wrap: wrap; }
/* Select menus and tooltips are mounted outside .stApp by Streamlit. */
PORTAL [data-baseweb="popover"] > div,
PORTAL .react-aria-Popover,
PORTAL .react-aria-Tooltip,
PORTAL [data-baseweb="menu"], PORTAL [role="listbox"],
PORTAL [role="tooltip"] {
    background: #090909; color: #f5f5f5; border-radius: 2px;
    border-color: #343434; box-shadow: none;
}
PORTAL [role="option"] { color: #c8c8c8; background: #090909; }
PORTAL [role="option"]:hover,
PORTAL [role="option"][data-focused],
PORTAL [role="option"][aria-selected="true"] { color: #f5f5f5; background: #171717; }
@media (max-width: 899px) {
    SCOPE .block-container { padding: 4.5rem 1rem 2rem; }
    SCOPE [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .75rem; }
    SCOPE [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important; flex: 1 1 100% !important; min-width: 0;
    }
    SCOPE .st-key-reflection_landing_history {
        border-left: 0; border-top: 1px solid var(--flat-border);
        padding-left: 0; padding-top: 1rem;
    }
    SCOPE button { white-space: normal; overflow-wrap: anywhere; }
    SCOPE [data-testid="stMarkdownContainer"],
    SCOPE [data-testid="stCaptionContainer"],
    SCOPE [data-testid="stFileUploaderFileName"] { overflow-wrap: anywhere; }
    SCOPE [role="tablist"] { gap: .5rem; }
}
</style>
""".replace("SCOPE", _PAGE).replace("PORTAL", _PORTAL)


def render_landing_theme() -> None:
    """Install the theme before any visible content, including restored results."""
    st.markdown(
        "<div class='reflection-landing-marker' aria-hidden='true'></div>" + LANDING_CSS,
        unsafe_allow_html=True,
    )
