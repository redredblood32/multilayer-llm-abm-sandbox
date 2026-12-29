"""Dashboard-scoped flat-dark chrome; data colours retain their existing meaning.

Custom components are isolated iframes and mirror these tokens in their CSS.
The marker also gates body-mounted menus and disappears on page navigation.
"""
import streamlit as st
from .emergence.origin import NAMES

PAGE, SURFACE, RAISED = "#000000", "#050505", "#090909"
BORDER, BORDER_STRONG = "#242424", "#343434"
INK, INK_2, MUTED = "#f5f5f5", "#c8c8c8", "#8d8d8d"

ORIGIN_COLOURS = dict(zip(NAMES, ["#A3A3A3", "#83C3FF", "#F59A56", "#74D58B", "#AC90BF"]))
FEELINGS = {"positive": "#5ACBC2", "negative": "#F08FC0", "mixed": "#A3A3A3"}
PHASES = {"white": "#D2D8D4", "yellow": "#CFB877", "red": "#C37E82", "blue": "#83A9C6"}

_PAGE = ".stApp:has(.reflection-dashboard-marker)"
_PORTAL = "body:has(.reflection-dashboard-marker)"

CSS = r"""<style>
SCOPE {
  --flat-bg:#000000; --flat-surface:#050505; --flat-raised:#090909;
  --flat-border:#242424; --flat-border-strong:#343434;
  --flat-text:#f5f5f5; --flat-soft:#c8c8c8; --flat-muted:#8d8d8d; --flat-accent:#8fb7ff;
  --page:var(--flat-bg); --surface:var(--flat-surface); --raised:var(--flat-raised);
  --border:var(--flat-border); --border-strong:var(--flat-border-strong);
  --ink:var(--flat-text); --ink-2:var(--flat-soft); --muted:var(--flat-muted);
  background:var(--page); color:var(--ink); color-scheme:dark;
}
SCOPE header[data-testid="stHeader"], SCOPE section[data-testid="stSidebar"],
SCOPE [data-testid="stAppViewContainer"], SCOPE [data-testid="stMain"] {
  background:var(--page); color:var(--ink);
}
SCOPE section[data-testid="stSidebar"] {border-right:1px solid var(--border)}
SCOPE header[data-testid="stHeader"] button,
SCOPE [data-testid="stExpandSidebarButton"],
SCOPE [data-testid="stSidebarCollapseButton"] button,
SCOPE [data-testid="stSidebarCollapsedControl"] button {color:var(--ink-2);box-shadow:none;border-radius:2px}
SCOPE header[data-testid="stHeader"] button span,
SCOPE [data-testid="stSidebarCollapseButton"] button span {color:inherit}
SCOPE [data-testid="stMainBlockContainer"] {padding:3.75rem .75rem 1rem;max-width:none}
SCOPE [data-testid="stSidebarContent"] {padding-top:.4rem}
SCOPE [data-testid="stElementContainer"]:has(.reflection-dashboard-marker) {display:none}
SCOPE h1 {font-size:22px;font-weight:650;color:var(--ink);letter-spacing:-.012em}
SCOPE [data-testid="stCaptionContainer"] {color:var(--muted)}
SCOPE [data-testid="stCaptionContainer"] p,
SCOPE [data-testid="stCaptionContainer"] [data-testid="stMarkdownContainer"] {color:var(--muted);opacity:1}
SCOPE [data-testid="stMarkdownContainer"], SCOPE [data-testid="stCaptionContainer"] {overflow-wrap:anywhere}
SCOPE hr {border-color:var(--border)}
SCOPE [data-testid="stVerticalBlockBorderWrapper"],
SCOPE [data-testid="stContainer"], SCOPE [data-testid="stExpander"],
SCOPE [data-testid="stExpander"] details {
  border-color:var(--border);border-radius:2px;box-shadow:none;
}
SCOPE [data-testid="stVerticalBlockBorderWrapper"],
SCOPE [data-testid="stContainer"][height], SCOPE [data-testid="stExpander"] details {background:var(--surface)}
/* Streamlit 1.62 renders bordered scrolling containers directly on stVerticalBlock. */
SCOPE [data-testid="stVerticalBlock"][height][overflow="auto"] {
  background:var(--surface);border-color:var(--border);border-radius:2px;box-shadow:none;
}
SCOPE [data-testid="stExpander"] summary {border-radius:2px;background:var(--raised);color:var(--ink-2)}
SCOPE [data-testid="stExpander"] summary:hover {color:var(--ink)}
SCOPE [data-testid="stWidgetLabel"] p {
  color:var(--muted);font-size:.65rem;font-weight:750;letter-spacing:.055em;text-transform:uppercase;
}
SCOPE [data-baseweb="input"], SCOPE [data-baseweb="base-input"],
SCOPE [data-baseweb="select"] > div, SCOPE [data-testid="stTextInputRootElement"],
SCOPE [data-testid="stNumberInputContainer"], SCOPE .react-aria-ComboBox > [role="group"],
SCOPE .react-aria-NumberField > [role="group"], SCOPE textarea {
  background:var(--raised);color:var(--ink);border-color:var(--border-strong);border-radius:2px;box-shadow:none;
}
SCOPE input, SCOPE textarea {color:var(--ink);caret-color:var(--flat-accent)}
SCOPE [data-testid="stTextInputField"], SCOPE [role="combobox"] {background:transparent}
SCOPE [data-baseweb="input"]:hover, SCOPE [data-baseweb="select"] > div:hover,
SCOPE .react-aria-ComboBox > [role="group"]:hover {border-color:#505050}
SCOPE [data-baseweb="input"]:focus-within, SCOPE [data-baseweb="select"] > div:focus-within,
SCOPE .react-aria-ComboBox > [role="group"]:focus-within {border-color:var(--flat-accent);box-shadow:none}
SCOPE [data-testid="stButton"] button, SCOPE [data-testid="stDownloadButton"] button,
SCOPE [data-testid="stFormSubmitButton"] button {
  min-height:2.35rem;border:1px solid var(--ink);border-radius:2px;background:var(--ink);color:#000;
  box-shadow:none;font-size:.74rem;font-weight:780;
}
SCOPE [data-testid="stButton"] button:hover, SCOPE [data-testid="stDownloadButton"] button:hover,
SCOPE [data-testid="stFormSubmitButton"] button:hover {background:#fff;border-color:#fff;color:#000}
SCOPE [data-testid="stButton"] button:disabled, SCOPE [data-testid="stDownloadButton"] button:disabled,
SCOPE [data-testid="stFormSubmitButton"] button:disabled {
  background:#141414;border-color:#303030;color:#606060;cursor:not-allowed;
}
SCOPE [data-testid="stButtonGroup"] button {
  background:var(--raised);color:var(--ink-2);border:1px solid var(--border-strong);
  border-radius:2px;box-shadow:none;padding-inline:11px;
}
SCOPE [data-testid="stButtonGroup"] button:hover {background:#171717;color:var(--ink);border-color:#505050}
SCOPE [data-testid="stButtonGroup"] button[aria-pressed="true"],
SCOPE [data-testid="stButtonGroup"] button[aria-checked="true"],
SCOPE [data-testid="stButtonGroup"] button[kind*="Active"] {background:var(--ink);color:#000;border-color:var(--ink)}
SCOPE [data-testid="stButtonGroup"] button:disabled {background:#141414;border-color:#303030;color:#606060}
SCOPE [role="tablist"] {border-bottom:1px solid var(--border);gap:1rem}
SCOPE [role="tab"] {
  background:transparent;color:var(--muted);border-radius:2px;box-shadow:none;
  font-size:.78rem;white-space:normal;min-height:2.5rem;height:auto;
}
SCOPE [role="tab"][aria-selected="true"] {color:var(--ink)}
SCOPE [data-baseweb="tab-highlight"], SCOPE .react-aria-SelectionIndicator {background:var(--flat-accent)}
SCOPE [data-baseweb="tab-border"] {background:var(--border)}
SCOPE [data-testid="stSidebarNav"] a {border-radius:2px;color:var(--ink-2)}
SCOPE [data-testid="stSidebarNav"] a:hover {background:var(--raised);color:var(--ink)}
SCOPE [data-testid="stSidebarNav"] a[aria-current="page"] {background:var(--raised);color:var(--ink)}
SCOPE [data-testid="stSidebarNav"] a span,
SCOPE [data-testid="stSidebarNav"] a [data-testid="stMarkdownContainer"],
SCOPE [data-testid="stSidebarNav"] a p {color:inherit}
SCOPE [data-testid="stSidebarNavSectionHeader"] {color:var(--muted)}
SCOPE [data-testid="stSidebarNav"] span, SCOPE [data-testid="stSidebarNav"] p {color:var(--muted)}
SCOPE [data-testid="stSidebarNav"] > ul > li > span,
SCOPE [data-testid="stSidebarNav"] header {color:var(--muted)}
SCOPE [data-testid="stPageLink"] a {border-radius:2px;color:var(--ink-2)}
SCOPE [data-testid="stPageLink"] a:hover {background:#171717;color:var(--ink)}
SCOPE [data-testid="stPageLink"] a span,
SCOPE [data-testid="stPageLink"] a [data-testid="stMarkdownContainer"],
SCOPE [data-testid="stPageLink"] a p {color:inherit}
SCOPE [data-baseweb="tag"], SCOPE .react-aria-Tag {
  background:var(--ink);color:#000;border:1px solid #d8d8d8;border-radius:2px;box-shadow:none;
}
SCOPE [data-baseweb="tag"] span, SCOPE [data-baseweb="tag"] svg,
SCOPE .react-aria-Tag button, SCOPE .react-aria-Tag span {color:#000}
SCOPE [data-testid="stAlert"], SCOPE [data-testid="stMetric"],
SCOPE [data-testid="stDataFrame"], SCOPE [data-testid="stJson"] {
  background:#080808;border:1px solid var(--border);border-radius:2px;box-shadow:none;
}
SCOPE [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {color:var(--ink-2)}
SCOPE [data-testid="stAlert"][data-baseweb] {background:#080808}
SCOPE [data-testid="stAlertContainer"] {background:#080808;color:var(--ink-2);border-radius:2px;box-shadow:none}
SCOPE [data-testid="stAlertContentInfo"] {color:var(--ink-2)}
SCOPE [data-testid="stAlertContentWarning"] {color:#e2bd72}
SCOPE [data-testid="stAlertContentError"] {color:#ff9898}
SCOPE [data-testid="stAlertContentSuccess"] {color:#82d9bd}
SCOPE input::placeholder, SCOPE textarea::placeholder {color:var(--muted);opacity:1}
SCOPE .react-aria-ComboBox button, SCOPE .react-aria-Select button,
SCOPE [data-testid="stMultiSelect"] button {color:var(--ink-2);box-shadow:none}
SCOPE [data-testid="stMetricValue"] {font-variant-numeric:tabular-nums}
SCOPE button:focus-visible, SCOPE input:focus-visible, SCOPE textarea:focus-visible,
SCOPE summary:focus-visible, SCOPE a:focus-visible, SCOPE [role="tab"][data-focus-visible="true"] {
  outline:2px solid var(--flat-accent);outline-offset:2px;box-shadow:none;
}
SCOPE input[type="radio"], SCOPE input[type="checkbox"] {accent-color:var(--flat-accent)}
PORTAL [data-baseweb="popover"] > div, PORTAL [data-baseweb="menu"],
PORTAL .react-aria-Popover, PORTAL .react-aria-Tooltip, PORTAL [role="listbox"], PORTAL [role="tooltip"] {
  background:#090909;color:#f5f5f5;border-color:#343434;border-radius:2px;box-shadow:none;
}
/* Close menus before a form rerun can detach an animating portal. */
PORTAL [data-testid="stMultiSelectDropdown"][data-exiting] {
  animation:none!important;transition:none!important;
}
PORTAL [role="option"] {background:#090909;color:#c8c8c8}
PORTAL [role="option"]:hover, PORTAL [role="option"][data-focused],
PORTAL [role="option"][aria-selected="true"] {background:#171717;color:#f5f5f5}
SCOPE .ep-head {display:flex;justify-content:space-between;align-items:flex-end;gap:16px 32px;flex-wrap:wrap;
  padding-bottom:14px;border-bottom:1px solid var(--border)}
SCOPE .ep-head h1 {font-size:22px;font-weight:650;letter-spacing:-.012em;line-height:1.2;margin:0;padding:0}
SCOPE .ep-head p {margin:5px 0 0;color:var(--muted);font-size:13px}
SCOPE .ep-badge {display:inline-block;margin-left:8px;padding:1px 8px;border:1px solid var(--border-strong);border-radius:2px;
  color:var(--ink-2);font-size:11.5px}
SCOPE [data-testid="stButtonGroup"] button {padding-inline:11px}
SCOPE .ep-side {font-size:11.5px;font-weight:600;color:var(--muted);letter-spacing:.04em;text-transform:uppercase;margin:6px 0 -6px}
SCOPE .ep-sel h2 {font-size:19px;font-weight:650;letter-spacing:-.01em;line-height:1.25;margin:0;padding:0}
SCOPE .ep-sel p,
SCOPE .ep-note {margin:4px 0 0;color:var(--muted);font-size:13px}
SCOPE .ep-h {font-size:15px;font-weight:650;margin:0;padding:0;line-height:1.3}
SCOPE .ep-sub {margin:3px 0 0;color:var(--muted);font-size:13px}
SCOPE .ep-card-title {font-size:12px;font-weight:600;color:var(--muted);margin:0 0 12px}
SCOPE .ep-card-say {font-size:13px;color:var(--ink-2);line-height:1.45;margin:12px 0 0}
SCOPE .segments {display:flex;gap:2px;height:10px}
SCOPE .segments span {border-radius:2px;min-width:3px}
SCOPE .keys {display:flex;flex-wrap:wrap;gap:4px 14px;margin:10px 0 0;font-size:12px;color:var(--ink-2);font-variant-numeric:tabular-nums}
SCOPE .keys i {display:inline-block;width:8px;height:8px;margin-right:6px;border-radius:2px}
SCOPE .keys b {font-weight:600;color:var(--ink);margin-left:4px}
SCOPE .agentdots {display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;min-height:46px}
SCOPE .agentdots span {border-radius:50%;background:var(--ink-2)}
SCOPE .agentdots span.off {background:transparent;border:1px solid var(--border-strong)}
SCOPE .ep-q {margin:8px 0 0;color:var(--ink-2);font-size:13px;line-height:1.45}
SCOPE .ep-sums {display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:14px 0 4px}
SCOPE .ep-sum {border:1px solid var(--border);border-radius:2px;padding:11px 12px 9px;background:var(--surface)}
SCOPE .ep-sum .ep-card-title {margin-bottom:8px}
SCOPE .ep-meter {display:grid;grid-template-columns:minmax(0,8.6em) minmax(30px,1fr) auto;align-items:center;gap:8px;
  font-size:12px;color:var(--ink-2);padding:2.5px 0}
SCOPE .ep-meter span {overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
SCOPE .ep-meter div {display:flex;gap:2px;height:8px;background:var(--raised);border-radius:2px;overflow:hidden}
SCOPE .ep-meter i {display:block;height:100%;border-radius:2px}
SCOPE .ep-meter b {font-weight:500;color:var(--muted);font-size:11.5px;font-variant-numeric:tabular-nums;white-space:nowrap}
SCOPE .ep-group {display:flex;align-items:center;gap:8px;margin:16px 0 4px;padding:0;font-size:13px;font-weight:650}
SCOPE .ep-group i {width:10px;height:10px;border-radius:2px;flex:none}
SCOPE .ep-group span {margin-left:auto;font-size:11.5px;font-weight:400;color:var(--muted)}
SCOPE .ep-path {border-top:1px solid var(--border)}
SCOPE .ep-path summary {display:flex;align-items:baseline;gap:10px;padding:7px 2px;cursor:pointer;list-style:none}
SCOPE .ep-path summary::-webkit-details-marker {display:none}
SCOPE .ep-path summary:hover .who {color:var(--ink)}
SCOPE .ep-path .who {flex:none;width:6.6em;white-space:nowrap;font-size:12px;color:var(--ink-2);font-variant-numeric:tabular-nums}
SCOPE .ep-path:not(details) .who::before {content:none}
SCOPE .ep-path .who::before {content:"▸";display:inline-block;width:1.1em;color:var(--muted);transition:transform .12s}
SCOPE .ep-path[open] .who::before {transform:rotate(90deg)}
SCOPE .ep-path ol {margin:2px 0 8px 1.3em;padding:0 0 0 14px;border-left:1px solid var(--border);list-style:none}
SCOPE .ep-path li {padding:6px 0}
SCOPE .ep-path li div {display:flex;align-items:baseline;gap:8px;font-size:12px}
SCOPE .ep-path li div span {color:var(--muted);font-size:11.5px}
SCOPE .ep-path li code {display:block;margin:3px 0;padding:0;background:none;color:var(--muted);font-size:11.5px;
  white-space:pre-wrap;overflow-wrap:anywhere}
SCOPE .ep-path li p {margin:0;font-size:12.5px;color:var(--ink-2);line-height:1.45}
SCOPE .ep-path .ans {margin:0 0 12px 1.3em;padding:9px 11px;border-radius:2px;background:var(--raised);font-size:12.5px;
  line-height:1.5;color:var(--ink-2)}
SCOPE .ep-path .ans span {display:block;font-size:11.5px;font-weight:600;color:var(--muted);margin-bottom:3px}
SCOPE .ep-distribution,
SCOPE .ep-reader .ep-reader-title {font-size:18px;font-weight:650;padding:0;margin:0;color:var(--ink)}
SCOPE .ep-reader .ep-reader-title {border-top:1px solid var(--border-strong);padding-top:20px;margin:22px 0 8px}
SCOPE .ep-reader {font-size:14px;line-height:1.55;overflow-wrap:anywhere;container-type:inline-size}
SCOPE .ep-reader [hidden] {display:none!important}
SCOPE .ep-reader p {margin:6px 0;font-size:14px;line-height:1.55;color:var(--ink-2)}
SCOPE .ep-reader span, SCOPE .ep-reader small {color:var(--ink-2);font-weight:400}
SCOPE .ep-reader .ep-flag-group h4 {display:flex;align-items:baseline;gap:4px 16px;flex-wrap:wrap;
  border-left:3px solid var(--outcome);margin:24px 0 12px;padding:0 0 0 10px;font-size:15px;color:var(--ink)}
SCOPE .ep-reader .ep-flag-group h4 span {margin-left:auto;white-space:nowrap;font-size:13px}
SCOPE .ep-reader .ep-baseline {font-size:14px;color:var(--ink);margin:10px 0 6px}
SCOPE .ep-share {height:5px;background:var(--border-strong);margin-bottom:8px}
SCOPE .ep-share i {display:block;height:100%;background:var(--outcome)}
SCOPE .ep-reader table {width:100%;border-collapse:collapse;table-layout:fixed;font-size:14px;color:var(--ink)}
SCOPE .ep-reader th, SCOPE .ep-reader td {text-align:left;vertical-align:top;border:0;
  border-bottom:1px solid var(--border);padding:6px 8px;line-height:1.55}
SCOPE .ep-reader th {background:var(--raised);font-size:13px;font-weight:600;color:var(--ink-2)}
SCOPE .ep-flags th:first-child {width:33%}
SCOPE .ep-flags td div {display:flex;align-items:baseline;justify-content:space-between;gap:4px 10px;flex-wrap:wrap;padding-top:4px}
SCOPE .ep-reader button {border:0;background:transparent;box-shadow:none;font:inherit;color:var(--flat-accent);
  text-align:left;cursor:pointer;line-height:1.5;padding:4px 0;border-radius:2px;overflow-wrap:anywhere}
SCOPE .ep-reader button[data-flag] {font-size:13px;color:var(--ink-2);padding:0 4px}
SCOPE .ep-reader button:hover:not(:disabled) {text-decoration:underline;color:var(--ink)}
SCOPE .ep-reader button:disabled {cursor:default;color:var(--flat-accent)}
SCOPE .ep-reader :is(summary,button,.ep-comparison):focus-visible {outline:2px solid var(--flat-accent);outline-offset:2px}
SCOPE .ep-reader .ep-current, SCOPE .ep-reader .ep-selected {background:#101a26}
SCOPE .ep-reader .ep-flag-group summary,
SCOPE .ep-reader .ep-patterns>summary {font-weight:550;color:var(--ink);cursor:pointer;padding:10px 4px;border-bottom:1px solid var(--border)}
SCOPE .ep-patterns {margin-top:8px}
SCOPE .ep-comparison {overflow-x:auto;padding:3px}
SCOPE .ep-comparison table {table-layout:auto;font-size:13px}
SCOPE .ep-comparison th:first-child {width:18%;min-width:6em}
SCOPE .ep-comparison td {min-width:9em}
SCOPE .ep-comparison summary {cursor:pointer;padding:3px 0}
SCOPE .ep-comparison small {display:block;font-size:12px}
SCOPE .ep-comparison p {font-size:13px;margin-top:10px}
SCOPE .ep-reader .ep-path summary {padding:10px 6px}
SCOPE .ep-reader .ep-path .who {width:auto;max-width:100%;white-space:normal;font-size:14px;font-weight:550;color:var(--ink)}
SCOPE .ep-reader .ep-path li code {font-size:13px;color:var(--ink-2)}
SCOPE .ep-reader .ep-path :is(li p,.ans,li div) {font-size:14px}
SCOPE .ep-reader .ep-path li div {flex-wrap:wrap}
SCOPE .ep-reader .ep-path .ans {white-space:pre-wrap}
SCOPE .ep-reader .ep-path .ep-return, SCOPE .ep-answer-outcome {margin-left:1.5em}
SCOPE .ep-reader .ep-reveal {padding:10px;background:var(--raised)}
SCOPE [class*="st-key-"][class*="strategy_focus_chip"] {border-top:1px solid var(--border);padding:7px 0;gap:0}
SCOPE [class*="st-key-"][class*="strategy_focus_chip"] button {background:transparent;border:0;color:var(--ink-2);padding:5px 8px}
SCOPE .ep-focus-label {font-size:13px;color:var(--ink-2);line-height:1.5;margin:0;overflow-wrap:anywhere}
SCOPE .ep-outcome-bar {display:flex;width:100%;height:26px;margin:0 0 6px;overflow:hidden}
SCOPE .ep-outcome-bar span {text-align:center;line-height:26px;font-size:13px;font-weight:700;color:#000;overflow:hidden}
@container (max-width:460px) {
  SCOPE .ep-reader .ep-flags th:first-child {width:38%}
  SCOPE .ep-reader .ep-flags td div {flex-direction:column}
  SCOPE .ep-reader button[data-flag] {padding:2px 0}
  SCOPE .ep-reader .ep-flag-group h4 span {margin-left:0}
  SCOPE .ep-reader .ep-path :is(.ans,ol) {margin-left:5px}
}
@media(prefers-reduced-motion:reduce) {
  SCOPE .ep-path .who::before {transition:none}
}
SCOPE .ep-match {padding:10px 0;border-top:1px solid var(--border);font-size:12px;color:var(--ink-2);overflow-wrap:anywhere}
SCOPE .ep-match b {font-weight:500;color:var(--muted)}
SCOPE .ep-match p {margin:5px 0;white-space:pre-wrap}
@media(max-width:750px) {
SCOPE .ep-sums {grid-template-columns:1fr}
SCOPE [data-testid="stMainBlockContainer"] {padding-inline:.5rem}
/* Keep the reader's width when the native mobile sidebar is open. */
SCOPE section[data-testid="stSidebar"][aria-expanded="true"] {
  /* Override the resizer's inline position and sit above the native header. */
  position:fixed!important;inset:0 auto 0 0;z-index:999991;
}
}

/* Preserve the delayed blocking cover; the moving line is indeterminate, not a percentage. */
@keyframes ep-load {from {transform:translateX(-150%)} to {transform:translateX(150%)}}
SCOPE [data-testid="stMain"] {position:relative}
SCOPE [data-testid="stMain"]::before {
  content:"Loading content\2026";position:sticky;top:0;z-index:999980;
  display:flex;align-items:center;justify-content:center;box-sizing:border-box;flex:none;align-self:stretch;
  width:100%;height:100vh;margin-bottom:-100vh;padding-bottom:22px;
  background:var(--page);color:var(--muted);font-size:12px;
  opacity:0;visibility:hidden;pointer-events:none;transition:opacity .15s ease,visibility 0s linear .15s;
}
SCOPE [data-testid="stMain"]::after {
  content:"";position:absolute;top:calc(50vh + 6px);left:calc(50% - 35px);width:70px;height:2px;
  z-index:999981;background:var(--ink-2);opacity:0;visibility:hidden;pointer-events:none;
}
SCOPE:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"]) [data-testid="stMain"]::before {
  opacity:1;visibility:visible;pointer-events:auto;transition:opacity .15s ease .25s,visibility 0s linear .25s;
}
SCOPE:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"]) [data-testid="stMain"]::after {
  opacity:1;visibility:visible;transition:opacity .15s ease .25s,visibility 0s linear .25s;
  animation:ep-load 1.5s ease-in-out .25s infinite alternate;
}
@media (prefers-reduced-motion:reduce) {
  SCOPE [data-testid="stMain"]::after {animation:none!important}
}
</style>""".replace("SCOPE", _PAGE).replace("PORTAL", _PORTAL)


def apply_theme() -> None:
    """Style every dashboard entry state without changing the host's global theme."""
    st.html("<div class='reflection-dashboard-marker' aria-hidden='true'></div>" + CSS)


def side_label(text):
    return f'<div class="ep-side">{text}</div>'
