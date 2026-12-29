"""Export the selected Reflection publications at the historical report URL."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[3]
UI_ROOT = Path(__file__).resolve().parents[1]
for root in (REPO_ROOT, UI_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from reflection_engine.Reflection_engine_UI.navigation import register_cold_route

register_cold_route()

from state import available_regressions, init_state
import export_run_progress
from components import export_file_browser
from presim.pre_simulation.shared.run_progress_panel import render_run_progress
from reflection_engine.Reflection_engine_UI.current_outputs import current_outputs
from reflection_engine.emergence_mock.dashboard.views.rules import export_response
from reflection_engine.Reflection_engine_main.export_diagnostics import (
    ExportFailure,
    check_export_capabilities,
    classify_export_failure,
    record_display_failure,
    record_mode_label,
    try_import_interaction_export,
)
from reflection_engine.Reflection_engine_main.result_export import export_reflection_results

LOGGER = logging.getLogger(__name__)
INTERACTIONS_WORKBOOK_NAME = "interactions.xlsx"

CSS = """
<style>
.stApp:has(.result-export-marker) {
    --flat-bg: #000000;
    --flat-surface: #050505;
    --flat-raised: #090909;
    --flat-border: #242424;
    --flat-border-strong: #343434;
    --flat-text: #f5f5f5;
    --flat-soft: #c8c8c8;
    --flat-muted: #8d8d8d;
    --flat-accent: #8fb7ff;
    color-scheme: dark;
}
.stApp:has(.result-export-marker),
.stApp:has(.result-export-marker) header[data-testid="stHeader"],
.stApp:has(.result-export-marker) section[data-testid="stSidebar"] {
    background: var(--flat-bg); color: var(--flat-text);
}
.stApp:has(.result-export-marker) .block-container { max-width: 960px; padding-top: 3rem; }
.stApp:has(.result-export-marker) [data-testid="stElementContainer"]:has(.result-export-marker) {
    display: none;
}
.stApp:has(.result-export-marker) h1,
.stApp:has(.result-export-marker) h2,
.stApp:has(.result-export-marker) [data-testid="stWidgetLabel"] {
    color: var(--flat-text);
}
.stApp:has(.result-export-marker) [data-testid="stCaptionContainer"] {
    color: var(--flat-muted); opacity: 1; overflow-wrap: anywhere;
}
.stApp:has(.result-export-marker) [data-baseweb="input"] {
    background: var(--flat-raised); border: 1px solid var(--flat-border-strong);
    border-radius: 2px; box-shadow: none;
}
.stApp:has(.result-export-marker) [data-baseweb="input"]:focus-within {
    border-color: var(--flat-accent);
}
.stApp:has(.result-export-marker) input {
    background: var(--flat-raised); color: var(--flat-text);
    border-radius: 2px; box-shadow: none;
}
.stApp:has(.result-export-marker) button[kind="primary"],
.stApp:has(.result-export-marker) button[kind="secondary"] {
    min-height: 2.5rem; border-radius: 2px; box-shadow: none;
}
.stApp:has(.result-export-marker) button[kind="primary"] {
    background: var(--flat-text); color: var(--flat-bg);
    border: 1px solid var(--flat-text); font-weight: 600;
}
.stApp:has(.result-export-marker) button[kind="primary"]:hover {
    background: #ffffff; border-color: #ffffff; color: var(--flat-bg);
}
.stApp:has(.result-export-marker) button[kind="secondary"] {
    background: var(--flat-raised); color: var(--flat-soft);
    border: 1px solid var(--flat-border-strong);
}
.stApp:has(.result-export-marker) button[kind="secondary"]:hover {
    background: #171717; border-color: var(--flat-muted); color: var(--flat-text);
}
.stApp:has(.result-export-marker) button:disabled {
    background: #141414; color: #606060; border-color: #303030;
    cursor: not-allowed;
}
.stApp:has(.result-export-marker) button:focus-visible,
.stApp:has(.result-export-marker) input:focus-visible {
    outline: 2px solid var(--flat-accent); outline-offset: 2px;
}
.stApp:has(.result-export-marker) .result-export-workbooks {
    width: 100%; border-collapse: collapse; table-layout: fixed;
    margin: .25rem 0 1rem; color: var(--flat-soft); font-size: .9rem;
}
.stApp:has(.result-export-marker) .result-export-workbooks th,
.stApp:has(.result-export-marker) .result-export-workbooks td {
    padding: .85rem 0; border: 0; border-bottom: 1px solid var(--flat-border);
    text-align: left; vertical-align: top; overflow-wrap: anywhere;
}
.stApp:has(.result-export-marker) .result-export-workbooks th {
    color: var(--flat-muted); font-size: .68rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: .08em;
}
.stApp:has(.result-export-marker) .result-export-workbooks th:first-child,
.stApp:has(.result-export-marker) .result-export-workbooks td:first-child {
    width: 42%; padding-right: 1.5rem;
}
.stApp:has(.result-export-marker) .result-export-workbooks td:first-child {
    color: var(--flat-text);
}
.stApp:has(.result-export-marker) .mp-run-stage { min-height: 0; }
.stApp:has(.result-export-marker) .mp-run-card {
    min-height: 0; padding: 1.15rem; border-radius: 2px; box-shadow: none;
    background: var(--flat-surface); border: 1px solid var(--flat-border);
}
.stApp:has(.result-export-marker) .mp-terminal { min-height: 0; align-items: flex-start; }
.stApp:has(.result-export-marker) .mp-major-label { color: var(--flat-text); }
.stApp:has(.result-export-marker) .mp-description {
    color: var(--flat-soft); white-space: pre-line; overflow-wrap: anywhere;
}
.stApp:has(.result-export-marker) .mp-spinner { border-top-color: var(--flat-accent); }
.stApp:has(.result-export-marker) .mp-success,
.stApp:has(.result-export-marker) .mp-check { color: #82d9bd; background: var(--flat-raised); }
.stApp:has(.result-export-marker) .mp-error { color: #ff9898; background: var(--flat-raised); }
@media (max-width: 640px) {
    .stApp:has(.result-export-marker) .st-key-result_export_location [data-testid="stHorizontalBlock"] {
        flex-direction: column; align-items: stretch;
    }
    .stApp:has(.result-export-marker) .st-key-result_export_location [data-testid="stColumn"] {
        width: 100%; flex: 1 1 auto; min-width: 0;
    }
}
</style>
"""

WORKBOOK_OVERVIEW = """
<table class="result-export-workbooks" aria-label="Included workbooks">
    <thead><tr><th scope="col">Workbook</th><th scope="col">Contents</th></tr></thead>
    <tbody>
        <tr><td>tasks.xlsx</td><td>Tasks and decisions</td></tr>
        <tr><td>labels.xlsx</td><td>Labels and theme indicators</td></tr>
        <tr><td>profiles_<wbr>pathways.xlsx</td><td>Agent profiles and pathways</td></tr>
        <tr><td>chart_data.xlsx</td><td>Chart data and statistical results</td></tr>
        <tr><td>interactions.xlsx</td><td>Generator activations, tools, docking and decision evidence</td></tr>
    </tbody>
</table>
"""


def _export_success_description(exported: Any) -> str:
    file_names = ", ".join(path.name for path in exported.files)
    count = len(exported.files)
    label = "1 workbook" if count == 1 else f"{count} workbooks"
    description = f"{label} ({file_names}) saved to:\n{exported.directory}"
    if exported.issues:
        chart_issues = [item for item in exported.issues if item.workbook != INTERACTIONS_WORKBOOK_NAME]
        ix_issues = [item for item in exported.issues if item.workbook == INTERACTIONS_WORKBOOK_NAME]
        if chart_issues and ix_issues:
            description += (
                f"\n\n{len(chart_issues)} data {'note' if len(chart_issues) == 1 else 'notes'} — "
                f"see chart_data.xlsx → Data issues; "
                f"{len(ix_issues)} interaction {'note' if len(ix_issues) == 1 else 'notes'} — "
                f"see {INTERACTIONS_WORKBOOK_NAME} → Issues."
            )
        elif ix_issues:
            description += (
                f"\n\n{len(ix_issues)} interaction {'note' if len(ix_issues) == 1 else 'notes'} — "
                f"see {INTERACTIONS_WORKBOOK_NAME} → Issues."
            )
        else:
            description += (
                f"\n\n{len(chart_issues)} data {'note' if len(chart_issues) == 1 else 'notes'} — "
                "see chart_data.xlsx → Data issues."
            )
    return description


def _cohort_signature(outputs: Any) -> Any:
    if outputs.report is not None and isinstance(outputs.report.manifest, dict):
        return tuple(sorted((outputs.report.manifest.get("cohort_result_sha256") or {}).items()))
    rules = outputs.rules
    if isinstance(rules, dict):
        design = (rules.get("provenance") or {}).get("cohort_design") or {}
        if design.get("design_sha256"):
            return design["design_sha256"]
    return None


def _clear_export_run_state(*, clear_preview: bool = False) -> None:
    st.session_state["result_export_result"] = None
    st.session_state["result_export_snapshot"] = None
    st.session_state["result_export_ui_state"] = {}
    st.session_state.pop("result_export_error", None)
    st.session_state.pop("result_export_failure", None)
    st.session_state.pop("result_export_display_warning", None)
    if clear_preview:
        st.session_state.pop("result_export_preview_cache", None)
        st.session_state["result_export_preview_nonce"] = 0


def _retry_preview() -> None:
    st.session_state["result_export_preview_nonce"] = int(st.session_state.get("result_export_preview_nonce", 0)) + 1
    st.session_state.pop("result_export_preview_cache", None)


def clear_browse_error() -> None:
    st.session_state.pop("result_export_browse_error", None)


def browse_destination(target_key: str) -> None:
    """Update the bound input before Streamlit renders widgets on the next run."""
    clear_browse_error()
    try:
        selected = export_file_browser.choose_folder(st.session_state.get(target_key))
    except export_file_browser.FolderChooserError:
        LOGGER.warning("Reflection destination chooser failed", exc_info=True)
        st.session_state["result_export_browse_error"] = (
            "The system folder chooser is unavailable. Enter a folder in Save location or try Browse again."
        )
    else:
        if selected is not None:
            st.session_state[target_key] = str(selected)


def main() -> None:
    st.set_page_config(page_title="Export", layout="wide")
    init_state()
    st.markdown('<div class="result-export-marker"></div>', unsafe_allow_html=True)
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Export")
    outputs = current_outputs()
    record = outputs.record
    run_id = record.run_id if record is not None else None
    active_record = outputs.report or record
    mode_kind = record_mode_label(active_record, has_prepared_report=outputs.report is not None) if record is not None else None
    selection = (
        outputs.launch_id,
        run_id,
        record.measurement.get("measurement_sha256") if record is not None else None,
        outputs.report.manifest.get("manifest_sha256") if outputs.report is not None else None,
        _cohort_signature(outputs),
        mode_kind,
    )
    if st.session_state.get("result_export_selection") != selection:
        st.session_state["result_export_selection"] = selection
        _clear_export_run_state(clear_preview=True)
    for notice in outputs.notices:
        st.caption(notice)
    result = outputs.rules
    if result is not None:
        st.subheader("Decision rules")
        design = result.get("provenance", {}).get("cohort_design")
        if design:
            st.caption(f"Confirmed design {design['design_sha256'][:12]} · {len(design['selected'])} cohorts · "
                       "exploratory inference. The JSON includes the frozen design and its observed distributions.")
        elif outputs.launch_id:
            st.caption("This publication used the original fixed cohort controls.")
        st.download_button("Download decision rules JSON", json.dumps(result, ensure_ascii=False, allow_nan=False),
                           file_name=f"{result['run_id']}-decision-rules.json", mime="application/json", on_click="ignore")
        for agent_type in sorted({card["decision"]["agent_type"] for card in result["cards"]}):
            download = export_response(result, {"action": "export", "run_id": result["run_id"], "agent_type": agent_type})
            if download:
                st.download_button(f"Download {agent_type} decision functions", download["text"],
                                   file_name=download["name"], mime="application/json", on_click="ignore")
        if not result["cards"]:
            st.caption("This publication contains zero eligible rule cards.")
    if record is None:
        if result is None and not outputs.notices:
            st.caption("Open a saved result in Start Reflection to export it.")
            st.page_link("reflection_landing.py", label="Go to Start Reflection")
        return

    st.subheader("Export workbooks")
    indexed_measurement = record.measurement.get("schema") == "reflection_measurement_dataset.v1"
    if indexed_measurement and outputs.report is None:
        st.caption("The workbooks contain the saved indexed measurement, provenance and interaction tables.")
    else:
        st.markdown(WORKBOOK_OVERVIEW, unsafe_allow_html=True)

    # Always include generator/interaction tables via Auto discovery.
    capability = check_export_capabilities(
        record=active_record,
        exporter_fn=export_reflection_results,
        progress_module=export_run_progress,
        include_interactions=True,
        logger=LOGGER,
    )
    interaction_preview = None
    preview_failure: ExportFailure | None = None

    if not capability.interactions_supported and capability.failure is not None:
        st.badge(capability.failure.headline, color="orange")
        st.caption(capability.failure.recovery)
    else:
        ix_mod, _ = try_import_interaction_export()
        nonce = int(st.session_state.get("result_export_preview_nonce", 0))
        cache_key = (selection, "auto", nonce)
        cached = st.session_state.get("result_export_preview_cache")
        if isinstance(cached, dict) and cached.get("key") == cache_key:
            interaction_preview = cached.get("preview")
            preview_failure = cached.get("failure")
        else:
            try:
                interaction_preview = ix_mod.preview_interaction_export(
                    record=active_record,
                    mode="auto",
                )
                preview_failure = None
            except Exception as exc:
                interaction_preview = None
                preview_failure = classify_export_failure(exc, stage="preview", logger=LOGGER)
            st.session_state["result_export_preview_cache"] = {
                "key": cache_key,
                "preview": interaction_preview,
                "failure": preview_failure,
            }

        if preview_failure is not None:
            st.badge(preview_failure.headline, color="orange")
            st.caption(preview_failure.recovery)
            st.button("Retry", key="result_export_retry_preview", on_click=_retry_preview)

    destination_key = "result_export_destination"
    st.session_state.setdefault(destination_key, str(Path.home()))
    with st.container(key="result_export_location"):
        location, browser = st.columns([5, 1], vertical_alignment="bottom")
        location.text_input("Save location", key=destination_key, on_change=clear_browse_error)
        browser.button(
            "Browse", key="result_export_browse", width="stretch",
            on_click=browse_destination, args=(destination_key,),
        )
    if st.session_state.get("result_export_browse_error"):
        st.badge("Folder chooser unavailable", color="orange")
        st.caption(st.session_state["result_export_browse_error"])

    context = (selection, st.session_state[destination_key])
    if st.session_state.get("result_export_context") != context:
        st.session_state["result_export_context"] = context
        _clear_export_run_state(clear_preview=False)

    has_destination = bool(st.session_state[destination_key].strip())
    export_blocked = (
        not has_destination
        or not capability.interactions_supported
        or preview_failure is not None
        or interaction_preview is None
    )
    clicked = st.button(
        "Export workbooks",
        type="primary",
        key="generate_reflection_result",
        disabled=export_blocked,
    )
    base_fallback_clicked = False
    if not capability.interactions_supported and capability.base_supported:
        base_fallback_clicked = st.button(
            "Export original four workbooks",
            key="generate_reflection_result_base",
            disabled=not has_destination,
        )
    host = st.empty()

    def render() -> None:
        snapshot = st.session_state.get("result_export_snapshot")
        if snapshot:
            view, state = export_run_progress.build_view(snapshot, st.session_state.get("result_export_ui_state"))
            render_run_progress(host, view)
            st.session_state["result_export_ui_state"] = state

    def update(event: str, *, with_interactions: bool = True) -> None:
        if with_interactions:
            st.session_state["result_export_snapshot"] = export_run_progress.advance(
                st.session_state.get("result_export_snapshot"),
                event,
                include_interactions=True,
            )
        else:
            st.session_state["result_export_snapshot"] = export_run_progress.advance(
                st.session_state.get("result_export_snapshot"),
                event,
            )
        render()

    render()
    if st.session_state.get("result_export_display_warning"):
        warn: ExportFailure = st.session_state["result_export_display_warning"]
        st.badge(warn.headline, color="orange")
        st.caption(warn.recovery)

    if clicked or base_fallback_clicked:
        run_with_interactions = bool(clicked)
        _clear_export_run_state(clear_preview=False)
        dest_text = st.session_state[destination_key].strip()
        stage_tracker = {"stage": "progress"}
        exported = None
        try:
            live_cap = check_export_capabilities(
                record=active_record,
                exporter_fn=export_reflection_results,
                progress_module=export_run_progress,
                include_interactions=run_with_interactions,
                logger=LOGGER,
            )
            if (run_with_interactions and not live_cap.interactions_supported) or not live_cap.base_supported:
                assert live_cap.failure is not None
                st.session_state["result_export_failure"] = live_cap.failure
                st.session_state["result_export_error"] = live_cap.failure.reason_code
                st.session_state["result_export_snapshot"] = export_run_progress.terminal(
                    {"position": 0, "state": "running"},
                    state="error",
                    description=live_cap.failure.recovery,
                    publication_error=False,
                )
                render()
                return

            progress_cb = lambda event: update(event, with_interactions=run_with_interactions)
            progress_cb("Loading reflection")
            stage_tracker["stage"] = "export"
            if run_with_interactions:
                # Auto only attaches a cryptographically verified trace; otherwise exports sealed-only safely.
                companion_arg = (
                    interaction_preview.resolved_companion
                    if (interaction_preview is not None and interaction_preview.can_export)
                    else None
                )
                exported = export_reflection_results(
                    record=active_record,
                    destination=dest_text,
                    statistical_results=available_regressions(run_id),
                    progress=progress_cb,
                    include_interactions=True,
                    interaction_companion=companion_arg,
                )
            else:
                exported = export_reflection_results(
                    record=active_record,
                    destination=dest_text,
                    statistical_results=available_regressions(run_id),
                    progress=progress_cb,
                )
        except Exception as exc:
            failure = classify_export_failure(
                exc,
                stage=stage_tracker["stage"],
                destination=dest_text,
                logger=LOGGER,
            )
            st.session_state["result_export_failure"] = failure
            st.session_state["result_export_error"] = failure.reason_code
            if failure.reason_code == "source_changed":
                st.session_state.pop("result_export_preview_cache", None)
            try:
                base_snap = st.session_state.get("result_export_snapshot") or {"position": 0, "state": "running"}
                terminal_state = "cancelled" if failure.reason_code == "cancelled" else "error"
                st.session_state["result_export_snapshot"] = export_run_progress.terminal(
                    base_snap,
                    state=terminal_state,
                    description=failure.recovery,
                    publication_error=(failure.reason_code == "destination_error"),
                )
                render()
            except Exception:
                st.badge(failure.headline, color="orange")
                st.caption(failure.recovery)
            return

        # Publication succeeded: persist result BEFORE updating display so a display failure never hides it.
        st.session_state["result_export_result"] = exported
        try:
            description = _export_success_description(exported)
            st.session_state["result_export_snapshot"] = export_run_progress.terminal(
                st.session_state["result_export_snapshot"],
                state="success",
                description=description,
            )
            render()
        except Exception as display_exc:
            warn = record_display_failure(
                display_exc,
                published_directory=exported.directory,
                logger=LOGGER,
            )
            st.session_state["result_export_display_warning"] = warn
            st.badge(warn.headline, color="orange")
            st.caption(warn.recovery)


main()
