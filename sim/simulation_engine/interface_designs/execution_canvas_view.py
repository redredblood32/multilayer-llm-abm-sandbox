"""Rendering for the production execution canvas.

Presentation only. Matching comes from the ``sim_loop_config`` production
helpers, lane order from the production lane assigner, and geometry from
``execution_canvas_layout``. This module owns figures, selection events and
session-local display caches keyed by the full content signature; it never
rebuilds the committed execution plan and never imports mock modules.
"""
from __future__ import annotations

from copy import deepcopy
from html import escape
import math
import re
import hashlib
import json

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

import plotly.graph_objects as go

from simulation_engine.interface_designs import execution_canvas_layout as layout
from simulation_engine.interface_designs import execution_render_counters as counters
from simulation_engine.interface_designs import execution_structure_layout as structure_layout
from simulation_engine.interface_designs.sim_loop_config import (
    _agent_matches_condition,
    _assign_sim_loop_flow_lanes,
    _flow_color,
    _flow_label,
    _normalize_tags,
    _parsed_flow_stages,
    _sim_loop_stage_matches,
    conditional_execution_config_from_rows,
    normalize_conditional_execution_config,
)

PREFIX = "preview_execution_"
ZOOM_KEY = PREFIX + "zoom"
SELECTION_KEY = PREFIX + "selection"
LOCKED_SCOPE_KEY = PREFIX + "locked_inspection_scope"
EPOCH_KEY = PREFIX + "epoch"
SCROLL_RESET_KEY = PREFIX + "scroll_reset"

_ZOOM_STEP = 0.15
_VIEWPORT_FALLBACK = {"main": {"width": 450, "height": 600}, "full": {"width": 1000, "height": 600}}

_VIEWPORT_JS = """
export default function({parentElement, data, setStateValue}) {
    let observer;
    const measure = () => {
        const shell = document.querySelector('.st-key-' + data.shell);
        if (!shell) return;
        if (shell.dataset.executionReset !== String(data.reset)) {
            shell.scrollTop = 0; shell.scrollLeft = 0;
            shell.dataset.executionReset = String(data.reset);
        }
        if (data.full) {
            const dialog = shell.closest('[role="dialog"]');
            if (dialog) {
                const bottom = Math.min(window.innerHeight, dialog.getBoundingClientRect().bottom);
                shell.style.setProperty('--canvas-height', Math.max(1, Math.floor(bottom - shell.getBoundingClientRect().top - 24)) + 'px');
                shell.tabIndex = 0;
                shell.setAttribute('role', 'region');
                shell.setAttribute('aria-label', 'Scrollable execution canvas');
            }
        }
        const size = {width: Math.floor(shell.clientWidth), height: Math.floor(shell.clientHeight)};
        const key = JSON.stringify(size);
        if (size.width > 0 && size.height > 0 && key !== shell.dataset.executionSize) {
            shell.dataset.executionSize = key;
            setStateValue('size', size);
        }
        if (!observer) {
            observer = new ResizeObserver(measure); observer.observe(shell);
            if (data.full && data.toolbar) {
                const toolbar = document.querySelector('.st-key-' + data.toolbar);
                if (toolbar) observer.observe(toolbar);
            }
        }
    };
    requestAnimationFrame(measure);
    window.addEventListener('resize', measure);
    return () => { observer?.disconnect(); window.removeEventListener('resize', measure); };
}
"""

def _viewport_component():
    # Registration belongs to the current app context (also supports AppTest).
    return st.components.v2.component("execution_workspace_viewport", html="<span></span>", js=_VIEWPORT_JS)


_LEGEND_CSS = """
<style>
.preview-exec-legend {display:flex; gap:18px; flex-wrap:wrap; margin:2px 0 6px;
 color:#8d8d8d; font-size:.72rem; align-items:center;}
.preview-exec-legend i {display:inline-block; width:22px; border-top:2px solid #f5f5f5;
 margin-right:6px; vertical-align:middle;}
.preview-exec-legend i.exec-conditional {border-top-color:#9b72ff;}
.preview-exec-legend i.exec-match {border-top:1px solid #8d8d8d;}
.st-key-preview_execution_scroll_main {height:clamp(420px, 62vh, 900px);
 overflow:auto; border:1px solid #242424; background:#000;}
.st-key-preview_execution_scroll_full {
 width:100%; max-width:100%; min-width:0 !important; min-height:0 !important;
 height:var(--canvas-height, 60dvh) !important; max-height:var(--canvas-height, 60dvh) !important;
 overflow:scroll !important; overscroll-behavior:contain; gap:0 !important; background:#000;
}
.st-key-preview_execution_scroll_full > * {flex-shrink:0;}
.st-key-preview_execution_scroll_full::-webkit-scrollbar {width:12px; height:12px; background:#191919;}
.st-key-preview_execution_scroll_full::-webkit-scrollbar-thumb {background:#666; border:2px solid #191919;}
.st-key-preview_execution_scroll_full::-webkit-scrollbar-thumb:hover {background:#999;}
.st-key-preview_execution_scroll_full::-webkit-scrollbar-corner {background:#191919;}
.st-key-preview_execution_scroll_full:focus-visible {outline:1px solid #8fb7ff;}
[data-testid="stDialog"]:has(.st-key-preview_execution_full_toolbar) > div {
 position:fixed !important; inset:12px !important; width:calc(100vw - 24px) !important;
 max-width:none !important; height:calc(100dvh - 24px) !important; margin:0 !important;
 border-radius:2px !important; }
[role="dialog"]:has(.st-key-preview_execution_full_toolbar) {
 width:100% !important; max-width:100% !important; height:100% !important;
 max-height:100% !important; margin:0 !important; background:#000; border-radius:2px; }
[role="dialog"]:has(.st-key-preview_execution_full_toolbar) p {white-space:normal; overflow-wrap:anywhere;}
[role="dialog"]:has(.st-key-preview_execution_full_toolbar) [data-testid="stDialogContent"] {overflow:hidden;}
.st-key-preview_execution_full_toolbar {position:sticky; top:0; z-index:3; background:#000;}

</style>
"""


# --- native data inputs ---------------------------------------------------------


def draft_canvas_inputs() -> tuple[list[str], list[dict]]:
    """Current draft order and flows from the native authoring state keys."""

    order = _normalize_tags(st.session_state.get("sim_loop_ordered_tags"))
    flows = list(
        conditional_execution_config_from_rows(
            st.session_state.get("conditional_execution_rows", [])
        ).get("flows", [])
    )
    return order, flows


def locked_canvas_inputs() -> tuple[list[str], list[dict]]:
    """Frozen native locked order and flows; never rebuilds the plan."""

    plan = st.session_state.get("locked_execution_plan") or []
    order = []
    for step in plan:
        match = re.match(r"^(?:agent|cluster|generator)_cycle_\d+_(.+)$", str(step.get("step_id", "")))
        if match:
            order.append(match.group(1))
        else:
            # Legacy plans without canonical step IDs still show their frozen IDs.
            order.append(str(step.get("step_id") or ", ".join(step.get("element_ids", []))))
    flows = list(
        normalize_conditional_execution_config(
            st.session_state.get("locked_conditional_execution", {"flows": []})
        ).get("flows", [])
    )
    return order, flows


# --- production matching and model assembly --------------------------------------


def compute_stage_matches(
    ordered_tags: list[str],
    flows: list[dict],
    content,
) -> dict[tuple[str, int], dict[int, dict]]:
    """Every stage of every flow, matched by the production helper only."""

    matches: dict[tuple[str, int], dict[int, dict]] = {}
    for flow in flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        for stage_index, stage in enumerate(_parsed_flow_stages(flow)):
            matches[(flow_id, stage_index)] = _sim_loop_stage_matches(
                ordered_tags, stage, content
            )
    return matches


def lane_numbers(
    flows: list[dict],
    stage_matches: dict[tuple[str, int], dict[int, dict]],
) -> dict[str, int]:
    """One lane per flow, ordered by the production first-fit assigner.

    Overlapping flows land in distinct production lanes; the numbers are then
    made unique because every flow renders its own stage cards in its lane.
    Unmatched flows keep a visible lane after the matched ones.
    """

    matched: list[tuple[str, list[int]]] = []
    matched_ids: set[str] = set()
    for flow in flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        occurrences = sorted(
            {
                occurrence
                for (matched_flow_id, _), block_matches in stage_matches.items()
                if matched_flow_id == flow_id
                for occurrence in block_matches
            }
        )
        if occurrences:
            matched.append((flow_id, occurrences))
            matched_ids.add(flow_id)
    assignments = _assign_sim_loop_flow_lanes(matched) if matched else {}
    ordered_ids: list[str] = []
    for flow in flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        if flow_id and flow_id not in ordered_ids:
            ordered_ids.append(flow_id)
    ordered_ids.sort(key=lambda flow_id: (assignments.get(flow_id, len(assignments) + 1), flow_id))
    return {flow_id: lane for lane, flow_id in enumerate(ordered_ids, start=1)}


def compute_execution_model(content, ordered_tags, flows, *, signature=None) -> dict:
    """Pure model build: production matches in, shared geometry out."""

    order = _normalize_tags(ordered_tags)
    normalized_flows = [
        deepcopy(dict(flow)) for flow in flows if isinstance(flow, dict)
    ]
    signature = signature or layout.content_signature(content, order, normalized_flows)
    counters.bump("geometry_builds")
    matches = compute_stage_matches(order, normalized_flows, content)
    lanes = lane_numbers(normalized_flows, matches)
    flow_stage_specs = {
        str(flow.get("flow_id", "")).strip(): list(_parsed_flow_stages(flow))
        for flow in normalized_flows
    }
    flow_meta = {
        str(flow.get("flow_id", "")).strip(): {
            "label": _flow_label(flow),
            "color": _flow_color(flow),
        }
        for flow in normalized_flows
    }
    return layout.build_canvas_model(
        ordered_tags=order,
        flows=normalized_flows,
        content=content,
        flow_stage_specs=flow_stage_specs,
        stage_matches=matches,
        lane_by_flow=lanes,
        flow_meta=flow_meta,
        raw_flows=normalized_flows,
        signature=signature,
    )


def cached_execution_model(content, ordered_tags, flows) -> dict:
    """Session-local model cache keyed by the full content signature."""

    order = _normalize_tags(ordered_tags)
    generation = (st.session_state.get("active_simulation_project_id"), st.session_state.get("active_run_id"))
    plan = st.session_state.get("locked_execution_plan") if st.session_state.get("sim_loop_locked") else None
    signature = hashlib.sha256(json.dumps([layout.content_signature(content, order, flows), generation, plan], sort_keys=True).encode()).hexdigest()
    cache = st.session_state.get(PREFIX + "model_cache")
    if cache and cache[0] == signature:
        return cache[1]
    model = compute_execution_model(content, order, flows, signature=signature)
    model["generation"] = generation
    model["frozen_plan"] = deepcopy(plan)
    if plan:
        for card in model["cards"]:
            for line in card["lines"]:
                line["text"] = line["text"].replace("Internal order: deterministic preview", "Internal order: frozen at lock").replace("· runtime randomizes", "Cluster order retained")
            for line in card.get("text", []):
                line["text"] = line["text"].replace("Internal order: deterministic preview", "Internal order: frozen at lock").replace("· runtime randomizes", "Cluster order retained")
    st.session_state[PREFIX + "model_cache"] = (signature, model)
    return model


# --- structured plans ---------------------------------------------------------------

_STEP_TOKEN = re.compile(r"^(network_snapshot|abm_push|abm_progress|plugin):(.+)$")


def _step_card_fields(steps: dict):
    def fields(tag, kind, occurrence):
        step = steps.get(tag)
        match = _STEP_TOKEN.match(str(tag))
        if not match:
            return None
        step_type, step_id = match.groups()
        if step_type == "abm_push":
            targets = ", ".join(str(item) for item in (step or {}).get("element_ids", [])) or "—"
            return [("", f"Step {occurrence + 1} · Snapshot push"), ("Targets", targets),
                    ("Action", "Push ABM snapshot")]
        return [("", f"Step {occurrence + 1} · {step_type.replace('_', ' ').capitalize()}"),
                ("", step_id), ("Action", "Native runtime step")]
    return fields


def _owners(plan: dict) -> dict:
    owners = {}
    for sid, definition in plan.get("structures", {}).items():
        for element_id in definition.get("element_ids", []):
            owners[str(element_id)] = sid
    return owners


def _scope_bundle(content, scope: str, order: list, flows: list, plan: dict, owners: dict) -> dict:
    flows = [deepcopy(dict(flow)) for flow in flows if isinstance(flow, dict)]
    matches = compute_stage_matches(order, flows, content)
    bundle = {
        "order": list(order), "flows": flows, "matches": matches,
        "lanes": lane_numbers(flows, matches),
        "stage_specs": {str(f.get("flow_id", "")).strip(): list(_parsed_flow_stages(f)) for f in flows},
        "meta": {str(f.get("flow_id", "")).strip(): {"label": _flow_label(f), "color": _flow_color(f)} for f in flows},
        "card_fields": _step_card_fields(plan.get("steps", {}).get(scope, {})),
        "stage_owners": {}, "eligible": {}, "match_texts": {}, "cross": {},
    }
    outside_order = list(plan["outside"]["order"]) if scope != "Outside" else []
    for flow in flows:
        flow_id = str(flow.get("flow_id", "")).strip()
        for stage_index, stage in enumerate(_parsed_flow_stages(flow)):
            if stage.get("kind") == "generator":
                eligible = [stage["generator_id"]]
            else:
                eligible = [agent.agent_id for agent in content.agents
                            if owners.get(str(agent.agent_id), "Outside") in {scope, "Outside"}
                            and _agent_matches_condition(agent.agent_id, stage, content)]
            bundle["eligible"][(flow_id, stage_index)] = eligible
            cross = {}
            for occurrence, match in _sim_loop_stage_matches(outside_order, stage, content).items():
                ids = [i for i in match.get("element_ids", ()) if owners.get(str(i), "Outside") == "Outside"]
                if ids:
                    cross[occurrence] = dict(match, element_ids=ids)
            if cross:
                bundle["cross"][(flow_id, stage_index)] = cross
            target_owners = sorted({owners.get(str(i), "Outside") for i in eligible})
            if target_owners and target_owners != [scope]:
                bundle["stage_owners"][(flow_id, stage_index)] = " + ".join(target_owners)
            if cross:
                local = ", ".join(str(o + 1) for o in sorted(matches.get((flow_id, stage_index), {})))
                outer = ", ".join(str(o + 1) for o in sorted(cross))
                bundle["match_texts"][(flow_id, stage_index)] = (local + " · " if local else "") + f"Outside {outer}"
    return bundle


def compute_structured_model(content, plan: dict, *, signature: str) -> dict:
    counters.bump("geometry_builds")
    owners = _owners(plan)
    outside = _scope_bundle(content, "Outside", plan["outside"]["order"], plan["outside"]["flows"], plan, owners)
    structures = {}
    for sid, definition in plan.get("structures", {}).items():
        structures[sid] = _scope_bundle(content, sid, definition["order"], definition["flows"], plan, owners)
        structures[sid]["initial_active"] = definition.get("initial_active", True)
        structures[sid]["title"] = sid
    sections = plan.get("sections", {})
    outer_tokens = [
        {"kind": "section", "structure_ids": [sid for sid in sections[token] if sid in structures]}
        if token in sections else {"kind": "card"}
        for token in plan["outside"]["order"]
    ]
    model = structure_layout.build_structured_model(
        content=content, outside=outside, structures=structures, outer_tokens=outer_tokens,
        signature=signature,
    )
    model["plan"] = deepcopy(plan)
    model["scopes"] = {
        scope: {key: bundle[key] for key in ("order", "flows", "matches", "stage_specs", "cross", "stage_owners", "eligible")}
        for scope, bundle in [("Outside", outside), *structures.items()]
    }
    return model


def cached_structured_model(content, plan: dict) -> dict:
    """Whole-plan geometry. Zoom, selection, editing scope and unfinished
    form values are not inputs, so none of them can force a rebuild."""
    generation = (st.session_state.get("active_simulation_project_id"), st.session_state.get("active_run_id"))
    signature = hashlib.sha256(json.dumps(
        [layout.content_signature(content, [], []), plan, generation], sort_keys=True, default=str,
    ).encode()).hexdigest()
    cache = st.session_state.get(PREFIX + "model_cache")
    if cache and cache[0] == signature:
        return cache[1]
    model = compute_structured_model(content, plan, signature=signature)
    model["generation"] = generation
    if any(scope.get("frozen") for scope in [plan["outside"], *plan.get("structures", {}).values()]):
        for card in model["cards"]:
            for line in [*card["lines"], *card.get("text", [])]:
                line["text"] = line["text"].replace(
                    "Internal order: deterministic preview", "Internal order: frozen at lock"
                ).replace("· runtime randomizes", "Cluster order retained")
    st.session_state[PREFIX + "model_cache"] = (signature, model)
    return model


# --- figure construction ---------------------------------------------------------


def build_execution_canvas_figure(
    model: dict,
    *,
    zoom: float = 1.0,
    selected=None,
    ui_revision: str | None = None,
    selected_scope: str | None = None,
) -> go.Figure:
    """Render the pure geometry; every visual dimension scales with zoom."""

    scale = max(layout.MIN_ZOOM, min(layout.MAX_ZOOM, float(zoom)))
    selected_key = layout.selected_key(model, selected)
    figure = go.Figure()
    for route in model["routes"]:
        xs: list[float] = []
        ys: list[float] = []
        for point_a, point_b in route["segments"]:
            xs.extend([point_a[0] * scale, point_b[0] * scale, None])
            ys.extend([point_a[1] * scale, point_b[1] * scale, None])
        is_match = route["kind"] == "match"
        widths = {"match": 1.3, "bar": 3.4}
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                hoverinfo="skip",
                showlegend=False,
                line=dict(
                    color=route["color"],
                    width=widths.get(route["kind"], 2.6) * scale,
                ),
                meta={"role": route["kind"]},
            )
        )
        if route["kind"] in ("regular", "conditional"):
            end = route["points"][-1]
            figure.add_trace(
                go.Scatter(
                    x=[end[0] * scale],
                    y=[end[1] * scale],
                    mode="markers",
                    marker=dict(
                        symbol="triangle-down",
                        size=10 * scale,
                        color=route["color"],
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                    meta={"role": "arrowhead"},
                )
            )
    for frame in model.get("frames", ()):
        inactive = not frame.get("active", True)
        frame_color = "#8fb7ff" if selected_scope == frame["structure_id"] else structure_layout.FRAME_COLOR
        figure.add_shape(
            type="rect", x0=frame["x0"] * scale, x1=frame["x1"] * scale,
            y0=frame["y0"] * scale, y1=frame["y1"] * scale, fillcolor="rgba(0,0,0,0)",
            line=dict(color=frame_color, width=1.2 * scale, dash="dash" if inactive else "solid"),
            layer="below",
        )
        figure.add_shape(
            type="line", x0=frame["x0"] * scale, x1=frame["x1"] * scale,
            y0=(frame["y0"] + structure_layout.FRAME_HEADER) * scale,
            y1=(frame["y0"] + structure_layout.FRAME_HEADER) * scale,
            line=dict(color=frame_color, width=1),
        )
        peers = frame.get("peers") or []
        title = escape(str(frame["title"])) + (f"  ∥ {escape(', '.join(peers))}" if peers else "")
        status = "Initially inactive" if inactive else "Initially active"
        figure.add_annotation(
            x=(frame["x0"] + layout.PAD) * scale, y=(frame["y0"] + structure_layout.FRAME_HEADER / 2) * scale,
            text=f"<b>{title}</b>  <span style='color:#8d8d8d'>· {status}</span>",
            xanchor="left", yanchor="middle", showarrow=False, align="left", captureevents=False,
            font=dict(size=14 * scale, color="#f5f5f5"),
        )
    for lane in model["lanes"]:
        figure.add_annotation(
            x=(lane["x"] + layout.PAD) * scale,
            y=lane.get("title_y", layout.LANE_TITLE_Y) * scale,
            text=escape(str(lane["title"])),
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            font=dict(size=15 * scale, color=lane["color"]),
        )
        figure.add_shape(
            type="line",
            x0=lane["x"] * scale,
            x1=(lane["x"] + lane["width"]) * scale,
            y0=lane.get("rule_y", layout.LANE_RULE_Y) * scale,
            y1=lane.get("rule_y", layout.LANE_RULE_Y) * scale,
            line=dict(color="#343434", width=1),
        )
    for card in model["cards"]:
        chosen = card["key"] == selected_key
        x0, x1 = card["x0"] * scale, card["x1"] * scale
        y0, y1 = card["y0"] * scale, card["y1"] * scale
        # Unmatched or candidate-less cards are never dimmed; the matching
        # steps text and inspector carry the explanation instead.
        figure.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            fillcolor=layout.SELECTED_FILL if chosen else layout.CARD_FILL,
            line=dict(
                color=layout.SELECTED_COLOR if chosen else card["color"],
                width=(3 if chosen else 1.2) * scale,
            ),
            layer="below",
        )
        for line in card["text"]:
            text = escape(line["text"])
            figure.add_annotation(
                x=line["x"] * scale,
                y=line["y"] * scale,
                text=f"<b>{text}</b>" if line["heading"] else text,
                xanchor="left",
                yanchor="middle",
                align="left",
                showarrow=False,
                captureevents=False,
                font=dict(
                    family="DejaVu Sans Mono, monospace",
                    size=layout.FONT * scale,
                    color=card["color"] if line["heading"] else "#f5f5f5",
                ),
            )
    hits_by_card = {}
    for hit in model["hit_targets"]:
        hits_by_card.setdefault(tuple(hit["identity"]), []).append(hit)
    for identity, hits in hits_by_card.items():
        # Batch one trace per card; every tile retains the shared layout bounds
        # and exact occurrence/stage identity used by the event validator.
        figure.add_trace(go.Scatter(
            x=[(hit["x0"] + hit["x1"]) / 2 * scale for hit in hits],
            y=[(hit["y0"] + hit["y1"]) / 2 * scale for hit in hits],
            mode="markers",
            marker=dict(symbol="square", size=[max(hit["x1"]-hit["x0"], hit["y1"]-hit["y0"]) * scale for hit in hits],
                        color="rgba(255,255,255,0.001)", line=dict(width=0)),
            selected=dict(marker=dict(opacity=0.001)),
            unselected=dict(marker=dict(opacity=0.001)),
            customdata=[list(identity) for _ in hits],
            hovertemplate=(f"Edit {identity[1]}<extra></extra>" if identity[0] == structure_layout.FRAME
                           else "Click to inspect<extra></extra>"),
            showlegend=False, meta={"role": "header" if identity[0] == structure_layout.FRAME else "card"},
        ))
    width = math.ceil(model["width"] * scale)
    height = math.ceil(model["height"] * scale)
    figure.update_layout(
        width=width,
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        dragmode="pan",
        clickmode="event+select",
        uirevision=ui_revision if ui_revision is not None else str(model["token"]),
        showlegend=False,
        xaxis=dict(visible=False, range=[0, width], fixedrange=True),
        yaxis=dict(visible=False, range=[height, 0], fixedrange=True),
    )
    return figure


def cached_figure_spec(model: dict, *, zoom: float, selected) -> dict:
    """Session-local figure spec keyed by signature, zoom and selection."""

    zoom = max(layout.MIN_ZOOM, min(layout.MAX_ZOOM, float(zoom)))
    selected_scope = None
    if model.get("structured"):
        from simulation_engine.interface_designs import execution_structures as xs
        selected_scope = (st.session_state.get(LOCKED_SCOPE_KEY) if st.session_state.get("sim_loop_locked")
                          else xs.active_scope(st.session_state))
    key = (
        model["signature"],
        round(float(zoom), 3),
        tuple(selected) if layout.valid_selection(model, selected) else None,
        selected_scope,
    )
    cache = st.session_state.get(PREFIX + "figure_cache")
    if cache and cache[0] == key:
        return cache[1]
    spec = build_execution_canvas_figure(model, zoom=zoom, selected=selected, selected_scope=selected_scope).to_dict()
    st.session_state[PREFIX + "figure_cache"] = (key, spec)
    return spec


# --- selection and toolbar callbacks ----------------------------------------------


def selection_identity_from_event(event, model: dict) -> tuple | None:
    """First valid occurrence/stage identity in a chart selection event."""

    selection = event.get("selection", {}) if isinstance(event, dict) else getattr(event, "selection", None)
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", None) or []
    for point in points:
        custom = point.get("customdata") if isinstance(point, dict) else None
        if not custom or len(custom) < 5:
            continue
        try:
            identity = (
                str(custom[0]),
                str(custom[1]),
                int(custom[2]),
                str(custom[3]),
                str(custom[4]),
            )
            if model.get("structured") and len(custom) >= 7:
                identity = (*identity, str(custom[5]), int(custom[6]))
        except (TypeError, ValueError, IndexError):
            continue
        if layout.valid_selection(model, identity):
            return identity
    return None


def header_identity_from_event(event, model: dict) -> tuple | None:
    """Structure header clicked in this model revision, if any."""
    selection = event.get("selection", {}) if isinstance(event, dict) else getattr(event, "selection", None)
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", None) or []
    for point in points:
        custom = point.get("customdata") if isinstance(point, dict) else None
        if (custom and len(custom) >= 7 and custom[0] == structure_layout.FRAME
                and custom[3] == model.get("revision") and custom[4] == model.get("token")):
            return tuple(custom)
    return None


def _local_rerun() -> None:
    context = get_script_run_ctx(suppress_warning=True)
    st.rerun(scope="fragment" if context and context.fragment_ids_this_run else "app")


def _on_chart_select(chart_key: str, model: dict) -> None:
    current = st.session_state.get(PREFIX + "model_cache")
    generation = (st.session_state.get("active_simulation_project_id"), st.session_state.get("active_run_id"))
    if not current or current[1]["token"] != model["token"] or model.get("generation") != generation:
        return
    header = header_identity_from_event(st.session_state.get(chart_key), model)
    if header is not None:
        # A structure header switches the editing scope: one workspace refresh.
        from simulation_engine.interface_designs import execution_structure_controls as controls
        if st.session_state.get("sim_loop_locked"):
            frozen = st.session_state.get("locked_structures") or {}
            if header[1] in frozen and header[1] != st.session_state.get(LOCKED_SCOPE_KEY):
                st.session_state[LOCKED_SCOPE_KEY] = header[1]
                st.rerun(controls.WORKSPACE_FRAGMENT_KEY)
        elif not st.session_state.get("simulation_headless_project_active"):
            from simulation_engine.interface_designs import execution_structures as xs
            if header[1] != xs.active_scope(st.session_state):
                controls.enqueue(controls.act_switch, header[1])
                st.rerun(controls.WORKSPACE_FRAGMENT_KEY)
        return
    identity = selection_identity_from_event(st.session_state.get(chart_key), model)
    if identity is None:
        return
    if st.session_state.get(SELECTION_KEY) != identity:
        # Consume both mounted charts' point events; a previous inline click
        # must not overwrite a subsequent full-view selection.
        st.session_state[SELECTION_KEY] = identity
        st.session_state[EPOCH_KEY] = int(st.session_state.get(EPOCH_KEY, 0)) + 1
        _local_rerun()


def _change_zoom(delta: float) -> None:
    current = float(st.session_state.get(ZOOM_KEY, 1.0))
    st.session_state[ZOOM_KEY] = round(
        max(layout.MIN_ZOOM, min(layout.MAX_ZOOM, current + delta)), 3
    )
    _bump_presentation_epoch()


def _reset_zoom() -> None:
    st.session_state[ZOOM_KEY] = 1.0
    _bump_presentation_epoch()


def _fit_canvas(model: dict, *, expanded: bool) -> None:
    suffix = "full" if expanded else "main"
    size = st.session_state.get(
        PREFIX + f"viewport_{suffix}", _VIEWPORT_FALLBACK[suffix]
    )
    st.session_state[ZOOM_KEY] = round(
        max(
            layout.MIN_ZOOM,
            min(
                1.0,
                (float(size["width"]) - 12) / max(1.0, float(model["width"])),
                (float(size["height"]) - 12) / max(1.0, float(model["height"])),
            ),
        ),
        3,
    )
    _bump_presentation_epoch()


def _bump_presentation_epoch() -> None:
    st.session_state[EPOCH_KEY] = int(st.session_state.get(EPOCH_KEY, 0)) + 1
    st.session_state[SCROLL_RESET_KEY] = int(st.session_state.get(SCROLL_RESET_KEY, 0)) + 1


def _open_full() -> None:
    st.session_state[PREFIX + "full_open"] = True


def _close_full() -> None:
    st.session_state[PREFIX + "full_open"] = False


# --- rendering --------------------------------------------------------------------


def _legend() -> None:
    st.markdown(
        "<div class='preview-exec-legend'>"
        "<span><i></i>Regular order →</span>"
        "<span><i class='exec-conditional'></i>Conditional stage arrows →</span>"
        "<span><i class='exec-match'></i>Matching blocks · thin line, no arrow</span>"
        "</div>",
        unsafe_allow_html=True,
    )



def _toolbar(model: dict, *, expanded: bool) -> None:
    with st.container(horizontal=True, wrap=True, key=PREFIX + ("full_toolbar" if expanded else "toolbar")):
        if expanded:
            st.button("Zoom out", key=PREFIX + "full_out", on_click=_change_zoom, args=(-_ZOOM_STEP,))
            st.button("Zoom in", key=PREFIX + "full_in", on_click=_change_zoom, args=(_ZOOM_STEP,))
            st.button("Reset", key=PREFIX + "full_reset", on_click=_reset_zoom)
            st.button(
                "Fit canvas",
                key=PREFIX + "full_fit",
                on_click=_fit_canvas,
                args=(model,),
                kwargs={"expanded": True},
                help="Fit the diagram to this window, down to 10%.",
            )
            st.button("Close full view", key=PREFIX + "full_close", on_click=_close_full)
        else:
            st.button("−", key=PREFIX + "zoom_out", on_click=_change_zoom, args=(-_ZOOM_STEP,))
            st.button("Reset zoom", key=PREFIX + "zoom_reset", on_click=_reset_zoom)
            st.button("+", key=PREFIX + "zoom_in", on_click=_change_zoom, args=(_ZOOM_STEP,))
            st.button(
                "Fit canvas",
                key=PREFIX + "fit",
                on_click=_fit_canvas,
                args=(model,),
                kwargs={"expanded": False},
            )
            st.button("Full view", key=PREFIX + "expand", on_click=_open_full)


@st.fragment
def _measure_viewport(suffix, shell, expanded, reset):
    size = _viewport_component()(
        data={"shell": shell, "toolbar": PREFIX + "full_toolbar" if expanded else None,
              "full": expanded, "reset": reset},
        key=PREFIX + f"viewport_component_{suffix}",
        on_size_change=lambda: None,
        height=0,
    ).size
    if isinstance(size, dict) and size:
        st.session_state[PREFIX + f"viewport_{suffix}"] = size


def _diagram(model: dict, *, expanded: bool) -> None:
    suffix = "full" if expanded else "main"
    shell = PREFIX + f"scroll_{suffix}"
    zoom = max(layout.MIN_ZOOM, min(layout.MAX_ZOOM, float(st.session_state.get(ZOOM_KEY, 1.0))))
    epoch = int(st.session_state.get(EPOCH_KEY, 0))
    reset = int(st.session_state.get(SCROLL_RESET_KEY, 0))
    selected = st.session_state.get(SELECTION_KEY)
    spec = cached_figure_spec(model, zoom=zoom, selected=selected)
    figure = go.Figure(deepcopy(spec))
    figure.update_layout(uirevision=f"{model['token']}_{epoch}_{zoom:.3f}")
    width = int(figure.layout.width)
    st.markdown(
        f"<style>.st-key-{shell} [data-testid='stElementContainer']:has([data-testid='stPlotlyChart']), "
        f".st-key-{shell} [data-testid='stPlotlyChart'] "
        f"{{width:{width}px !important; min-width:{width}px !important; max-width:none !important; overflow:visible;}}"
        "</style>",
        unsafe_allow_html=True,
    )
    with st.container(key=shell):
        _measure_viewport(suffix, shell, expanded, reset)
        chart_key = f"{PREFIX}chart_{suffix}_{model['token']}_{epoch}_{zoom:.3f}"
        st.plotly_chart(
            figure,
            key=chart_key,
            width=width,
            theme=None,
            on_select=lambda: _on_chart_select(chart_key, model),
            selection_mode="points",
            config={"displayModeBar": False, "scrollZoom": False, "displaylogo": False},
        )


@st.dialog("Execution canvas", width="large", on_dismiss=_close_full)
def _full_view_dialog(model: dict) -> None:
    if not st.session_state.get(PREFIX + "full_open"):
        st.rerun()
    _legend()
    _toolbar(model, expanded=True)
    _diagram(model, expanded=True)


def structure_layout_needed(plan: dict) -> bool:
    return bool(plan.get("structures") or plan.get("steps"))


def render_execution_canvas(
    content,
    *,
    order: list[str],
    flows: list[dict],
    locked: bool,
    plan: dict | None = None,
) -> dict:
    """Render the readable multi-lane canvas and return the shared model.

    ``plan`` (from ``execution_structures.plan_input``) switches to the
    structured whole-plan layout; without it the flat canvas is unchanged.
    """

    st.markdown(_LEGEND_CSS, unsafe_allow_html=True)
    if plan is not None and structure_layout_needed(plan):
        model = cached_structured_model(content, plan)
        _legend()
        _toolbar(model, expanded=False)
        _diagram(model, expanded=False)
        if st.session_state.get(PREFIX + "full_open"):
            _full_view_dialog(model)
        return model
    if not order and not flows:
        st.info(
            "Add execution blocks on the left and conditional flows on the "
            "right to build the canvas."
        )
        return compute_execution_model(content, order, flows)
    model = cached_execution_model(content, order, flows)
    _legend()
    _toolbar(model, expanded=False)
    _diagram(model, expanded=False)
    if st.session_state.get(PREFIX + "full_open"):
        _full_view_dialog(model)
    return model
