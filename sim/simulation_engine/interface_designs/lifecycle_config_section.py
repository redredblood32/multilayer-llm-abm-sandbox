"""Lifecycle configuration section for the simulation interface."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import pandas as pd
import streamlit as st

from simulation_engine.contracts.abm_colors import ABM_COLOR_ORDER
from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_action_triggered,
    configuration_event_kwargs,
    request_configuration_refresh,
)

from simulation_engine.interface_designs.ui_feedback import (
    metrics_line,
    render_issue,
    render_locked_summary,
    render_prerequisite,
)
from simulation_engine.interface_designs.lock_flow import (
    runtime_policy_unlock_is_blocked,
    require_runtime_authoring,
)

LIFECYCLE_COLOR_ORDER = ABM_COLOR_ORDER
LIFECYCLE_ANY_AGENT_TYPE = "*"
LIFECYCLE_UNASSIGNED_AGENT_TYPE_LABEL = "Unassigned"


def _sorted_lifecycle_colors(colors: set[str]) -> list[str]:
    normalized_colors = {
        str(color).strip().lower()
        for color in colors
        if str(color).strip()
    }
    ordered: list[str] = ["white"]
    for color_name in LIFECYCLE_COLOR_ORDER[1:]:
        if color_name in normalized_colors:
            ordered.append(color_name)
    known_colors = set(ordered)
    extras = sorted(normalized_colors - known_colors)
    return [*ordered, *extras]


def _extract_locked_lifecycle_colors() -> list[str]:
    locked_abm_payload = st.session_state.get("locked_abm_payload")
    dp_colors = {}
    if isinstance(locked_abm_payload, dict):
        dp_colors = locked_abm_payload.get("dp_colors", {})
    if not isinstance(dp_colors, dict):
        return ["white"]

    color_names: set[str] = set()
    for color_map in dp_colors.values():
        if not isinstance(color_map, dict):
            continue
        for color_name in color_map.values():
            if not isinstance(color_name, str):
                continue
            normalized = color_name.strip().lower()
            if normalized:
                color_names.add(normalized)
    return _sorted_lifecycle_colors(color_names)


def _normalize_lifecycle_agent_type(value: Any, *, missing: bool = False) -> str | None:
    """Normalize a lifecycle agent-type selector.

    A missing selector belongs to the legacy global rule contract and becomes
    ``"*"``. An explicit null/blank value targets agents without an assigned
    type.
    """
    if missing:
        return LIFECYCLE_ANY_AGENT_TYPE
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    normalized = str(value).strip()
    return normalized or None


def _extract_lifecycle_agent_types() -> list[str | None]:
    descriptors = st.session_state.get("agent_descriptors", {})
    if not isinstance(descriptors, dict) or not descriptors:
        return [None]

    agent_types = {
        _normalize_lifecycle_agent_type(descriptor.get("agent_type"))
        for descriptor in descriptors.values()
        if isinstance(descriptor, dict)
    }
    if not agent_types:
        return [None]
    return sorted(
        agent_types,
        key=lambda value: (value is None, str(value).casefold(), str(value)),
    )


def _lifecycle_agent_type_label(agent_type: str | None) -> str:
    if agent_type is None:
        return LIFECYCLE_UNASSIGNED_AGENT_TYPE_LABEL
    if agent_type == LIFECYCLE_ANY_AGENT_TYPE:
        return "All agents (legacy wildcard)"
    return agent_type


def _default_lifecycle_rule_rows(
    colors: list[str],
    agent_types: list[str | None] | None = None,
) -> list[dict[str, Any]]:
    resolved_agent_types = (
        list(agent_types)
        if agent_types is not None
        else [LIFECYCLE_ANY_AGENT_TYPE]
    )
    return [
        {
            "enabled": True,
            "agent_type": agent_type,
            "color": color,
            "action": "activate",
            "budget": 0 if color == "white" else 1,
            "reason": "",
        }
        for agent_type in resolved_agent_types
        for color in colors
    ]


def _normalize_lifecycle_rule_rows(raw_rows: Any) -> list[dict[str, Any]]:
    if isinstance(raw_rows, pd.DataFrame):
        records = raw_rows.to_dict(orient="records")
    elif isinstance(raw_rows, list):
        records = raw_rows
    else:
        records = []

    normalized_rows: list[dict[str, Any]] = []
    for row in records:
        if not isinstance(row, dict):
            continue
        agent_type = _normalize_lifecycle_agent_type(
            row.get("agent_type"),
            missing="agent_type" not in row,
        )
        color = str(row.get("color", "")).strip().lower()
        if not color:
            continue
        action = str(row.get("action", "activate")).strip().lower()
        if action not in {"activate", "terminate"}:
            action = "activate"
        budget_raw = row.get("budget", row.get("depth", 1))
        try:
            budget = int(budget_raw)
        except (TypeError, ValueError):
            budget = 1
        normalized_rows.append(
            {
                "enabled": bool(row.get("enabled", color != "white")),
                "agent_type": agent_type,
                "color": color,
                "action": action,
                "budget": budget,
                "reason": str(row.get("reason", "")).strip(),
            }
        )
    return normalized_rows


def _lifecycle_rows_signature(
    colors: list[str],
    agent_types: list[str | None] | None = None,
) -> tuple[str, ...]:
    resolved_agent_types = (
        list(agent_types)
        if agent_types is not None
        else [LIFECYCLE_ANY_AGENT_TYPE]
    )
    return (
        *(f"color:{color}" for color in colors),
        *(
            "agent_type:null" if value is None else f"agent_type:{value}"
            for value in resolved_agent_types
        ),
    )


def _ensure_lifecycle_rule_rows_initialized() -> list[dict[str, Any]]:
    colors = _extract_locked_lifecycle_colors()
    agent_types = _extract_lifecycle_agent_types()
    signature = _lifecycle_rows_signature(colors, agent_types)
    stored_signature = st.session_state.get("lifecycle_rule_source_signature")
    stored_rows = st.session_state.get("lifecycle_rule_rows", [])
    if (
        signature != stored_signature
        or not isinstance(stored_rows, list)
        or not stored_rows
    ):
        rows = _default_lifecycle_rule_rows(colors, agent_types)
        st.session_state.lifecycle_rule_rows = rows
        st.session_state.lifecycle_rule_source_signature = signature
        return rows
    rows = _normalize_lifecycle_rule_rows(stored_rows)
    st.session_state.lifecycle_rule_rows = rows
    return rows


def _build_locked_lifecycle_payload(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rules: list[dict[str, Any]] = []
    rule_id_counts: dict[str, int] = {}
    for row in _normalize_lifecycle_rule_rows(rows):
        zero_budget_activation = (
            row["action"] == "activate" and row["budget"] == 0
        )
        if not row["enabled"] and not zero_budget_activation:
            continue
        if row["budget"] < 0:
            raise ValueError(f"Lifecycle budget must be >= 0 for color '{row['color']}'")
        agent_type = row["agent_type"]
        if agent_type == LIFECYCLE_ANY_AGENT_TYPE:
            rule_stem = row["color"]
        else:
            type_stem = "unassigned" if agent_type is None else str(agent_type)
            rule_stem = f"{type_stem}_{row['color']}"
        rule_stem = (
            re.sub(r"[^a-zA-Z0-9_]+", "_", rule_stem).strip("_").lower()
            or "lifecycle"
        )
        base_rule_id = f"rule_{rule_stem}"
        rule_id_counts[base_rule_id] = rule_id_counts.get(base_rule_id, 0) + 1
        duplicate_index = rule_id_counts[base_rule_id]
        rule_id = (
            base_rule_id
            if duplicate_index == 1
            else f"{base_rule_id}_{duplicate_index}"
        )

        rules.append(
            {
                "rule_id": rule_id,
                "target_element_type": "agent",
                "agent_type": agent_type,
                "layer_id": None,
                "trigger_color": row["color"],
                "budget": int(row["budget"]),
                "action": row["action"],
                "reason": row["reason"],
            }
        )
    return {"rules": rules}


def _reset_lifecycle_configuration_state() -> None:
    st.session_state.lifecycle_locked = False
    st.session_state.lifecycle_locked_payload = None
    st.session_state.lifecycle_rule_rows = []
    st.session_state.lifecycle_rule_source_signature = None
    st.session_state.lifecycle_lock_error = None


def lock_lifecycle_configuration() -> dict[str, Any]:
    require_runtime_authoring(st.session_state, locking=True, own_lock="lifecycle_locked")
    rows = _normalize_lifecycle_rule_rows(st.session_state.get("lifecycle_rule_rows", []))
    payload = _build_locked_lifecycle_payload(rows)
    st.session_state.lifecycle_rule_rows = rows
    st.session_state.lifecycle_locked = True
    st.session_state.lifecycle_locked_payload = payload
    st.session_state.lifecycle_lock_error = None
    return payload


def _locked_lifecycle_rule_rows() -> list[dict[str, Any]]:
    """Inspect frozen values without initializing defaults or mutating drafts."""
    rows = _normalize_lifecycle_rule_rows(st.session_state.get("lifecycle_rule_rows", []))
    payload = st.session_state.get("lifecycle_locked_payload") or {"rules": []}
    try:
        if rows and _build_locked_lifecycle_payload(rows) == payload:
            return rows
    except ValueError:
        # A stale authoring draft must not replace the frozen display values.
        pass
    return _normalize_lifecycle_rule_rows([
        {"enabled": True, "agent_type": rule.get("agent_type", "*"),
         "color": rule.get("trigger_color"), "budget": rule.get("budget"),
         "action": rule.get("action", "activate"), "reason": rule.get("reason", "")}
        for rule in payload.get("rules", []) if isinstance(rule, dict)
    ])


def unlock_lifecycle_configuration() -> None:
    """Release the frozen payload while retaining the actual authoring values."""
    require_runtime_authoring(st.session_state)
    if not st.session_state.get("lifecycle_locked"):
        return
    rows = _locked_lifecycle_rule_rows()
    st.session_state.lifecycle_rule_rows = rows
    if st.session_state.get("lifecycle_rule_source_signature") is None:
        st.session_state.lifecycle_rule_source_signature = _lifecycle_rows_signature(
            _extract_locked_lifecycle_colors(), _extract_lifecycle_agent_types())
    st.session_state.lifecycle_locked = False
    st.session_state.lifecycle_locked_payload = None
    st.session_state.lifecycle_lock_error = None


def _lifecycle_unlock_is_blocked() -> bool:
    return runtime_policy_unlock_is_blocked(st.session_state)


def _lifecycle_lock_error_guidance(error: Any) -> str:
    """Translate a stored diagnostic into stable user-facing guidance."""

    if "budget" in str(error or "").casefold():
        return "Set every lifecycle budget to 0 or greater, then try again."
    return "Review the lifecycle rows and correct the invalid values before trying again."


def _locked_lifecycle_summary(payload: Any) -> str:
    rules = list(payload.get("rules", []) or []) if isinstance(payload, dict) else []
    agent_types = {
        str(rule.get("agent_type"))
        for rule in rules
        if isinstance(rule, dict) and rule.get("agent_type") not in {None, "*"}
    }
    colours = {
        str(rule.get("trigger_color"))
        for rule in rules
        if isinstance(rule, dict) and str(rule.get("trigger_color") or "").strip()
    }
    return metrics_line(
        f"{len(rules)} lifecycle rules",
        f"{len(agent_types)} agent types",
        f"{len(colours)} colours",
    )


@st.fragment
def _render_lifecycle_configuration_section(
    *,
    configuration_fragment_key: str | None = None,
    show_guidance: bool = True,
) -> None:
    """Render the lifecycle budget editor, lock controls and summaries.

    ``show_guidance=False`` hides only the explanatory intro and footer
    captions for hosts that present the section inside an already-explained
    layout. Validation, prerequisites, errors and locked summaries always
    render; the default keeps the standalone output unchanged.
    """
    st.divider()
    st.header(
        "Lifecycle Configuration",
        help=(
            "Set the execution budget for each agent type and decision-point colour. "
            "A budget of 0 keeps the matching agent inactive. Unassigned applies "
            "to agents without an Agent Type; white rows start at budget 0."
        ) if show_guidance else None,
    )

    if st.session_state.get("simulation_headless_project_active"):
        st.caption("Read only: a simulation is active or its status is unavailable.")
        return

    if not st.session_state.get("abm_design_locked", False) and not st.session_state.get("lifecycle_locked"):
        render_prerequisite(
            "ABM Design",
            "Lock ABM Design to continue.",
        )
        return

    locked = bool(st.session_state.get("lifecycle_locked", False))
    rows = _locked_lifecycle_rule_rows() if locked else _ensure_lifecycle_rule_rows_initialized()
    signature = st.session_state.get("lifecycle_rule_source_signature") or (
        "color:white",
    )
    signature_digest = hashlib.sha256(
        repr(tuple(signature)).encode("utf-8")
    ).hexdigest()[:16]
    editor_rows = [
        {
            **row,
            "agent_type_label": _lifecycle_agent_type_label(
                row.get("agent_type")
            ),
        }
        for row in rows
    ]
    editor_key = f"lifecycle_rule_editor__{signature_digest}"
    edited_rows = st.data_editor(
        pd.DataFrame(editor_rows),
        hide_index=True,
        num_rows="fixed",
        disabled=True if locked else ["agent_type_label", "color"],
        key=editor_key + "__locked" if locked else editor_key,
        column_order=[
            "agent_type_label",
            "color",
            "budget",
        ],
        column_config={
            "agent_type_label": st.column_config.TextColumn("agent type"),
            "color": st.column_config.TextColumn("color"),
            "budget": st.column_config.NumberColumn(
                "budget",
                min_value=0,
                step=1,
                required=True,
            ),
        },
    )
    if not locked:
        edited_records = edited_rows.to_dict(orient="records")
        for index, record in enumerate(edited_records):
            record["agent_type"] = rows[index]["agent_type"]
        st.session_state.lifecycle_rule_rows = _normalize_lifecycle_rule_rows(
            edited_records
        )

        if configuration_action_triggered(
            st.button(
                'Lock Lifecycle Configuration',
                width='stretch',
                key='lock_lifecycle_configuration_btn',
                **configuration_event_kwargs(
                    configuration_fragment_key, 'lock_lifecycle_configuration_btn',
                ),
            ),
            'lock_lifecycle_configuration_btn',
        ):
            try:
                lock_lifecycle_configuration()
                request_configuration_refresh(configuration_fragment_key)
            except ValueError as exc:
                st.session_state.lifecycle_lock_error = str(exc)

        if st.session_state.get("lifecycle_lock_error"):
            render_issue(
                "error",
                "Lifecycle Configuration could not be locked",
                _lifecycle_lock_error_guidance(
                    st.session_state.lifecycle_lock_error
                ),
            )
        return

    locked_payload = st.session_state.get(
        "lifecycle_locked_payload",
        {"rules": []},
    )
    render_locked_summary(_locked_lifecycle_summary(locked_payload))

    lifecycle_unlock_blocked = _lifecycle_unlock_is_blocked()
    if configuration_action_triggered(
        st.button(
            'Unlock Lifecycle Configuration',
            width='stretch',
            key='unlock_lifecycle_configuration_btn',
            **configuration_event_kwargs(
                configuration_fragment_key, 'unlock_lifecycle_configuration_btn',
            ),
            disabled=lifecycle_unlock_blocked,
            help="A simulation is active or its status is unavailable." if lifecycle_unlock_blocked else None,
        ),
        'unlock_lifecycle_configuration_btn',
        allowed=not lifecycle_unlock_blocked,
    ):
        try:
            unlock_lifecycle_configuration()
            request_configuration_refresh(configuration_fragment_key)
        except ValueError as exc:
            st.session_state.lifecycle_lock_error = str(exc)


render_lifecycle_configuration_section = _render_lifecycle_configuration_section
