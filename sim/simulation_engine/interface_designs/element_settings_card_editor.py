"""In-place card editors for Simulation Engine element contracts.

The helpers in this module deliberately stop at the canonical authoring
boundary.  They own Streamlit-only buffers and card rendering, while the main
interface continues to own every descriptor/form/topology transaction.
"""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Mapping, MutableMapping

import streamlit as st

from simulation_engine.contracts.agent_grounding_contract import (
    normalize_agent_pathways,
    validate_agent_profile,
)
from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import design_window_routing
from simulation_engine.interface_designs.ui_feedback import toast_success
from simulation_engine.contracts.abm_colors import ABM_COLOR_ORDER
from simulation_engine.contracts.temporary_exit_configuration import configured_abm_colors
from simulation_engine.sub_agents.agent_prompt_design import (
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4,
    validate_agent_prompt_design,
    validate_authored_items,
    validate_temporary_exit_rules,
)
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    validate_generator_task_limit,
)


CARD_STATE_PREFIX = "element_settings_card_"
CARD_STATE_REGISTRY_KEY = f"{CARD_STATE_PREFIX}state_registry"

SELF_TERMINATION_PLACEHOLDER = (
    "Stop permanently only when the completed action confirms that the "
    "Agent’s objective has been achieved."
)

# Only these keyed rows override the design window's navigation-column sizing.
# Keep the same responsive layout in the original cards and the preview dialog.
TEMPORARY_EXIT_LAYOUT_CSS = """
<style>
div[class*="st-key-temporary_exit_columns_"] [data-testid="stHorizontalBlock"] {
    align-items: stretch;
    flex-wrap: nowrap;
}
div[class*="st-key-temporary_exit_columns_"] [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
    flex: 1 1 0 !important;
    width: 0 !important;
    min-width: 0 !important;
    max-width: none !important;
}
@media (max-width: 720px) {
    div[class*="st-key-temporary_exit_columns_"] [data-testid="stHorizontalBlock"] {
        flex-direction: column;
    }
    div[class*="st-key-temporary_exit_columns_"] [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        flex: 1 1 auto !important;
        width: 100% !important;
    }
}
</style>
"""

PROFILE_VALUE_TEXT = "text"
PROFILE_VALUE_INTEGER = "integer"
PROFILE_VALUE_DECIMAL = "decimal"
PROFILE_VALUE_BOOLEAN = "boolean"
PROFILE_VALUE_NULL = "null"
PROFILE_VALUE_JSON = "json"
PROFILE_VALUE_TYPES = (
    PROFILE_VALUE_TEXT,
    PROFILE_VALUE_INTEGER,
    PROFILE_VALUE_DECIMAL,
    PROFILE_VALUE_BOOLEAN,
    PROFILE_VALUE_NULL,
    PROFILE_VALUE_JSON,
)
PROFILE_VALUE_TYPE_LABELS = {
    PROFILE_VALUE_TEXT: "Text",
    PROFILE_VALUE_INTEGER: "Integer",
    PROFILE_VALUE_DECIMAL: "Decimal",
    PROFILE_VALUE_BOOLEAN: "Yes / No (Boolean)",
    PROFILE_VALUE_NULL: "Empty (null)",
    PROFILE_VALUE_JSON: "JSON value",
}

AGENT_SECTION_PROFILE = "profile"
AGENT_SECTION_PATHWAYS = "relationships"
AGENT_SECTION_TASKS = "tasks"
AGENT_SECTION_BEHAVIOUR = "behaviour"
AGENT_SECTION_TASK_PLANNER = "task_selection"
AGENT_SECTION_DECOMPOSITION = "decomposition"
AGENT_SECTION_TOOL_PLANNING = "tool_planning"
# Legacy lifecycle section ids. Their editors are now Tool Planner subsections;
# restored selections of these ids open the combined panel.
AGENT_SECTION_TERMINATION = "self_termination"
AGENT_SECTION_TEMPORARY_EXIT = "temporary_exit"

AGENT_SECTION_LABELS = {
    AGENT_SECTION_PROFILE: "Profile variables",
    AGENT_SECTION_PATHWAYS: "Variable relationships",
    AGENT_SECTION_TASKS: "Tasks and outcomes",
    AGENT_SECTION_BEHAVIOUR: "Behaviour instructions",
    AGENT_SECTION_TASK_PLANNER: "Task selection rules",
    AGENT_SECTION_DECOMPOSITION: "Decomposition subagent",
    AGENT_SECTION_TOOL_PLANNING: "Tool Planner",
}
AGENT_LEGACY_SECTION_IDS = {
    "Profile": AGENT_SECTION_PROFILE,
    "Pathways": AGENT_SECTION_PATHWAYS,
    "Tasks and Outcomes": AGENT_SECTION_TASKS,
    "Agent Behaviour": AGENT_SECTION_BEHAVIOUR,
    "Task Planner": AGENT_SECTION_TASK_PLANNER,
    "Tool Planner": AGENT_SECTION_TOOL_PLANNING,
    AGENT_SECTION_TERMINATION: AGENT_SECTION_TOOL_PLANNING,
    AGENT_SECTION_TEMPORARY_EXIT: AGENT_SECTION_TOOL_PLANNING,
}

CLUSTER_SECTION_SIMULATION_AGENT = "tasks_behaviour"
CLUSTER_SECTION_TASK_PLANNER = "task_selection"
CLUSTER_SECTION_DECOMPOSITION = "decomposition"
CLUSTER_SECTION_TOOL_PLANNING = "tool_planning"
CLUSTER_SECTION_CHILD_GROUNDING = "child_data"
# Legacy lifecycle section ids, mapped to the combined Tool Planner panel.
CLUSTER_SECTION_TOOL_PLANNER = "self_termination"
CLUSTER_SECTION_TEMPORARY_EXIT = "temporary_exit"

CLUSTER_SECTION_LABELS = {
    CLUSTER_SECTION_SIMULATION_AGENT: "Tasks and behaviour",
    CLUSTER_SECTION_TASK_PLANNER: "Task selection rules",
    CLUSTER_SECTION_DECOMPOSITION: "Decomposition subagent",
    CLUSTER_SECTION_TOOL_PLANNING: "Tool Planner",
    CLUSTER_SECTION_CHILD_GROUNDING: "Child agent data",
}
CLUSTER_LEGACY_SECTION_IDS = {
    "Simulation Agent": CLUSTER_SECTION_SIMULATION_AGENT,
    "Task Planner": CLUSTER_SECTION_TASK_PLANNER,
    "Tool Planner": CLUSTER_SECTION_TOOL_PLANNING,
    "Child Grounding": CLUSTER_SECTION_CHILD_GROUNDING,
    CLUSTER_SECTION_TOOL_PLANNER: CLUSTER_SECTION_TOOL_PLANNING,
    CLUSTER_SECTION_TEMPORARY_EXIT: CLUSTER_SECTION_TOOL_PLANNING,
}

TOOL_PLANNER_INSTRUCTIONS_PLACEHOLDER = (
    "Guide communication planning and message briefs."
)

# Design sections and the stored draft fields each one edits. Operating
# context is still stored (saved designs load unchanged) but is shown merged
# into Role and saved as part of it.
GENERATOR_CARD_SECTIONS = (
    ("role_operational_scope", "Role", ("role_operational_scope",)),
    ("tool_planning_policy", "When to send", ("tool_planning_policy",)),
    ("content_requirements", "What to send", ("broadcast_policy", "max_tool_tasks", "content_requirements")),
    ("tracking", "Tracking", ("tracking",)),
)
GENERATOR_CARD_FIELDS = tuple(
    (section_id, label) for section_id, label, _ in GENERATOR_CARD_SECTIONS
)
GENERATOR_FIELD_LABELS = {
    "role_operational_scope": "Role",
    "behaviour_domain_context": "Operating context",
    "tool_planning_policy": "When to send",
    "broadcast_policy": "Recipient policy",
    "max_tool_tasks": "Maximum tool tasks per activation",
    "content_requirements": "Message requirements",
    "tracking": "Tracking",
}
GENERATOR_TASK_LIMIT_HELP = (
    "Each individually addressed message uses one task. An allowed ALL "
    "broadcast uses one task and can reach multiple recipients. Higher "
    "limits permit more model calls per activation."
)
GENERATOR_LEGACY_SECTION_IDS = {
    "Role and Operational Scope": "role_operational_scope",
    "Behaviour and Domain Context": "role_operational_scope",
    "Tool Planning Policy": "tool_planning_policy",
    "Broadcast Policy": "content_requirements",
    "Content Requirements": "content_requirements",
    "Role and boundaries": "role_operational_scope",
    "Operating context": "role_operational_scope",
    "Decision rules": "tool_planning_policy",
    "Recipient policy": "content_requirements",
    "Message requirements": "content_requirements",
    "behaviour_domain_context": "role_operational_scope",
    "broadcast_policy": "content_requirements",
}


def merge_generator_role(context: Any, role: Any) -> str:
    """Join the stored Operating context and Role texts, context first."""

    parts = [str(text or "").strip() for text in (context, role)]
    return "\n\n".join(part for part in parts if part)


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _normalize_outcome_key_text(value: Any) -> str:
    """Return an authoring-safe outcome key without weakening validation."""

    normalized = re.sub(r"[^A-Z0-9]+", "_", str(value or "").upper()).strip("_")
    if not normalized:
        return ""
    if not normalized[0].isalpha():
        normalized = f"OPTION_{normalized}"
    return normalized[:64].rstrip("_")


def _normalize_outcome_options(value: Any) -> Any:
    """Normalize option keys while preserving malformed data for validation."""

    if not isinstance(value, list):
        return deepcopy(value)
    normalized = []
    for option in value:
        if not isinstance(option, Mapping):
            normalized.append(deepcopy(option))
            continue
        option_copy = deepcopy(dict(option))
        if "key" in option_copy:
            option_copy["key"] = _normalize_outcome_key_text(option_copy["key"])
        normalized.append(option_copy)
    return normalized


def _normalize_authored_item_outcome_keys(value: Any) -> Any:
    """Normalize authored outcome keys without changing any other JSON fields."""

    if not isinstance(value, list):
        return deepcopy(value)
    normalized = []
    for item in value:
        if not isinstance(item, Mapping):
            normalized.append(deepcopy(item))
            continue
        item_copy = deepcopy(dict(item))
        outcome = item_copy.get("outcome_contract")
        if isinstance(outcome, Mapping):
            outcome_copy = deepcopy(dict(outcome))
            if "options" in outcome_copy:
                outcome_copy["options"] = _normalize_outcome_options(
                    outcome_copy["options"]
                )
            item_copy["outcome_contract"] = outcome_copy
        normalized.append(item_copy)
    return normalized


def canonical_fingerprint(value: Any) -> str:
    """Return a stable fingerprint for canonical editor source content."""

    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _element_token(element_id: str) -> str:
    return hashlib.sha256(str(element_id).encode("utf-8")).hexdigest()[:16]


def _widget_key(element_id: str, version: int, name: str) -> str:
    return (
        f"{CARD_STATE_PREFIX}widget__{_element_token(element_id)}__"
        f"{int(version)}__{name}"
    )


def _registry(session_state: MutableMapping[str, Any]) -> dict[str, Any]:
    registry = session_state.get(CARD_STATE_REGISTRY_KEY)
    if not isinstance(registry, dict):
        registry = {}
        session_state[CARD_STATE_REGISTRY_KEY] = registry
    return registry


def clear_orphaned_card_state(
    session_state: MutableMapping[str, Any],
    alive_element_ids: set[str],
) -> None:
    """Remove card buffers and widgets belonging to deleted elements."""

    registry = _registry(session_state)
    dead_ids = [element_id for element_id in registry if element_id not in alive_element_ids]
    dead_tokens = {_element_token(element_id) for element_id in dead_ids}
    for element_id in dead_ids:
        registry.pop(element_id, None)
    for key in list(session_state.keys()):
        text = str(key)
        if not text.startswith(f"{CARD_STATE_PREFIX}widget__"):
            continue
        if any(f"__{token}__" in text for token in dead_tokens):
            session_state.pop(key, None)


def _profile_value_type(value: Any) -> str:
    if value is None:
        return PROFILE_VALUE_NULL
    if isinstance(value, bool):
        return PROFILE_VALUE_BOOLEAN
    if isinstance(value, int):
        return PROFILE_VALUE_INTEGER
    if isinstance(value, float):
        return PROFILE_VALUE_DECIMAL
    if isinstance(value, str):
        return PROFILE_VALUE_TEXT
    return PROFILE_VALUE_JSON


def profile_to_cards(profile: Any) -> list[dict[str, Any]]:
    """Convert a canonical profile object to typed, ordered card rows."""

    if profile in (None, ""):
        return []
    if not isinstance(profile, Mapping):
        raise ValueError("Agent profile must be a JSON object")
    rows: list[dict[str, Any]] = []
    for index, (name, value) in enumerate(profile.items(), start=1):
        value_type = _profile_value_type(value)
        editor_value = (
            json.dumps(value, ensure_ascii=False, indent=2)
            if value_type == PROFILE_VALUE_JSON
            else deepcopy(value)
        )
        rows.append(
            {
                "row_id": f"profile-{index}",
                "name": str(name),
                "value_type": value_type,
                "value": editor_value,
            }
        )
    return rows


def _profile_card_value(row: Mapping[str, Any]) -> Any:
    value_type = str(row.get("value_type") or PROFILE_VALUE_TEXT)
    value = row.get("value")
    if value_type == PROFILE_VALUE_TEXT:
        return str(value or "")
    if value_type == PROFILE_VALUE_INTEGER:
        if isinstance(value, bool):
            raise ValueError("Integer profile values cannot be booleans")
        return int(value)
    if value_type == PROFILE_VALUE_DECIMAL:
        if isinstance(value, bool):
            raise ValueError("Decimal profile values cannot be booleans")
        return float(value)
    if value_type == PROFILE_VALUE_BOOLEAN:
        return bool(value)
    if value_type == PROFILE_VALUE_NULL:
        return None
    if value_type == PROFILE_VALUE_JSON:
        if isinstance(value, str):
            return json.loads(
                value,
                parse_constant=lambda token: (_ for _ in ()).throw(
                    ValueError(f"Unsupported JSON constant: {token}")
                ),
            )
        return _json_copy(value)
    raise ValueError(f"Unsupported profile value type: {value_type}")


def profile_from_cards(rows: Any) -> dict[str, Any]:
    """Convert typed profile rows to the existing validated canonical object."""

    if not isinstance(rows, list):
        raise ValueError("Profile card rows must be a list")
    profile: dict[str, Any] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Every profile card row must be an object")
        name = str(row.get("name") or "").strip()
        if not name:
            raise ValueError("Every profile variable needs a name")
        profile[name] = _profile_card_value(row)
    return validate_agent_profile(profile)


def _validated_profile_cards(value: Any) -> list[dict[str, Any]]:
    return profile_to_cards(validate_agent_profile(value))


def pathways_to_cards(pathways: Any) -> list[dict[str, Any]]:
    """Convert normalized edge/chain records to lossless guided card rows."""

    normalized = normalize_agent_pathways(pathways)
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(normalized or [], start=1):
        payload = deepcopy(record)
        kind = str(record.get("kind") or "").strip().lower()
        if kind == "edge":
            row = {
                "row_id": f"pathway-{index}",
                "kind": "edge",
                "source_var": str(record.get("source_var") or ""),
                "target_var": str(record.get("target_var") or ""),
                "mechanisms": [str(record.get("mechanism") or "")],
                "mechanism_storage": "edge",
                "payload": payload,
            }
        else:
            if isinstance(record.get("entries"), list):
                mechanisms = [
                    str(entry.get("mechanism", entry.get("reasoning", "")) or "")
                    for entry in record["entries"]
                ]
                storage = "entries"
            else:
                mechanisms = [str(item or "") for item in record.get("reasonings", [])]
                storage = "reasonings"
            row = {
                "row_id": f"pathway-{index}",
                "kind": "pathway",
                "variables": list(record.get("variables", []) or []),
                "mechanisms": mechanisms,
                "mechanism_storage": storage,
                "payload": payload,
            }
        rows.append(row)
    return rows


def pathways_from_cards(rows: Any) -> list[dict[str, Any]] | None:
    """Convert guided edge/chain cards to the existing canonical pathways."""

    if not isinstance(rows, list):
        raise ValueError("Pathway card rows must be a list")
    records: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Every pathway card row must be an object")
        payload = deepcopy(row.get("payload"))
        record = payload if isinstance(payload, dict) else {}
        kind = str(row.get("kind") or "").strip().lower()
        mechanisms = [str(item).strip() for item in row.get("mechanisms", [])]
        if kind == "edge":
            record.update(
                {
                    "kind": "edge",
                    "source_var": str(row.get("source_var") or "").strip(),
                    "target_var": str(row.get("target_var") or "").strip(),
                    "mechanism": mechanisms[0] if mechanisms else "",
                    "group_size": 2,
                }
            )
        elif kind == "pathway":
            variables = [str(item).strip() for item in row.get("variables", [])]
            record.update(
                {
                    "kind": "pathway",
                    "variables": variables,
                    "group_size": len(variables),
                }
            )
            storage = str(row.get("mechanism_storage") or "entries")
            if storage == "reasonings":
                record["reasonings"] = mechanisms
            else:
                previous_entries = record.get("entries")
                previous_entries = previous_entries if isinstance(previous_entries, list) else []
                entries: list[dict[str, Any]] = []
                for index, mechanism in enumerate(mechanisms):
                    entry = (
                        deepcopy(previous_entries[index])
                        if index < len(previous_entries)
                        and isinstance(previous_entries[index], Mapping)
                        else {}
                    )
                    entry["mechanism"] = mechanism
                    entries.append(entry)
                record["entries"] = entries
        else:
            raise ValueError("Pathway kind must be edge or pathway")
        records.append(record)
    return normalize_agent_pathways(records)


def authored_items_to_cards(items: Any) -> list[dict[str, Any]]:
    """Convert authored items to card rows with authoring-safe outcome keys."""

    if items in (None, ""):
        return []
    if not isinstance(items, list):
        raise ValueError("Authored items must be a list")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            raise ValueError("Every authored item must be an object")
        outcome = item.get("outcome_contract")
        outcome = dict(outcome) if isinstance(outcome, Mapping) else {}
        rows.append(
            {
                "row_id": f"authored-{index}",
                "item_id": str(item.get("item_id") or f"A{index}"),
                "kind": str(item.get("kind") or "question"),
                "text": str(item.get("text") or ""),
                "authored_subitem_ordinal": item.get(
                    "authored_subitem_ordinal", index
                ),
                "outcome_mode": str(outcome.get("mode") or "catalogue"),
                "options": _normalize_outcome_options(
                    list(outcome.get("options", []) or [])
                ),
            }
        )
    return rows


def authored_items_from_cards(rows: Any) -> list[dict[str, Any]]:
    """Convert task/outcome card rows to the strict existing authored schema."""

    if not isinstance(rows, list):
        raise ValueError("Authored item card rows must be a list")
    items = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Every authored item card row must be an object")
        items.append(
            {
                "item_id": str(row.get("item_id") or "").strip(),
                "kind": str(row.get("kind") or "").strip(),
                "text": str(row.get("text") or ""),
                "authored_subitem_ordinal": row.get("authored_subitem_ordinal"),
                "outcome_contract": {
                    "mode": str(row.get("outcome_mode") or "").strip(),
                    "options": _normalize_outcome_options(
                        list(row.get("options", []) or [])
                    ),
                },
            }
        )
    return validate_authored_items(items)


def _validated_authored_item_cards(value: Any) -> list[dict[str, Any]]:
    return authored_items_to_cards(
        validate_authored_items(_normalize_authored_item_outcome_keys(value))
    )


def parse_task_limit_input(raw_text: Any, *, generator_id: Any) -> int:
    """Convert one editor text entry to the shared validated integer."""
    digits = str(raw_text if raw_text is not None else "").strip()
    if not digits.isascii() or not digits.isdecimal():
        raise ValueError("Enter a whole number of 1 or greater")
    return validate_generator_task_limit(int(digits), generator_id=generator_id)


def generator_draft_to_cards(draft: Any) -> list[dict[str, Any]]:
    """Map the canonical generator builder draft to ordered card values."""

    value = dict(draft) if isinstance(draft, Mapping) else {}
    value["role_operational_scope"] = merge_generator_role(
        value.get("behaviour_domain_context"), value.get("role_operational_scope")
    )
    value["behaviour_domain_context"] = ""
    # Seed the widget card with the saved integer's exact string so opening an
    # untouched design does not mark it dirty; typing stays raw text.
    value["max_tool_tasks"] = str(
        value.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS)
    )
    return [
        {"field": field_name, "label": label, "value": deepcopy(value.get(field_name, ""))}
        for field_name, label in GENERATOR_FIELD_LABELS.items()
    ]


def _fold_generator_role_cards(state: MutableMapping[str, Any]) -> bool:
    """Merge a separate Operating context card (restored checkpoint) into Role."""

    cards = {str(card.get("field")): card for card in state.get("cards", []) if isinstance(card, Mapping)}
    context = cards.get("behaviour_domain_context")
    if context is None or not str(context.get("value") or "").strip():
        return False
    role = cards.setdefault(
        "role_operational_scope",
        {"field": "role_operational_scope", "label": "Role", "value": ""},
    )
    role["value"] = merge_generator_role(context["value"], role.get("value"))
    context["value"] = ""
    state["cards"] = [
        cards.get(name, {"field": name, "label": label, "value": ""})
        for name, label in GENERATOR_FIELD_LABELS.items()
    ]
    return True


def generator_draft_from_cards(
    cards: Any,
    *,
    narrative: str = "",
    generator_id: Any = "",
) -> dict[str, Any]:
    """Map generator card values back to canonical builder state v3."""

    if not isinstance(cards, list):
        raise ValueError("Generator contract cards must be a list")
    values = {
        str(card.get("field")): deepcopy(card.get("value"))
        for card in cards
        if isinstance(card, Mapping)
    }
    values["role_operational_scope"] = merge_generator_role(
        values.get("behaviour_domain_context"), values.get("role_operational_scope")
    )
    values["behaviour_domain_context"] = ""
    # Card-to-candidate boundary: convert the raw widget text once, before
    # normalize_editor_draft sees the draft.
    values["max_tool_tasks"] = parse_task_limit_input(
        values.get("max_tool_tasks", ""), generator_id=generator_id
    )
    draft = {
        "schema_version": cbh.GENERATOR_CONTRACT_EDITOR_SCHEMA_VERSION,
        "contract_kind": cbh.CONTRACT_KIND_GENERATOR,
        "narrative": str(narrative or ""),
        **values,
    }
    return cbh.normalize_editor_draft(
        draft,
        contract_kind=cbh.CONTRACT_KIND_GENERATOR,
        narrative=narrative,
    )


def _source_agent_payload(
    profile: Any,
    pathways: Any,
    prompt_design: Any,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> dict[str, Any]:
    source = {
        "profile": deepcopy(profile),
        "pathways": deepcopy(pathways),
        "prompt_design": deepcopy(prompt_design),
        "self_termination_access": bool(self_termination_access),
    }
    if temporary_exit_access:
        source["temporary_exit_access"] = True
    return source


def _new_agent_state(
    profile: Any,
    pathways: Any,
    prompt_design: Any,
    self_termination_access: bool,
    *,
    version: int = 0,
    temporary_exit_access: bool = False,
) -> dict[str, Any]:
    design = dict(prompt_design) if isinstance(prompt_design, Mapping) else {}
    source = _source_agent_payload(
        profile, pathways, prompt_design, self_termination_access,
        temporary_exit_access,
    )
    return {
        "kind": "agent",
        "version": int(version),
        "source_fingerprint": canonical_fingerprint(source),
        "dirty": False,
        "expanded_section": AGENT_SECTION_PROFILE,
        "task_planner_instructions": str(
            design.get("task_planner_instructions", "") or ""
        ),
        "responder_instructions": str(
            design.get("responder_instructions", "") or ""
        ),
        "decomposition_instructions": str(design.get("decomposition_instructions", "") or ""),
        "tool_planner_instructions": str(design.get("tool_planner_instructions", "") or ""),
        "sharing_policy_text": (
            json.dumps(design["sharing_policy"], ensure_ascii=False, indent=2)
            if "sharing_policy" in design else ""
        ),
        "authored_task": str(design.get("authored_task", "") or ""),
        "termination_condition": str(
            design.get("termination_condition", "") or ""
        ),
        "temporary_exit_rules": deepcopy(design.get("temporary_exit_rules", [])),
        "profile_rows": profile_to_cards(profile),
        "pathway_rows": pathways_to_cards(pathways),
        "authored_item_rows": authored_items_to_cards(
            design.get("authored_items", [])
        ),
        "validation_error": "",
    }


LIFECYCLE_DRAFT_FIELDS = (
    ("termination_condition", "self_termination_access"),
    ("temporary_exit_rules", "temporary_exit_access"),
)


def _carry_lifecycle_drafts(
    state: dict[str, Any],
    previous: Any,
    *,
    self_termination_access: bool,
    temporary_exit_access: bool,
) -> dict[str, Any]:
    """Keep lifecycle drafts that the canonical design omits.

    A disabled permission removes its field from the canonical design, so a
    rebuilt buffer would otherwise lose it. The draft stays hidden while the
    permission is off and returns as an unsaved edit when it is re-enabled.
    """

    if not isinstance(previous, Mapping):
        return state
    access = {
        "self_termination_access": bool(self_termination_access),
        "temporary_exit_access": bool(temporary_exit_access),
    }
    for field, permission in LIFECYCLE_DRAFT_FIELDS:
        draft = previous.get(field)
        has_draft = bool(draft.strip()) if isinstance(draft, str) else bool(draft)
        current = state.get(field)
        has_current = bool(current.strip()) if isinstance(current, str) else bool(current)
        if has_current or not has_draft:
            continue
        state[field] = deepcopy(draft)
        if access[permission]:
            state["dirty"] = True
    return state


def _lifecycle_field_enabled(
    field: str, *, self_termination_access: bool, temporary_exit_access: bool,
) -> bool:
    if field == "termination_condition":
        return bool(self_termination_access)
    if field == "temporary_exit_rules":
        return bool(temporary_exit_access)
    return True


def normalize_section_id(kind: Any, section_id: Any) -> Any:
    """Map legacy or restored Design section ids onto the current panels."""

    legacy = {
        "agent": AGENT_LEGACY_SECTION_IDS,
        "cluster": CLUSTER_LEGACY_SECTION_IDS,
        "generator": GENERATOR_LEGACY_SECTION_IDS,
    }.get(kind)
    if legacy is None or section_id is None:
        return section_id
    return legacy.get(str(section_id), section_id)


def ensure_agent_state(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    profile: Any,
    pathways: Any,
    prompt_design: Any,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> dict[str, Any]:
    registry = _registry(session_state)
    existing = registry.get(element_id)
    source = _source_agent_payload(
        profile, pathways, prompt_design, self_termination_access,
        temporary_exit_access,
    )
    fingerprint = canonical_fingerprint(source)
    if not isinstance(existing, dict) or existing.get("kind") != "agent":
        existing = _new_agent_state(
            profile, pathways, prompt_design, self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
        registry[element_id] = existing
    elif not existing.get("dirty") and existing.get("source_fingerprint") != fingerprint:
        previous = existing
        existing = _carry_lifecycle_drafts(
            _new_agent_state(
                profile,
                pathways,
                prompt_design,
                self_termination_access,
                version=int(existing.get("version", 0)) + 1,
                temporary_exit_access=temporary_exit_access,
            ),
            previous,
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
        existing["expanded_section"] = previous.get(
            "expanded_section", existing["expanded_section"]
        )
        registry[element_id] = existing
    return existing


def mark_agent_saved(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    profile: Any,
    pathways: Any,
    prompt_design: Any,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> None:
    registry = _registry(session_state)
    previous = registry.get(element_id)
    registry[element_id] = _carry_lifecycle_drafts(
        _new_agent_state(
            profile,
            pathways,
            prompt_design,
            self_termination_access,
            version=(int(previous.get("version", 0)) + 1 if isinstance(previous, dict) else 0),
            temporary_exit_access=temporary_exit_access,
        ),
        previous,
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
    )


def render_preview_agent_identity_fields(state: dict[str, Any], element_id: str) -> None:
    """Compose the native grounding editors without a second save owner."""
    st.markdown("**Profile variables**")
    _render_profile_card(state, element_id)
    st.markdown("**Variable relationships**")
    _render_pathways_card(
        state, element_id,
        [str(row.get("name") or "").strip() for row in state["profile_rows"]
         if str(row.get("name") or "").strip()],
        compact=True,
    )


def preview_agent_identity_candidate(state: Mapping[str, Any]) -> dict[str, Any]:
    """Validate grounding only; unfinished prompt drafts are independent."""
    if any(state.get(f"advanced_{name}_pending") for name in ("profile", "pathways")):
        raise ValueError("Apply or correct the pending Identity JSON before saving.")
    return {
        "profile": profile_from_cards(state.get("profile_rows", [])),
        "pathways": pathways_from_cards(state.get("pathway_rows", [])),
    }


def preview_agent_identity_dirty(state: Mapping[str, Any], profile: Any, pathways: Any) -> bool:
    try:
        candidate = preview_agent_identity_candidate(state)
        return candidate != {"profile": profile, "pathways": normalize_agent_pathways(pathways)}
    except (TypeError, ValueError):
        return True


def reconcile_preview_agent_save(
    state: dict[str, Any], *, profile: Any, pathways: Any, prompt_design: Any,
    self_termination_access: bool, temporary_exit_access: bool = False,
) -> None:
    """Advance the canonical baseline without replacing any uncommitted fields.

    Both Preview save scopes call this after their transaction. Keeping the
    same rows, versions and selection memory avoids remounting pending editors.
    Original's whole-design mark_agent_saved remains unchanged.
    """
    state["source_fingerprint"] = canonical_fingerprint(_source_agent_payload(
        profile, pathways, prompt_design, self_termination_access, temporary_exit_access,
    ))
    design = dict(prompt_design) if isinstance(prompt_design, Mapping) else {}
    dirty = preview_agent_identity_dirty(state, profile, pathways)
    for field in ("authored_task", "responder_instructions", "task_planner_instructions",
                  "termination_condition", "decomposition_instructions",
                  "tool_planner_instructions", "sharing_policy_text"):
        if not _lifecycle_field_enabled(
            field, self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        ):
            continue
        expected = (json.dumps(design["sharing_policy"], ensure_ascii=False, indent=2)
                    if field == "sharing_policy_text" and "sharing_policy" in design
                    else design.get(field, ""))
        dirty |= str(state.get(field) or "").strip() != str(expected or "").strip()
    if state.get("authored_item_rows") or design.get("authored_items"):
        try:
            dirty |= authored_items_from_cards(state.get("authored_item_rows", [])) != design.get("authored_items", [])
        except (TypeError, ValueError):
            dirty = True
    if temporary_exit_access:
        dirty |= state.get("temporary_exit_rules", []) != design.get("temporary_exit_rules", [])
    dirty |= bool(state.get("advanced_agent_items_pending"))
    state["dirty"] = dirty



def rebase_cluster_child_prompt_state(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    profile: Any,
    pathways: Any,
    prompt_design: Any,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> None:
    """Refresh a published child prompt without discarding individual edits."""

    registry = _registry(session_state)
    existing = registry.get(element_id)
    if not isinstance(existing, dict) or existing.get("kind") != "agent":
        return
    if not existing.get("dirty"):
        registry[element_id] = _carry_lifecycle_drafts(
            _new_agent_state(
                profile,
                pathways,
                prompt_design,
                self_termination_access,
                version=int(existing.get("version", 0)) + 1,
                temporary_exit_access=temporary_exit_access,
            ),
            existing,
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
        return

    design = dict(prompt_design) if isinstance(prompt_design, Mapping) else {}
    existing["task_planner_instructions"] = str(
        design.get("task_planner_instructions", "") or ""
    )
    existing["decomposition_instructions"] = str(design.get("decomposition_instructions", "") or "")
    existing["tool_planner_instructions"] = str(design.get("tool_planner_instructions", "") or "")
    existing["sharing_policy_text"] = (
        json.dumps(design["sharing_policy"], ensure_ascii=False, indent=2)
        if "sharing_policy" in design else ""
    )
    existing["responder_instructions"] = str(
        design.get("responder_instructions", "") or ""
    )
    existing["authored_task"] = str(design.get("authored_task", "") or "")
    existing["authored_item_rows"] = authored_items_to_cards(
        design.get("authored_items", [])
    )
    # Shared lifecycle values replace enabled drafts; disabled ones stay hidden.
    if self_termination_access or design.get("termination_condition"):
        existing["termination_condition"] = str(
            design.get("termination_condition", "") or ""
        )
    if temporary_exit_access or design.get("temporary_exit_rules"):
        existing["temporary_exit_rules"] = deepcopy(
            design.get("temporary_exit_rules", [])
        )
    existing["source_fingerprint"] = canonical_fingerprint(
        _source_agent_payload(
            profile,
            pathways,
            prompt_design,
            self_termination_access,
            temporary_exit_access,
        )
    )
    existing["version"] = int(existing.get("version", 0)) + 1
    existing["validation_error"] = ""
    existing["pending_toast"] = (
        "Cluster design updated; unsaved profile and relationship edits were preserved"
    )


def rebase_agent_profile_state(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    profile: Any,
    pathways: Any,
    prompt_design: Any,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> None:
    """Rebase card drafts onto imported canonical profile data.

    A child without card state stays absent so its panel initializes from the
    imported canonical profile.  A clean card state is recreated wholesale.
    A dirty card state keeps every unrelated draft while its profile rows and
    the cached Advanced Profile JSON are replaced with the imported values.
    """

    registry = _registry(session_state)
    existing = registry.get(element_id)
    if not isinstance(existing, dict) or existing.get("kind") != "agent":
        return
    pending_json = any(
        existing.get(f"advanced_{name}_pending", False)
        for name in ("pathways", "agent_items")
    )
    if not existing.get("dirty") and not pending_json:
        registry[element_id] = _carry_lifecycle_drafts(
            _new_agent_state(
                profile,
                pathways,
                prompt_design,
                self_termination_access,
                version=int(existing.get("version", 0)) + 1,
                temporary_exit_access=temporary_exit_access,
            ),
            existing,
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
        registry[element_id]["expanded_section"] = existing.get(
            "expanded_section", AGENT_SECTION_PROFILE
        )
        return

    design = dict(prompt_design) if isinstance(prompt_design, Mapping) else {}
    existing["profile_rows"] = profile_to_cards(profile)
    existing["advanced_profile_json"] = json.dumps(
        profile, ensure_ascii=False, indent=2
    )
    existing["advanced_profile_applied_json"] = existing["advanced_profile_json"]
    existing["advanced_profile_pending"] = False
    existing["source_fingerprint"] = canonical_fingerprint(
        _source_agent_payload(
            profile,
            pathways,
            prompt_design,
            self_termination_access,
            temporary_exit_access,
        )
    )
    existing["version"] = int(existing.get("version", 0)) + 1
    existing["validation_error"] = ""

    canonical_texts = {
        "task_planner_instructions": str(
            design.get("task_planner_instructions", "") or ""
        ),
        "responder_instructions": str(
            design.get("responder_instructions", "") or ""
        ),
        "decomposition_instructions": str(design.get("decomposition_instructions", "") or ""),
        "tool_planner_instructions": str(design.get("tool_planner_instructions", "") or ""),
        "sharing_policy_text": (
            json.dumps(design["sharing_policy"], ensure_ascii=False, indent=2)
            if "sharing_policy" in design else ""
        ),
        "authored_task": str(design.get("authored_task", "") or ""),
        "termination_condition": str(
            design.get("termination_condition", "") or ""
        ),
    }
    unrelated_drafts_differ = any(
        str(existing.get(field_name, "") or "") != canonical_value
        for field_name, canonical_value in canonical_texts.items()
        if _lifecycle_field_enabled(
            field_name, self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
    ) or (
        existing.get("pathway_rows") != pathways_to_cards(pathways)
    ) or (
        existing.get("authored_item_rows")
        != authored_items_to_cards(design.get("authored_items", []))
    ) or (
        bool(temporary_exit_access)
        and existing.get("temporary_exit_rules", [])
        != design.get("temporary_exit_rules", [])
    )
    existing["dirty"] = bool(unrelated_drafts_differ or pending_json)


def _next_row_id(rows: list[dict[str, Any]], prefix: str) -> str:
    used = {str(row.get("row_id") or "") for row in rows}
    index = len(rows) + 1
    while f"{prefix}-{index}" in used:
        index += 1
    return f"{prefix}-{index}"


def _mark_dirty_if_changed(state: dict[str, Any], field: str, value: Any) -> None:
    if state.get(field) != value:
        state[field] = deepcopy(value)
        state["dirty"] = True
        state["validation_error"] = ""


def _card_state_for_action(element_id: str) -> dict[str, Any] | None:
    state = _registry(st.session_state).get(str(element_id))
    return state if isinstance(state, dict) else None


def _queue_card_toast(state: dict[str, Any], message: str) -> None:
    state["pending_toast"] = str(message)


def _render_pending_card_toast(state: dict[str, Any]) -> None:
    message = str(state.pop("pending_toast", "") or "")
    if message:
        toast_success(message)


def _set_expanded_section(
    element_id: str,
    section_id: str,
    identity_active_key: str | None = None,
) -> None:
    state = _card_state_for_action(element_id)
    if state is not None:
        state["expanded_section"] = str(
            normalize_section_id(state.get("kind"), section_id)
        )
    if identity_active_key:
        st.session_state[identity_active_key] = False


def set_expanded_section(
    element_id: str,
    section_id: str,
    identity_active_key: str | None = None,
) -> None:
    """Public presentation seam: expand one design card externally.

    Used by the opt-in Preview window's section navigation; the card
    state, registry and identity key ownership are unchanged.
    """

    _set_expanded_section(element_id, section_id, identity_active_key)


def _preview_scalar_widget_changed(element_id: str, field: str, widget_key: str, version: int) -> None:
    """Stage a Preview input before navigation can unmount its editor."""
    state = _card_state_for_action(element_id)
    if state is not None and int(state.get("version", 0)) == version and widget_key in st.session_state:
        _mark_dirty_if_changed(state, field, st.session_state[widget_key])


def _preview_scalar_callback(enabled: bool, element_id: str, field: str, widget_key: str) -> dict[str, Any]:
    if not enabled:
        return {}
    return {"on_change": _preview_scalar_widget_changed, "args": (element_id, field, widget_key, int((_card_state_for_action(element_id) or {}).get("version", 0)))}


def _capture_preview_scalar_widgets(element_id: str, version: int) -> None:
    state = _card_state_for_action(element_id)
    if state is None or int(state.get("version", 0)) != version:
        return
    prefix = "cluster" if state.get("kind") == "cluster" else "agent"
    for suffix, field in (("decomposition", "decomposition_instructions"), ("tool_planner", "tool_planner_instructions"), ("authored_task", "authored_task"), ("responder", "responder_instructions"), ("planner", "task_planner_instructions"), ("termination", "termination_condition")):
        key = _widget_key(element_id, version, f"{prefix}_{suffix}")
        if key in st.session_state:
            _mark_dirty_if_changed(state, field, st.session_state[key])


def _capture_preview_authored_widgets(element_id: str, version: int) -> None:
    state = _card_state_for_action(element_id)
    if state is None or int(state.get("version", 0)) != version:
        return
    prefix = "cluster" if state.get("kind") == "cluster" else "agent"
    selected_key = _widget_key(element_id, version, f"{prefix}_item_selected")
    if selected_key in st.session_state:
        state["preview_authored_selected"] = st.session_state[selected_key]
    rows = deepcopy(state.get("authored_item_rows", []))
    for row in rows:
        token = re.sub(r"[^A-Za-z0-9_-]", "_", row["row_id"])
        for suffix, field in (("id", "item_id"), ("kind", "kind"), ("ordinal", "authored_subitem_ordinal"), ("text", "text"), ("mode", "outcome_mode")):
            key = _widget_key(element_id, version, f"{prefix}_item_{suffix}_{token}")
            if key in st.session_state:
                row[field] = deepcopy(st.session_state[key])
        options = deepcopy(row.get("options", []))
        if row.get("outcome_mode") == "open_response":
            options = [{"key": "OPEN_RESPONSE", "label": "Open response"}]
        else:
            if options == [{"key": "OPEN_RESPONSE", "label": "Open response"}]:
                options = [{"key": "OPTION_1", "label": "Option 1"}]
            for index, option in enumerate(options):
                for suffix in ("key", "label"):
                    key = _widget_key(element_id, version, f"{prefix}_option_{suffix}_{token}_{index}")
                    if key in st.session_state:
                        value = st.session_state[key]
                        option[suffix] = _normalize_outcome_key_text(value) if suffix == "key" else value
        row["options"] = options
        option_selected_key = _widget_key(element_id, version, f"{prefix}_option_selected_{token}")
        if option_selected_key in st.session_state:
            state.setdefault("preview_option_selected", {})[row["row_id"]] = st.session_state[option_selected_key]
    _mark_dirty_if_changed(state, "authored_item_rows", rows)


def _preview_authored_callback(enabled: bool, element_id: str, version: int) -> dict[str, Any]:
    if not enabled:
        return {}
    return {"on_change": _capture_preview_authored_widgets, "args": (element_id, version)}


def _preview_outcome_key_changed(widget_key: str, element_id: str, version: int) -> None:
    _normalize_outcome_key_widget(widget_key)
    _capture_preview_authored_widgets(element_id, version)


def _preview_generator_widget_changed(element_id: str, version: int, field: str) -> None:
    state = _card_state_for_action(element_id)
    if state is None or int(state.get("version", 0)) != version:
        return
    if field == "tracking":
        current = next((c["value"] for c in state["cards"] if c["field"] == field), {})
        value = cbh.normalize_generator_tracking(current)
        for channel in ("trend", "snapshot"):
            enabled_key = _widget_key(element_id, version, f"generator_tracking_{channel}_enabled")
            directive_key = _widget_key(element_id, version, f"generator_tracking_{channel}_directive")
            enabled = bool(st.session_state.get(enabled_key, value[channel]["enabled"]))
            value[channel] = {"enabled": enabled, "directive": str(st.session_state.get(directive_key, value[channel]["directive"]) or "").strip() if enabled else ""}
    else:
        key = _widget_key(element_id, version, "generator_broadcast_policy" if field == "broadcast_policy" else f"generator_{field}")
        if key not in st.session_state:
            return
        value = st.session_state[key]
    for card in state["cards"]:
        if card["field"] == field and card["value"] != value:
            card["value"] = deepcopy(value)
            state["dirty"] = True
            state["validation_error"] = ""
            break


def _preview_generator_callback(enabled: bool, element_id: str, version: int, field: str) -> dict[str, Any]:
    if not enabled:
        return {}
    return {"on_change": _preview_generator_widget_changed, "args": (element_id, version, field)}


def _capture_preview_temporary_exit_widgets(element_id: str, version: int) -> None:
    state = _card_state_for_action(element_id)
    if state is None or int(state.get("version", 0)) != version:
        return
    prefix = "cluster" if state.get("kind") == "cluster" else "agent"
    rows = deepcopy(state.get("temporary_exit_rules", []))
    for index, row in enumerate(rows):
        for suffix, field in (("id", "rule_id"), ("exit", "exit_colors"), ("condition", "condition"), ("return", "return_colors")):
            key = _widget_key(element_id, version, f"{prefix}_rule_{index}_{suffix}")
            if key in st.session_state:
                row[field] = deepcopy(st.session_state[key])
    _mark_dirty_if_changed(state, "temporary_exit_rules", rows)


def _preview_rule_callback(enabled: bool, element_id: str, version: int) -> dict[str, Any]:
    if not enabled:
        return {}
    return {"on_change": _capture_preview_temporary_exit_widgets, "args": (element_id, version)}


def _render_section_card(
    state: dict[str, Any],
    *,
    element_id: str,
    version: int,
    section_id: str,
    position: int,
    label: str,
    summary: str,
    active: bool,
    key_prefix: str,
    help_text: str | None = None,
    identity_active_key: str | None = None,
    compact: bool = False,
) -> Any:
    card = st.container(border=not compact)
    with card:
        st.markdown(f"**{label if compact else str(position) + '. ' + label}**", help=help_text)
        if not compact:
            st.caption(summary)
        if not active:
            st.button(
                f"Edit {label.lower()}",
                key=_widget_key(
                    element_id,
                    version,
                    f"{key_prefix}_edit_{section_id}",
                ),
                width="stretch",
                on_click=_set_expanded_section,
                args=(element_id, section_id, identity_active_key),
            )
    return card


_ADVANCED_JSON_SECTION_LABELS = {
    "profile": "Profile",
    "pathways": "Relationships",
    "agent_items": "Tasks and outcomes",
    "cluster_items": "Tasks and outcomes",
}


def _update_advanced_json_widget(element_id: str, name: str, widget_key: str) -> None:
    """Capture even invalid JSON drafts before navigation or a version change."""
    state = _card_state_for_action(element_id)
    if state is None:
        return
    text = str(st.session_state.get(widget_key, "") or "")
    state[f"advanced_{name}_json"] = text
    state[f"advanced_{name}_pending"] = (
        text != state.get(f"advanced_{name}_applied_json", "")
    )
    if state[f"advanced_{name}_pending"]:
        state["dirty"] = True
    state["validation_error"] = ""


def _apply_advanced_json_action(
    element_id: str,
    name: str,
    parser: Any,
    state_field: str,
    widget_key: str,
    json_value_from_parsed: Any = None,
) -> None:
    state = _card_state_for_action(element_id)
    if state is None:
        return
    try:
        decoded = json.loads(
            str(st.session_state.get(widget_key, "") or ""),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"Unsupported JSON constant: {token}")
            ),
        )
        parsed = parser(decoded)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        state["validation_error"] = str(exc)
        return
    canonical_json_value = (
        json_value_from_parsed(parsed)
        if json_value_from_parsed is not None
        else decoded
    )
    state[state_field] = parsed
    state[f"advanced_{name}_json"] = json.dumps(
        canonical_json_value, ensure_ascii=False, indent=2
    )
    state[f"advanced_{name}_applied_json"] = state[f"advanced_{name}_json"]
    state[f"advanced_{name}_pending"] = False
    state["dirty"] = True
    state["validation_error"] = ""
    state["version"] = int(state.get("version", 0)) + 1
    _queue_card_toast(
        state,
        (
            f"{_ADVANCED_JSON_SECTION_LABELS.get(str(name), str(name))} JSON "
            "applied to the draft"
        ),
    )


def _render_advanced_json(
    state: dict[str, Any],
    *,
    element_id: str,
    name: str,
    label: str,
    current_value: Any,
    apply_label: str,
    parser: Any,
    state_field: str,
    json_value_from_parsed: Any = None,
) -> bool:
    version = int(state.get("version", 0))
    json_field = f"advanced_{name}_json"
    if json_field not in state:
        state[json_field] = json.dumps(
            current_value, ensure_ascii=False, indent=2
        )
    if not state.get(f"advanced_{name}_pending"):
        state[f"advanced_{name}_applied_json"] = state[json_field]
    text_value = st.text_area(
        label,
        value=str(state.get(json_field) or ""),
        height=260,
        key=_widget_key(element_id, version, f"{name}_advanced_json"),
        on_change=_update_advanced_json_widget,
        args=(element_id, name, _widget_key(element_id, version, f"{name}_advanced_json")),
    )
    state[json_field] = text_value
    st.button(
        apply_label,
        key=_widget_key(element_id, version, f"{name}_apply_json"),
        width="stretch",
        on_click=_apply_advanced_json_action,
        args=(
            element_id,
            name,
            parser,
            state_field,
            _widget_key(element_id, version, f"{name}_advanced_json"),
            json_value_from_parsed,
        ),
    )
    return False


def _profile_selector_label(
    row: Mapping[str, Any],
    index: int,
    *,
    current_name: Any = None,
) -> str:
    """Return a user-facing profile label without exposing the row ID."""

    candidate = row.get("name") if current_name is None else current_name
    name = str(candidate or "").strip()
    return name or f"Variable {index}"


def _pathway_selector_label(
    row: Mapping[str, Any],
    index: int,
    *,
    current_kind: Any = None,
    current_variables: Any = None,
) -> str:
    """Return a compact pathway label derived from its variable names."""

    kind = str(current_kind or row.get("kind") or "").strip().lower()
    if current_variables is None:
        if kind == "edge":
            variables = [row.get("source_var"), row.get("target_var")]
        else:
            stored_variables = row.get("variables")
            variables = stored_variables if isinstance(stored_variables, list) else []
    else:
        variables = current_variables if isinstance(current_variables, list) else []

    names = [str(variable or "").strip() for variable in variables]
    names = [name for name in names if name]
    if not names:
        return f"Relationship {index}"
    if kind == "pathway" and len(names) > 4:
        return f"{' + '.join(names[:2])}.. more"
    return " + ".join(names)


def _profile_option_label(
    rows: list[dict[str, Any]],
    row_id: str,
    *,
    element_id: str,
    version: int,
) -> str:
    for index, row in enumerate(rows, start=1):
        if row.get("row_id") != row_id:
            continue
        row_token = re.sub(r"[^A-Za-z0-9_-]", "_", row_id)
        current_name = st.session_state.get(
            _widget_key(element_id, version, f"profile_name_{row_token}"),
            row.get("name"),
        )
        return _profile_selector_label(row, index, current_name=current_name)
    return row_id


def _pathway_option_label(
    rows: list[dict[str, Any]],
    row_id: str,
    *,
    element_id: str,
    version: int,
) -> str:
    for index, row in enumerate(rows, start=1):
        if row.get("row_id") != row_id:
            continue
        row_token = re.sub(r"[^A-Za-z0-9_-]", "_", row_id)
        current_kind = st.session_state.get(
            _widget_key(element_id, version, f"pathway_kind_{row_token}"),
            row.get("kind"),
        )
        if current_kind == "edge":
            current_variables = [
                st.session_state.get(
                    _widget_key(element_id, version, f"pathway_source_{row_token}"),
                    row.get("source_var"),
                ),
                st.session_state.get(
                    _widget_key(element_id, version, f"pathway_target_{row_token}"),
                    row.get("target_var"),
                ),
            ]
        else:
            variables_text = st.session_state.get(
                _widget_key(element_id, version, f"pathway_variables_{row_token}"),
                ", ".join(row.get("variables", []) or []),
            )
            current_variables = [
                item.strip() for item in str(variables_text).split(",") if item.strip()
            ]
        return _pathway_selector_label(
            row,
            index,
            current_kind=current_kind,
            current_variables=current_variables,
        )
    return row_id


def _update_profile_row_widget(
    element_id: str,
    row_id: str,
    field: str,
    widget_key: str,
) -> None:
    """Write one profile widget value through to its stable card row."""

    state = _card_state_for_action(element_id)
    if state is None:
        return
    row = next(
        (
            row
            for row in state.get("profile_rows", [])
            if row.get("row_id") == row_id
        ),
        None,
    )
    if row is None:
        return
    value = deepcopy(st.session_state.get(widget_key))
    if row.get(field) == value:
        return
    row[field] = value
    state["dirty"] = True
    state["validation_error"] = ""


def _update_pathway_row_widget(
    element_id: str,
    row_id: str,
    field: str,
    widget_key: str,
) -> None:
    """Write one pathway widget value through to its stable card row."""

    state = _card_state_for_action(element_id)
    if state is None:
        return
    row = next(
        (
            row
            for row in state.get("pathway_rows", [])
            if row.get("row_id") == row_id
        ),
        None,
    )
    if row is None:
        return
    raw_value = st.session_state.get(widget_key)
    if field == "variables":
        value = [
            item.strip()
            for item in str(raw_value or "").split(",")
            if item.strip()
        ]
    elif field == "mechanisms":
        value = [
            line.strip()
            for line in str(raw_value or "").splitlines()
            if line.strip()
        ]
    else:
        value = deepcopy(raw_value)
    if row.get(field) == value:
        return
    row[field] = value
    state["dirty"] = True
    state["validation_error"] = ""


def _render_profile_card(state: dict[str, Any], element_id: str) -> None:
    rows = state["profile_rows"]
    version = int(state.get("version", 0))
    st.button(
        "Add variable",
        key=_widget_key(element_id, version, "profile_add"),
        width="stretch",
        on_click=_card_collection_action,
        args=(element_id, "profile_add"),
    )
    if not rows:
        st.caption("Add at least one profile variable before saving.")
    else:
        selected_id = st.selectbox(
            "Edit variable",
            options=[row["row_id"] for row in rows],
            format_func=lambda row_id: _profile_option_label(
                rows,
                row_id,
                element_id=element_id,
                version=version,
            ),
            key=_widget_key(element_id, version, "profile_selected"),
        )
        row = next(row for row in rows if row["row_id"] == selected_id)
        row_token = re.sub(r"[^A-Za-z0-9_-]", "_", selected_id)
        name_key = _widget_key(
            element_id, version, f"profile_name_{row_token}"
        )
        name = st.text_input(
            "Variable name",
            value=str(row.get("name") or ""),
            key=name_key,
            on_change=_update_profile_row_widget,
            args=(element_id, selected_id, "name", name_key),
        )
        type_key = _widget_key(
            element_id, version, f"profile_type_{row_token}"
        )
        value_type = st.selectbox(
            "Data type",
            options=list(PROFILE_VALUE_TYPES),
            index=list(PROFILE_VALUE_TYPES).index(
                row.get("value_type")
                if row.get("value_type") in PROFILE_VALUE_TYPES
                else PROFILE_VALUE_TEXT
            ),
            format_func=lambda item: PROFILE_VALUE_TYPE_LABELS[item],
            key=type_key,
            on_change=_update_profile_row_widget,
            args=(element_id, selected_id, "value_type", type_key),
        )
        current_value = row.get("value")
        value_key = _widget_key(
            element_id, version, f"profile_value_{row_token}_{value_type}"
        )
        if value_type == PROFILE_VALUE_INTEGER:
            try:
                integer_default = int(current_value or 0)
            except (TypeError, ValueError):
                integer_default = 0
            if abs(integer_default) > (2**53 - 1) or row.get("integer_text_editor"):
                # Browser number widgets cannot represent arbitrary JSON integers.
                # Keep the exact value editable instead of crashing the child panel.
                row["integer_text_editor"] = True
                raw_integer = st.text_input(
                    "Integer value",
                    value=str(current_value),
                    key=value_key,
                    on_change=_update_profile_row_widget,
                    args=(element_id, selected_id, "value", value_key),
                )
                try:
                    value = int(raw_integer)
                except ValueError:
                    value = raw_integer
            else:
                value = st.number_input(
                    "Integer value",
                    value=integer_default,
                    step=1,
                    key=value_key,
                    on_change=_update_profile_row_widget,
                    args=(element_id, selected_id, "value", value_key),
                )
        elif value_type == PROFILE_VALUE_DECIMAL:
            try:
                decimal_default = float(current_value or 0.0)
            except (TypeError, ValueError):
                decimal_default = 0.0
            value = st.number_input(
                "Decimal value",
                value=decimal_default,
                key=value_key,
                on_change=_update_profile_row_widget,
                args=(element_id, selected_id, "value", value_key),
            )
        elif value_type == PROFILE_VALUE_BOOLEAN:
            value = st.selectbox(
                "Boolean value",
                options=[True, False],
                index=0 if bool(current_value) else 1,
                format_func=lambda item: "True" if item else "False",
                key=value_key,
                on_change=_update_profile_row_widget,
                args=(element_id, selected_id, "value", value_key),
            )
        elif value_type == PROFILE_VALUE_NULL:
            st.caption("This variable will be saved as empty (JSON null).")
            value = None
        elif value_type == PROFILE_VALUE_JSON:
            json_default = (
                current_value
                if isinstance(current_value, str)
                else json.dumps(current_value, ensure_ascii=False, indent=2)
            )
            value = st.text_area(
                "JSON value",
                value=json_default,
                height=140,
                key=value_key,
                on_change=_update_profile_row_widget,
                args=(element_id, selected_id, "value", value_key),
            )
        else:
            value = st.text_input(
                "Value",
                value=str(current_value or ""),
                key=value_key,
                on_change=_update_profile_row_widget,
                args=(element_id, selected_id, "value", value_key),
            )
        updated = {
            **row,
            "name": name,
            "value_type": value_type,
            "value": value,
        }
        if updated != row:
            rows[rows.index(row)] = updated
            state["dirty"] = True
            state["validation_error"] = ""
        st.button(
            "Delete variable",
            key=_widget_key(element_id, version, f"profile_delete_{row_token}"),
            width="stretch",
            on_click=_card_collection_action,
            args=(element_id, "profile_delete", selected_id),
        )

    advanced = st.toggle(
        "Advanced JSON editor",
        value=bool(state.get("profile_advanced_active", False)),
        key=_widget_key(element_id, version, "profile_advanced_toggle"),
        help="Edit the complete profile object and validate it before applying.",
    )
    if advanced:
        try:
            current_profile = {
                row["name"]: _profile_card_value(row)
                for row in rows
                if row.get("name")
            }
        except (TypeError, ValueError, json.JSONDecodeError):
            current_profile = {
                str(row.get("name") or ""): deepcopy(row.get("value"))
                for row in rows
                if row.get("name")
            }
        if not state.get("profile_advanced_active") and not state.get("advanced_profile_pending"):
            state["advanced_profile_json"] = json.dumps(
                current_profile,
                ensure_ascii=False,
                indent=2,
            )
        state["profile_advanced_active"] = True
        _render_advanced_json(
            state,
            element_id=element_id,
            name="profile",
            label="Profile JSON",
            current_value=current_profile,
            apply_label="Apply validated JSON",
            parser=_validated_profile_cards,
            state_field="profile_rows",
        )
    else:
        state["profile_advanced_active"] = False


def _pathway_summary(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "Optional · none added"
    edges = sum(1 for row in rows if row.get("kind") == "edge")
    chains = len(rows) - edges
    return f"Optional · {len(rows)} added · {edges} direct · {chains} chains"


def _render_pathways_card(
    state: dict[str, Any],
    element_id: str,
    profile_names: list[str],
    *, compact: bool = False,
) -> None:
    rows = state["pathway_rows"]
    version = int(state.get("version", 0))
    add_edge_col, add_chain_col = st.columns(2)
    with add_edge_col:
        st.button(
            "Add direct relationship",
            key=_widget_key(element_id, version, "pathway_add_edge"),
            width="stretch",
            on_click=_card_collection_action,
            args=(element_id, "pathway_add_edge"),
        )
    with add_chain_col:
        st.button(
            "Add relationship chain",
            key=_widget_key(element_id, version, "pathway_add_chain"),
            width="stretch",
            on_click=_card_collection_action,
            args=(element_id, "pathway_add_chain"),
        )
    if not rows:
        st.caption("Relationships are optional.")
    else:
        selected_id = st.selectbox(
            "Edit relationship",
            options=[row["row_id"] for row in rows],
            format_func=lambda row_id: _pathway_option_label(
                rows,
                row_id,
                element_id=element_id,
                version=version,
            ),
            key=_widget_key(element_id, version, "pathway_selected"),
        )
        row = next(row for row in rows if row["row_id"] == selected_id)
        row_token = re.sub(r"[^A-Za-z0-9_-]", "_", selected_id)
        kind_key = _widget_key(
            element_id, version, f"pathway_kind_{row_token}"
        )
        kind = st.selectbox(
            "Relationship type",
            options=["edge", "pathway"],
            index=0 if row.get("kind") == "edge" else 1,
            format_func=lambda value: "Direct" if value == "edge" else "Chain",
            key=kind_key,
            on_change=_update_pathway_row_widget,
            args=(element_id, selected_id, "kind", kind_key),
        )
        updated = deepcopy(row)
        updated["kind"] = kind
        if kind == "edge":
            source_key = _widget_key(
                element_id, version, f"pathway_source_{row_token}"
            )
            updated["source_var"] = st.text_input(
                "Source variable",
                value=str(row.get("source_var") or ""),
                key=source_key,
                help=("Profile variables: " + ", ".join(profile_names)) if profile_names else None,
                on_change=_update_pathway_row_widget,
                args=(element_id, selected_id, "source_var", source_key),
            )
            target_key = _widget_key(
                element_id, version, f"pathway_target_{row_token}"
            )
            updated["target_var"] = st.text_input(
                "Target variable",
                value=str(row.get("target_var") or ""),
                key=target_key,
                help=("Profile variables: " + ", ".join(profile_names)) if profile_names else None,
                on_change=_update_pathway_row_widget,
                args=(element_id, selected_id, "target_var", target_key),
            )
            mechanism_default = "\n".join(row.get("mechanisms", [])[:1])
        else:
            variables_default = ", ".join(row.get("variables", []) or [])
            variables_key = _widget_key(
                element_id, version, f"pathway_variables_{row_token}"
            )
            variables_text = st.text_input(
                "Variables in chain order",
                value=variables_default,
                key=variables_key,
                help="Use three or more comma-separated profile variable names.",
                on_change=_update_pathway_row_widget,
                args=(element_id, selected_id, "variables", variables_key),
            )
            updated["variables"] = [
                item.strip() for item in variables_text.split(",") if item.strip()
            ]
            mechanism_default = "\n".join(row.get("mechanisms", []) or [])
        mechanisms_key = _widget_key(
            element_id, version, f"pathway_mechanisms_{row_token}"
        )
        mechanisms_text = st.text_area(
            "How the variables influence each other",
            value=mechanism_default,
            height=140,
            key=mechanisms_key,
            help="For a chain, enter one relationship explanation per line.",
            on_change=_update_pathway_row_widget,
            args=(element_id, selected_id, "mechanisms", mechanisms_key),
        )
        updated["mechanisms"] = [
            line.strip() for line in mechanisms_text.splitlines() if line.strip()
        ]
        if updated != row:
            rows[rows.index(row)] = updated
            state["dirty"] = True
            state["validation_error"] = ""
        move_up_col, move_down_col = st.columns(2)
        row_index = rows.index(updated if updated in rows else row)
        with move_up_col:
            st.button(
                "Move earlier",
                key=_widget_key(element_id, version, f"pathway_up_{row_token}"),
                width="stretch",
                disabled=row_index == 0,
                on_click=_card_collection_action,
                args=(element_id, "pathway_move_up", selected_id),
            )
        with move_down_col:
            st.button(
                "Move later",
                key=_widget_key(element_id, version, f"pathway_down_{row_token}"),
                width="stretch",
                disabled=row_index == len(rows) - 1,
                on_click=_card_collection_action,
                args=(element_id, "pathway_move_down", selected_id),
            )
        st.button(
            "Delete relationship",
            key=_widget_key(element_id, version, f"pathway_delete_{row_token}"),
            width="stretch",
            on_click=_card_collection_action,
            args=(element_id, "pathway_delete", selected_id),
        )

    advanced = st.toggle(
        "Advanced JSON editor",
        value=bool(state.get("pathways_advanced_active", False)),
        key=_widget_key(element_id, version, "pathways_advanced_toggle"),
        help="Edit the complete relationship array, including optional metadata.",
    )
    if advanced:
        try:
            current = pathways_from_cards(rows) or []
        except (TypeError, ValueError):
            current = [deepcopy(row.get("payload", {})) for row in rows]
        if not state.get("pathways_advanced_active") and not state.get("advanced_pathways_pending"):
            state["advanced_pathways_json"] = json.dumps(
                current, ensure_ascii=False, indent=2
            )
        state["pathways_advanced_active"] = True
        _render_advanced_json(
            state,
            element_id=element_id,
            name="pathways",
            label="Relationships JSON",
            current_value=current,
            apply_label="Apply validated JSON",
            parser=pathways_to_cards,
            state_field="pathway_rows",
        )
    else:
        state["pathways_advanced_active"] = False


def _next_authored_item_id(rows: list[dict[str, Any]]) -> str:
    used = {str(row.get("item_id") or "") for row in rows}
    index = 1
    while f"A{index}" in used:
        index += 1
    return f"A{index}"


def _generated_outcome_key(label: str, existing: set[str]) -> str:
    base = _normalize_outcome_key_text(label) or "OPTION"
    candidate = base
    suffix = 2
    while candidate in existing:
        suffix_text = f"_{suffix}"
        candidate = f"{base[:64 - len(suffix_text)]}{suffix_text}"
        suffix += 1
    return candidate


def _normalize_outcome_key_widget(widget_key: str) -> None:
    st.session_state[widget_key] = _normalize_outcome_key_text(
        st.session_state.get(widget_key, "")
    )


def _card_collection_action(
    element_id: str,
    action: str,
    row_id: str | None = None,
    option_index: int | None = None,
    preserve_drafts: bool = False,
) -> None:
    """Apply one session-only collection mutation before a fragment redraw."""

    state = _card_state_for_action(element_id)
    if state is None:
        return

    if preserve_drafts:
        version = int(state.get("version", 0))
        _capture_preview_scalar_widgets(element_id, version)
        _capture_preview_authored_widgets(element_id, version)

    toast_message = ""
    if action == "profile_add":
        rows = state["profile_rows"]
        new_row_id = _next_row_id(rows, "profile")
        rows.append(
            {
                "row_id": new_row_id,
                "name": f"variable_{len(rows) + 1}",
                "value_type": PROFILE_VALUE_TEXT,
                "value": "",
            }
        )
        st.session_state[
            _widget_key(
                element_id,
                int(state.get("version", 0)),
                "profile_selected",
            )
        ] = new_row_id
        toast_message = "Profile variable added"
    elif action == "profile_delete":
        rows = state["profile_rows"]
        rows[:] = [row for row in rows if row.get("row_id") != row_id]
        toast_message = "Profile variable removed"
    elif action in {"pathway_add_edge", "pathway_add_chain"}:
        rows = state["pathway_rows"]
        profile_names = [
            str(row.get("name") or "").strip()
            for row in state.get("profile_rows", [])
            if str(row.get("name") or "").strip()
        ]
        new_row_id = _next_row_id(rows, "pathway")
        if action == "pathway_add_edge":
            source = profile_names[0] if profile_names else "source_variable"
            target = profile_names[1] if len(profile_names) > 1 else "target_variable"
            rows.append(
                {
                    "row_id": new_row_id,
                    "kind": "edge",
                    "source_var": source,
                    "target_var": target,
                    "mechanisms": [""],
                    "mechanism_storage": "edge",
                    "payload": {
                        "kind": "edge",
                        "source_var": source,
                        "target_var": target,
                        "mechanism": "",
                        "group_size": 2,
                    },
                }
            )
            toast_message = "Direct relationship added"
        else:
            variables = (
                profile_names[:3]
                if len(profile_names) >= 3
                else ["variable_one", "variable_two", "variable_three"]
            )
            rows.append(
                {
                    "row_id": new_row_id,
                    "kind": "pathway",
                    "variables": variables,
                    "mechanisms": [""],
                    "mechanism_storage": "entries",
                    "payload": {
                        "kind": "pathway",
                        "variables": variables,
                        "entries": [{"mechanism": ""}],
                        "group_size": len(variables),
                    },
                }
            )
            toast_message = "Relationship chain added"
        st.session_state[
            _widget_key(
                element_id,
                int(state.get("version", 0)),
                "pathway_selected",
            )
        ] = new_row_id
    elif action in {"pathway_move_up", "pathway_move_down", "pathway_delete"}:
        rows = state["pathway_rows"]
        index = next(
            (idx for idx, row in enumerate(rows) if row.get("row_id") == row_id),
            None,
        )
        if index is None:
            return
        if action == "pathway_delete":
            rows.pop(index)
            toast_message = "Relationship removed"
        else:
            target = index - 1 if action == "pathway_move_up" else index + 1
            if not 0 <= target < len(rows):
                return
            rows[index], rows[target] = rows[target], rows[index]
            toast_message = (
                "Relationship moved up"
                if action == "pathway_move_up"
                else "Relationship moved down"
            )
    elif action == "item_add":
        rows = state["authored_item_rows"]
        rows.append(
            {
                "row_id": _next_row_id(rows, "authored"),
                "item_id": _next_authored_item_id(rows),
                "kind": "question",
                "text": "",
                "authored_subitem_ordinal": len(rows) + 1,
                "outcome_mode": "open_response",
                "options": [{"key": "OPEN_RESPONSE", "label": "Open response"}],
            }
        )
        toast_message = "Task or question added"
    elif action in {
        "item_move_up",
        "item_move_down",
        "item_delete",
        "option_add",
        "option_delete",
    }:
        rows = state["authored_item_rows"]
        index = next(
            (idx for idx, row in enumerate(rows) if row.get("row_id") == row_id),
            None,
        )
        if index is None:
            return
        if action == "item_delete":
            rows.pop(index)
            toast_message = "Task or question removed"
        elif action in {"item_move_up", "item_move_down"}:
            target = index - 1 if action == "item_move_up" else index + 1
            if not 0 <= target < len(rows):
                return
            rows[index], rows[target] = rows[target], rows[index]
            toast_message = (
                "Task or question moved up"
                if action == "item_move_up"
                else "Task or question moved down"
            )
        else:
            row = rows[index]
            options = deepcopy(list(row.get("options", []) or []))
            if action == "option_add":
                label = f"Option {len(options) + 1}"
                options.append(
                    {
                        "key": _generated_outcome_key(
                            label,
                            {str(option.get("key") or "") for option in options},
                        ),
                        "label": label,
                    }
                )
                toast_message = "Allowed response added"
            else:
                if option_index is None or len(options) <= 1:
                    return
                if not 0 <= int(option_index) < len(options):
                    return
                options.pop(int(option_index))
                toast_message = "Allowed response removed"
            rows[index] = {**row, "options": options}
    else:
        raise ValueError(f"Unsupported card collection action: {action}")

    state["dirty"] = True
    state["validation_error"] = ""
    if toast_message:
        _queue_card_toast(state, toast_message)


def _render_authored_items_guided(
    state: dict[str, Any],
    element_id: str,
    *,
    name_prefix: str = "agent",
    compact: bool = False,
) -> None:
    rows = state["authored_item_rows"]
    version = int(state.get("version", 0))
    st.button(
        "Add task or question",
        help="Add the individual tasks or questions the Agent may receive.",
        key=_widget_key(element_id, version, f"{name_prefix}_item_add"),
        width="stretch",
        on_click=_card_collection_action,
        args=(element_id, "item_add"),
        kwargs={"preserve_drafts": compact},
    )
    if not rows:
        st.caption("Add at least one task or question before saving.")
        return
    selected_id = st.selectbox(
        "Edit task or question",
        options=[row["row_id"] for row in rows],
        index=next((index for index, row in enumerate(rows) if compact and row["row_id"] == state.get("preview_authored_selected")), 0),
        format_func=lambda row_id: next(
            (
                f"Task or question {index}"
                for index, row in enumerate(rows, start=1)
                if row["row_id"] == row_id
            ),
            row_id,
        ),
        key=_widget_key(element_id, version, f"{name_prefix}_item_selected"),
        **_preview_authored_callback(compact, element_id, version),
    )
    row = next(row for row in rows if row["row_id"] == selected_id)
    row_token = re.sub(r"[^A-Za-z0-9_-]", "_", selected_id)
    updated = deepcopy(row)
    updated["item_id"] = st.text_input(
        "Reference ID",
        value=str(row.get("item_id") or ""),
        key=_widget_key(element_id, version, f"{name_prefix}_item_id_{row_token}"),
        help="Use A1, A2, and so on. Imported IDs are retained.",
        **_preview_authored_callback(compact, element_id, version),
    )
    updated["kind"] = st.selectbox(
        "Type",
        options=["question", "task"],
        index=0 if row.get("kind") == "question" else 1,
        key=_widget_key(element_id, version, f"{name_prefix}_item_kind_{row_token}"),
        **_preview_authored_callback(compact, element_id, version),
    )
    updated["authored_subitem_ordinal"] = int(
        st.number_input(
            "Order",
            min_value=1,
            step=1,
            value=int(row.get("authored_subitem_ordinal") or 1),
            key=_widget_key(element_id, version, f"{name_prefix}_item_ordinal_{row_token}"),
            **_preview_authored_callback(compact, element_id, version),
        )
    )
    updated["text"] = st.text_area(
        "Task or question text",
        value=str(row.get("text") or ""),
        height=140,
        key=_widget_key(element_id, version, f"{name_prefix}_item_text_{row_token}"),
        help="Write one indivisible, self-contained question or task.",
        **_preview_authored_callback(compact, element_id, version),
    )
    mode = st.selectbox(
        "Response format",
        options=["catalogue", "open_response"],
        index=0 if row.get("outcome_mode") == "catalogue" else 1,
        format_func=lambda value: "Fixed choices" if value == "catalogue" else "Open response",
        key=_widget_key(element_id, version, f"{name_prefix}_item_mode_{row_token}"),
        **_preview_authored_callback(compact, element_id, version),
    )
    updated["outcome_mode"] = mode
    options = deepcopy(list(row.get("options", []) or []))
    if mode == "open_response":
        options = [{"key": "OPEN_RESPONSE", "label": "Open response"}]
        if not compact:
            st.caption("Open response uses the fixed OPEN_RESPONSE outcome.")
    else:
        if options == [{"key": "OPEN_RESPONSE", "label": "Open response"}]:
            options = [{"key": "OPTION_1", "label": "Option 1"}]
        st.button(
            "Add allowed response",
            key=_widget_key(element_id, version, f"{name_prefix}_option_add_{row_token}"),
            width="stretch",
            on_click=_card_collection_action,
            args=(element_id, "option_add", selected_id),
            kwargs={"preserve_drafts": compact},
        )
        if options:
            option_index = st.selectbox(
                "Edit allowed response",
                options=list(range(len(options))),
                index=min(max(0, int(state.get("preview_option_selected", {}).get(row["row_id"], 0))), len(options) - 1) if compact else 0,
                format_func=lambda index: f"Allowed response {index + 1}",
                key=_widget_key(element_id, version, f"{name_prefix}_option_selected_{row_token}"),
                **_preview_authored_callback(compact, element_id, version),
            )
            option = deepcopy(options[option_index])
            option_key_widget = _widget_key(
                element_id,
                version,
                f"{name_prefix}_option_key_{row_token}_{option_index}",
            )
            option["key"] = _normalize_outcome_key_text(
                st.text_input(
                    "Saved value",
                    value=_normalize_outcome_key_text(option.get("key")),
                    key=option_key_widget,
                    help=(
                        "Keys are stored in uppercase with underscores between "
                        "words. New keys are generated and remain editable."
                    ),
                    on_change=_preview_outcome_key_changed if compact else _normalize_outcome_key_widget,
                    args=(option_key_widget, element_id, version) if compact else (option_key_widget,),
                )
            )
            option["label"] = st.text_input(
                "Display label",
                value=str(option.get("label") or ""),
                key=_widget_key(element_id, version, f"{name_prefix}_option_label_{row_token}_{option_index}"),
                **_preview_authored_callback(compact, element_id, version),
            )
            options[option_index] = option
            st.button(
                "Delete allowed response",
                key=_widget_key(element_id, version, f"{name_prefix}_option_delete_{row_token}_{option_index}"),
                width="stretch",
                disabled=len(options) <= 1,
                on_click=_card_collection_action,
                args=(element_id, "option_delete", selected_id, option_index),
                kwargs={"preserve_drafts": compact},
            )
    updated["options"] = options
    if updated != row:
        rows[rows.index(row)] = updated
        state["dirty"] = True
        state["validation_error"] = ""
    row_index = rows.index(updated if updated in rows else row)
    move_up_col, move_down_col = st.columns(2)
    with move_up_col:
        st.button(
            "Move earlier",
            key=_widget_key(element_id, version, f"{name_prefix}_item_up_{row_token}"),
            width="stretch",
            disabled=row_index == 0,
            on_click=_card_collection_action,
            args=(element_id, "item_move_up", selected_id),
            kwargs={"preserve_drafts": compact},
        )
    with move_down_col:
        st.button(
            "Move later",
            key=_widget_key(element_id, version, f"{name_prefix}_item_down_{row_token}"),
            width="stretch",
            disabled=row_index == len(rows) - 1,
            on_click=_card_collection_action,
            args=(element_id, "item_move_down", selected_id),
            kwargs={"preserve_drafts": compact},
        )
    st.button(
        "Delete task or question",
        key=_widget_key(element_id, version, f"{name_prefix}_item_delete_{row_token}"),
        width="stretch",
        on_click=_card_collection_action,
        args=(element_id, "item_delete", selected_id),
        kwargs={"preserve_drafts": compact},
    )


def _render_authored_items_editor(
    state: dict[str, Any],
    element_id: str,
    *,
    name_prefix: str = "agent",
    compact: bool = False,
) -> None:
    _render_authored_items_guided(
        state,
        element_id,
        name_prefix=name_prefix,
        compact=compact,
    )
    rows = state["authored_item_rows"]
    version = int(state.get("version", 0))
    advanced = st.toggle(
        "Advanced JSON editor",
        value=bool(state.get(f"{name_prefix}_items_advanced_active", False)),
        key=_widget_key(
            element_id,
            version,
            f"{name_prefix}_items_advanced_toggle",
        ),
        help="Edit all tasks, questions, and outcomes as validated JSON.",
    )
    active_field = f"{name_prefix}_items_advanced_active"
    if not advanced:
        state[active_field] = False
        return
    try:
        current = authored_items_from_cards(rows)
    except (TypeError, ValueError):
        current = [
            {
                "item_id": row.get("item_id"),
                "kind": row.get("kind"),
                "text": row.get("text"),
                "authored_subitem_ordinal": row.get(
                    "authored_subitem_ordinal"
                ),
                "outcome_contract": {
                    "mode": row.get("outcome_mode"),
                    "options": row.get("options", []),
                },
            }
            for row in rows
        ]
    advanced_field = f"advanced_{name_prefix}_items_json"
    if not state.get(active_field) and not state.get(f"advanced_{name_prefix}_items_pending"):
        state[advanced_field] = json.dumps(
            current,
            ensure_ascii=False,
            indent=2,
        )
    state[active_field] = True
    _render_advanced_json(
        state,
        element_id=element_id,
        name=f"{name_prefix}_items",
        label="Tasks and outcomes JSON",
        current_value=current,
        apply_label="Apply validated JSON",
        parser=_validated_authored_item_cards,
        state_field="authored_item_rows",
        json_value_from_parsed=authored_items_from_cards,
    )


def _temporary_exit_row_action(element_id: str, action: str, index: int = 0, preserve_drafts: bool = False) -> None:
    current = _card_state_for_action(element_id)
    if current is not None:
        # The row action remounts the whole Tool Planner panel; keep its
        # instruction and termination drafts typed in this interaction.
        _capture_preview_scalar_widgets(element_id, int(current.get("version", 0)))
        if preserve_drafts:
            _capture_preview_temporary_exit_widgets(element_id, int(current.get("version", 0)))
    state = _card_state_for_action(element_id)
    if state is None:
        return
    rows = list(state.get("temporary_exit_rules", []))
    if action == "add":
        existing_ids = {str(row.get("rule_id", "")) for row in rows}
        next_id = 1
        while f"exit_{next_id}" in existing_ids:
            next_id += 1
        rows.append({
            "rule_id": f"exit_{next_id}",
            "exit_colors": [],
            "condition": "",
            "return_colors": [],
        })
    elif action == "remove" and 0 <= index < len(rows):
        rows.pop(index)
    else:
        return
    state["temporary_exit_rules"] = rows
    state["dirty"] = True
    state["version"] = int(state.get("version", 0)) + 1


def _temporary_exit_color_selector(
    label: str, selected: list[str], available: tuple[str, ...], *, key: str,
    draft_callback: dict[str, Any] | None = None,
) -> list[str]:
    selected = list(dict.fromkeys(color.strip().lower() for color in selected))
    available = tuple(dict.fromkeys((*ABM_COLOR_ORDER, *available)))
    saved_colors = [color for color in selected if color not in available]
    values = st.multiselect(
        label, options=[*available, *saved_colors], default=selected, key=key,
        format_func=lambda color: color if color in available else f"{color} (saved colour)",
        help="Choose an engine colour. The grid can be configured later.",
        **(draft_callback or {}),
    )
    return values


def _render_temporary_exit_rows(
    state: dict[str, Any], element_id: str, *, prefix: str, preserve_drafts: bool = False
) -> None:
    """Edit ordered exit/return rules in the same flat card style as other fields."""
    rows = list(state.get("temporary_exit_rules", []))
    version = int(state.get("version", 0))
    # Imported grid colours supplement the engine palette; no grid is required.
    available_colors = tuple(dict.fromkeys((
        *ABM_COLOR_ORDER,
        *configured_abm_colors(st.session_state.get("locked_abm_payload")),
    )))
    st.html(TEMPORARY_EXIT_LAYOUT_CSS)
    for index, original in enumerate(rows):
        row = dict(original)
        st.markdown(f"**Rule {index + 1}**")
        row["rule_id"] = st.text_input(
            "Rule ID",
            value=str(row.get("rule_id", "")),
            key=_widget_key(element_id, version, f"{prefix}_rule_{index}_id"),
            help="Stable unique ID, starting with a letter.",
            **_preview_rule_callback(preserve_drafts, element_id, version),
        )
        with st.container(key=f"temporary_exit_columns_{prefix}_{element_id}_{index}_colors"):
            exit_column, return_column = st.columns(2, gap="small")
            with exit_column:
                row["exit_colors"] = _temporary_exit_color_selector(
                    "Exit colours", row.get("exit_colors", []), available_colors,
                    key=_widget_key(element_id, version, f"{prefix}_rule_{index}_exit"),
                    draft_callback=_preview_rule_callback(preserve_drafts, element_id, version),
                )
            with return_column:
                row["return_colors"] = _temporary_exit_color_selector(
                    "Return colours", row.get("return_colors", []), available_colors,
                    key=_widget_key(element_id, version, f"{prefix}_rule_{index}_return"),
                    draft_callback=_preview_rule_callback(preserve_drafts, element_id, version),
                )
        row["condition"] = st.text_area(
            "Explanation for stopping",
            value=str(row.get("condition", "")),
            height=130,
            key=_widget_key(element_id, version, f"{prefix}_rule_{index}_condition"),
            help="Describe the narrated action that pauses this Agent.",
            **_preview_rule_callback(preserve_drafts, element_id, version),
        )
        if row != original:
            rows[index] = row
            state["temporary_exit_rules"] = rows
            state["dirty"] = True
        with st.container(key=f"temporary_exit_columns_{prefix}_{element_id}_{index}_actions"):
            remove_column, add_column = st.columns(2, gap="small")
            with remove_column:
                st.button(
                    "Remove rule",
                    key=_widget_key(element_id, version, f"{prefix}_rule_{index}_remove"),
                    on_click=_temporary_exit_row_action,
                    args=(element_id, "remove", index, preserve_drafts),
                    width="stretch",
                )
            if index == len(rows) - 1:
                with add_column:
                    st.button(
                        "Add temporary exit rule",
                        key=_widget_key(element_id, version, f"{prefix}_rule_add"),
                        on_click=_temporary_exit_row_action,
                        args=(element_id, "add", 0, preserve_drafts),
                        width="stretch",
                    )
    if not rows:
        with st.container(key=f"temporary_exit_columns_{prefix}_{element_id}_empty_actions"):
            add_column, _ = st.columns(2, gap="small")
            with add_column:
                st.button(
                    "Add temporary exit rule",
                    key=_widget_key(element_id, version, f"{prefix}_rule_add"),
                    on_click=_temporary_exit_row_action,
                    args=(element_id, "add", 0, preserve_drafts),
                    width="stretch",
                )


def _commit_button(label: str, *, element_id: str, action: str, section_only: bool, **kwargs: Any) -> bool:
    """A save/publish button; in the Preview design window its click is
    replayed in the window body once the editor reconciled its inputs
    (``design_window_routing``). Original keeps the plain button.
    """

    if not section_only:
        return st.button(label, **kwargs)
    clicked = st.button(label, **design_window_routing.action_kwargs(action, element_id), **kwargs)
    return design_window_routing.action_triggered(
        clicked, action, element_id, allowed=not kwargs.get("disabled", False),
    )


def render_agent_contract_cards(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    profile: Any,
    pathways: Any,
    prompt_design: Any,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
    start_position: int = 1,
    identity_active_key: str | None = None,
    active_section: str | None = None,
    show_validation_error: bool = True,
) -> dict[str, Any]:
    """Render the Agent card experience and return its current raw candidate."""

    state = ensure_agent_state(
        session_state,
        element_id,
        profile=profile,
        pathways=pathways,
        prompt_design=prompt_design,
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
    )
    _render_pending_card_toast(state)
    version = int(state.get("version", 0))
    sections = [
        AGENT_SECTION_PROFILE,
        AGENT_SECTION_PATHWAYS,
        AGENT_SECTION_TASKS,
        AGENT_SECTION_BEHAVIOUR,
        AGENT_SECTION_TASK_PLANNER,
        AGENT_SECTION_DECOMPOSITION,
        AGENT_SECTION_TOOL_PLANNING,
    ]
    state["expanded_section"] = normalize_section_id(
        "agent", state.get("expanded_section")
    )
    if state.get("expanded_section") not in sections:
        state["expanded_section"] = sections[0]
    active = state["expanded_section"]
    active_section = normalize_section_id("agent", active_section)
    # Optional active-section-only presentation (Preview window): render
    # exactly one section card instead of the full accordion. Section
    # membership, expanded-section state, summaries, candidate state and
    # the save-all action are unchanged.
    section_only = active_section is not None and active_section in sections
    if section_only:
        state["expanded_section"] = active_section
        active = active_section
    identity_active = bool(
        identity_active_key and st.session_state.get(identity_active_key, False)
    )
    if state.get("dirty"):
        st.caption("Unsaved changes" if section_only else "Unsaved changes are preserved while you move between sections.")

    profile_names = [
        str(row.get("name") or "").strip()
        for row in state["profile_rows"]
        if str(row.get("name") or "").strip()
    ]
    section_summaries = {
        AGENT_SECTION_PROFILE: f"{len(state['profile_rows'])} variables",
        AGENT_SECTION_PATHWAYS: _pathway_summary(state["pathway_rows"]),
        AGENT_SECTION_TASKS: (
            f"{len(state['authored_item_rows'])} tasks or questions"
            + (" · context added" if state["authored_task"].strip() else " · context required")
        ),
        AGENT_SECTION_BEHAVIOUR: (
            "Complete"
            if state["responder_instructions"].strip()
            else "Needs content"
        ),
        AGENT_SECTION_TASK_PLANNER: (
            "Complete"
            if state["task_planner_instructions"].strip()
            else "Needs content"
        ),
        AGENT_SECTION_DECOMPOSITION: "Optional instructions added" if state.get("decomposition_instructions", "").strip() else "Optional",
        AGENT_SECTION_TOOL_PLANNING: _tool_planner_summary(
            state,
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        ),
    }
    section_help = {
        AGENT_SECTION_PROFILE: (
            "Add the variables that describe this Agent and their starting values."
        ),
        AGENT_SECTION_PATHWAYS: (
            "Describe direct edges and guided chains between profile variables."
        ),
        AGENT_SECTION_TASKS: (
            "Author atomic tasks or questions and their allowed outcomes."
        ),
        AGENT_SECTION_DECOMPOSITION: "Guide profile decomposition and pathway search for each task. Retrieval counts are configured in Runtime settings.",
        AGENT_SECTION_BEHAVIOUR: "Define how this Agent responds during the simulation.",
        AGENT_SECTION_TASK_PLANNER: "Define how the Agent selects and orders authored work.",
        AGENT_SECTION_TOOL_PLANNING: TOOL_PLANNER_SECTION_HELP,
    }
    for position, section in enumerate(sections, start=start_position):
        if section_only and section != active:
            continue
        label = AGENT_SECTION_LABELS[section]
        card = _render_section_card(
            state,
            element_id=element_id,
            version=version,
            section_id=section,
            position=position,
            label=label,
            summary=section_summaries[section],
            active=section == active and not identity_active,
            key_prefix="agent",
            help_text=section_help.get(section),
            identity_active_key=identity_active_key,
            compact=section_only,
        )
        if section != active or identity_active:
            continue
        with card:
            if section == AGENT_SECTION_PROFILE:
                _render_profile_card(state, element_id)
            elif section == AGENT_SECTION_PATHWAYS:
                _render_pathways_card(state, element_id, profile_names, compact=section_only)
            elif section == AGENT_SECTION_TASKS:
                with (st.container(height=420, border=True, key="preview_element_tasks_scroll")
                      if section_only else nullcontext()):
                    value = st.text_area(
                        "Task context",
                        value=state["authored_task"],
                        height=160,
                        key=_widget_key(element_id, version, "agent_authored_task"),
                        help="Describe the overall work; selectable tasks and questions are added below.",
                        **_preview_scalar_callback(section_only, element_id, 'authored_task', _widget_key(element_id, version, "agent_authored_task")),
                    )
                    _mark_dirty_if_changed(state, "authored_task", value)
                    _render_authored_items_editor(state, element_id, compact=section_only)
            elif section == AGENT_SECTION_BEHAVIOUR:
                value = st.text_area(
                    "Behaviour instructions",
                    value=state["responder_instructions"],
                    height=220,
                    key=_widget_key(element_id, version, "agent_responder"),
                    **_preview_scalar_callback(section_only, element_id, 'responder_instructions', _widget_key(element_id, version, "agent_responder")),
                            label_visibility="collapsed" if section_only else "visible",
                )
                _mark_dirty_if_changed(state, "responder_instructions", value)
                preview = (
                    "[Locked Responder contract]\n\n"
                    "## Researcher-Defined Agent Behaviour\n"
                    f"{str(value or '').strip()}\n\n"
                    "## Frozen Agent Context\n<grounding and selected Tn>\n\n"
                    "[Locked Responder output schema]"
                )
                with st.expander("Preview generated prompt", expanded=False):
                    st.text_area(
                        "Generated behaviour prompt",
                        value=preview,
                        disabled=True,
                        height=180,
                        key=_widget_key(element_id, version, "agent_responder_preview"),
                    )
            elif section == AGENT_SECTION_TASK_PLANNER:
                value = st.text_area(
                    "Task selection rules",
                    value=state["task_planner_instructions"],
                    height=220,
                    key=_widget_key(element_id, version, "agent_planner"),
                    placeholder=(
                        "Select the applicable authored items from visible frozen context, "
                        "order them, and select nothing when no route is resolved."
                    ),
                    **_preview_scalar_callback(section_only, element_id, 'task_planner_instructions', _widget_key(element_id, version, "agent_planner")),
                            label_visibility="collapsed" if section_only else "visible",
                )
                _mark_dirty_if_changed(state, "task_planner_instructions", value)
                preview = (
                    "[Locked Task Planner contract]\n\n"
                    "## Researcher-Defined Task Selection\n"
                    f"{str(value or '').strip()}\n\n"
                    "## Frozen Routing Context\n<current DP/tick and snapshots>\n\n"
                    "[Locked splitting rules and output schema]"
                )
                with st.expander("Preview generated prompt", expanded=False):
                    st.text_area(
                        "Generated task-selection prompt",
                        value=preview,
                        disabled=True,
                        height=180,
                        key=_widget_key(element_id, version, "agent_planner_preview"),
                    )
            elif section == AGENT_SECTION_DECOMPOSITION:
                _render_decomposition_instructions(state, element_id, "agent", section_only)
            elif section == AGENT_SECTION_TOOL_PLANNING:
                _render_tool_planner_panel(
                    state,
                    element_id,
                    prefix="agent",
                    self_termination_access=self_termination_access,
                    temporary_exit_access=temporary_exit_access,
                    preserve_drafts=section_only,
                )

    if show_validation_error and state.get("validation_error"):
        st.error(str(state["validation_error"]))
    submitted = _commit_button(
        "Save agent design",
        element_id=element_id,
        action="agent_save_contract",
        section_only=section_only,
        key=_widget_key(element_id, version, "agent_save_contract"),
        help="Save all design sections. Identity and runtime settings are saved separately." if section_only else None,
        type="primary",
        width="stretch",
    )
    return {"submitted": submitted, "state": state}


def _render_decomposition_instructions(state, element_id, prefix, preserve_drafts):
    key = _widget_key(element_id, int(state.get("version", 0)), f"{prefix}_decomposition")
    value = st.text_area(
        "Additional instructions (optional)",
        value=state.get("decomposition_instructions", ""),
        height=220,
        key=key,
        placeholder="Add guidance for selecting relevant profile evidence and writing pathway search queries.",
        help="Added to this subagent's prompt for every task. Leave empty to use its standard instructions.",
        **_preview_scalar_callback(preserve_drafts, element_id, "decomposition_instructions", key),
    )
    _mark_dirty_if_changed(state, "decomposition_instructions", value)


TOOL_PLANNER_SECTION_HELP = (
    "Guide how completed responses become tool plans and message briefs. "
    "Lifecycle rules appear here when enabled in Runtime settings."
)


def _tool_planner_summary(
    state: Mapping[str, Any],
    *,
    self_termination_access: bool,
    temporary_exit_access: bool,
) -> str:
    parts: list[str] = []
    if self_termination_access:
        parts.append(
            "Termination set"
            if str(state.get("termination_condition") or "").strip()
            else "Termination needs content"
        )
    if temporary_exit_access:
        rules = state.get("temporary_exit_rules") or []
        parts.append(f"{len(rules)} exit rules" if rules else "Exit rules need content")
    parts.append(
        "Instructions added"
        if str(state.get("tool_planner_instructions") or "").strip()
        else "Optional instructions"
    )
    return " · ".join(parts)


def _render_tool_planner_panel(
    state: dict[str, Any],
    element_id: str,
    *,
    prefix: str,
    self_termination_access: bool,
    temporary_exit_access: bool,
    preserve_drafts: bool,
) -> None:
    """Optional Tool Planner guidance plus the enabled lifecycle editors.

    Disabled lifecycle drafts stay in the buffer but are not rendered.
    """

    version = int(state.get("version", 0))
    key = _widget_key(element_id, version, f"{prefix}_tool_planner")
    value = st.text_area(
        "Additional instructions (optional)",
        value=state.get("tool_planner_instructions", ""),
        height=160,
        key=key,
        placeholder=TOOL_PLANNER_INSTRUCTIONS_PLACEHOLDER,
        help=(
            "Added to the Tool Planner prompt. It supplements the shared "
            "contract and cannot grant permissions or override lifecycle rules. "
            "Leave empty to use the standard instructions."
        ),
        **_preview_scalar_callback(preserve_drafts, element_id, "tool_planner_instructions", key),
    )
    _mark_dirty_if_changed(state, "tool_planner_instructions", value)
    policy_key = _widget_key(element_id, version, f"{prefix}_sharing_policy")
    policy_text = st.text_area(
        "Study sharing policy (optional JSON)",
        value=state.get("sharing_policy_text", ""),
        height=180,
        key=policy_key,
        help=("Opt in only after reviewing one permission row for every authored "
              "question or task. List answer keys that permit a message; use [] "
              "for private tasks. A related authored item supplies content, not permission."),
        **_preview_scalar_callback(preserve_drafts, element_id, "sharing_policy_text", policy_key),
    )
    _mark_dirty_if_changed(state, "sharing_policy_text", policy_text)
    if self_termination_access:
        st.markdown("**Permanent termination**")
        termination_key = _widget_key(element_id, version, f"{prefix}_termination")
        value = st.text_area(
            "Stopping condition",
            value=state["termination_condition"],
            height=180,
            key=termination_key,
            placeholder=SELF_TERMINATION_PLACEHOLDER,
            help=(
                "Describe when child Agents may permanently stop themselves."
                if prefix == "cluster"
                else "Describe when this Agent may permanently stop itself."
            ),
            **_preview_scalar_callback(preserve_drafts, element_id, "termination_condition", termination_key),
        )
        _mark_dirty_if_changed(state, "termination_condition", value)
    if temporary_exit_access:
        st.markdown(
            "**Temporary exit**",
            help=(
                "The Tool Planner checks permanent termination first, then these "
                "rules in order after each completed action. The first matching "
                "rule pauses the Agent until a return colour appears."
            ),
        )
        _render_temporary_exit_rows(
            state, element_id, prefix=prefix, preserve_drafts=preserve_drafts
        )


def render_pathway_runtime_fields(values, *, key_for, on_change=None):
    """Shared Agent/cluster controls, also usable inside native forms."""
    st.markdown("**Pathway retrieval**")
    def callback(field):
        return {"on_change": on_change, "args": (field,)} if on_change else {}
    retention = st.number_input(
        "Pathways to retain per task", min_value=1, step=1,
        value=int(values.get("pathway_retention_limit", 60)),
        key=key_for("pathway_retention_limit"),
        help="Keep the best unique pathways across all queries. If fewer pathways exist, keep those available.",
        **callback("pathway_retention_limit"),
    )
    # Keep the widget nullable even after saving a custom value. A numeric
    # default makes Streamlit restore that number when the user clears it.
    query_key = key_for("decomposition_query_limit")
    if query_key not in st.session_state:
        st.session_state[query_key] = values.get("decomposition_query_limit")
    queries = st.number_input(
        "Maximum queries per task (guidance)", min_value=1, step=1,
        value=None,
        placeholder="Use existing guidance",
        key=query_key,
        help="Optional soft maximum across all decomposition tiers. This changes the prompt only; it does not enforce or fill a query count. Clear to use existing guidance.",
        **callback("decomposition_query_limit"),
    )
    return {"pathway_retention_limit": int(retention),
            "decomposition_query_limit": int(queries) if queries is not None else None}


def agent_candidate_from_state(
    state: Mapping[str, Any],
    *,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> dict[str, Any]:
    """Validate one Agent card buffer into the unchanged canonical payloads."""

    prompt_payload = {
        "schema_version": (
            AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4
            if temporary_exit_access else AGENT_PROMPT_DESIGN_SCHEMA_VERSION
        ),
        "task_planner_instructions": state.get("task_planner_instructions", ""),
        "responder_instructions": state.get("responder_instructions", ""),
        "decomposition_instructions": state.get("decomposition_instructions", ""),
        "tool_planner_instructions": state.get("tool_planner_instructions", ""),
        "authored_task": state.get("authored_task", ""),
        "authored_items": authored_items_from_cards(
            state.get("authored_item_rows", [])
        ),
    }
    policy_text = str(state.get("sharing_policy_text") or "").strip()
    if policy_text:
        prompt_payload["sharing_policy"] = json.loads(policy_text)
    if self_termination_access:
        prompt_payload["termination_condition"] = state.get(
            "termination_condition", ""
        )
    if temporary_exit_access:
        prompt_payload["temporary_exit_rules"] = state.get(
            "temporary_exit_rules", []
        )
    return {
        "profile": profile_from_cards(state.get("profile_rows", [])),
        "pathways": pathways_from_cards(state.get("pathway_rows", [])),
        "prompt_design": validate_agent_prompt_design(
            prompt_payload,
            self_termination_access=self_termination_access,
            temporary_exit_access=temporary_exit_access,
        ),
    }


def _new_cluster_state(
    draft: Mapping[str, Any],
    self_termination_access: bool,
    *,
    version: int = 0,
    temporary_exit_access: bool = False,
) -> dict[str, Any]:
    values = dict(draft.get("values", {}) or {})
    source = {
        "draft": deepcopy(dict(draft)),
        "self_termination_access": bool(self_termination_access),
        "temporary_exit_access": bool(temporary_exit_access),
    }
    return {
        "kind": "cluster",
        "version": int(version),
        "source_fingerprint": canonical_fingerprint(source),
        "dirty": False,
        "expanded_section": CLUSTER_SECTION_SIMULATION_AGENT,
        "task_planner_instructions": str(values.get("task_planner_instructions", "") or ""),
        "responder_instructions": str(values.get("responder_instructions", "") or ""),
        "decomposition_instructions": str(values.get("decomposition_instructions", "") or ""),
        "tool_planner_instructions": str(values.get("tool_planner_instructions", "") or ""),
        "sharing_policy_text": (
            json.dumps(values["sharing_policy"], ensure_ascii=False, indent=2)
            if "sharing_policy" in values else ""
        ),
        "authored_task": str(values.get("authored_task", "") or ""),
        "termination_condition": str(values.get("termination_condition", "") or ""),
        "temporary_exit_rules": deepcopy(values.get("temporary_exit_rules", [])),
        "authored_item_rows": authored_items_to_cards(values.get("authored_items", [])),
        "validation_error": "",
    }


def ensure_cluster_state(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    draft: Mapping[str, Any],
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> dict[str, Any]:
    registry = _registry(session_state)
    existing = registry.get(element_id)
    fingerprint = canonical_fingerprint(
        {"draft": dict(draft), "self_termination_access": bool(self_termination_access),
         "temporary_exit_access": bool(temporary_exit_access)}
    )
    if not isinstance(existing, dict) or existing.get("kind") != "cluster":
        existing = _new_cluster_state(
            draft, self_termination_access,
            temporary_exit_access=temporary_exit_access,
        )
        registry[element_id] = existing
    elif not existing.get("dirty") and existing.get("source_fingerprint") != fingerprint:
        existing = _new_cluster_state(
            draft,
            self_termination_access,
            version=int(existing.get("version", 0)) + 1,
            temporary_exit_access=temporary_exit_access,
        )
        registry[element_id] = existing
    return existing


def mark_cluster_saved(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    draft: Mapping[str, Any],
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> None:
    registry = _registry(session_state)
    previous = registry.get(element_id)
    registry[element_id] = _new_cluster_state(
        draft,
        self_termination_access,
        version=(int(previous.get("version", 0)) + 1 if isinstance(previous, dict) else 0),
        temporary_exit_access=temporary_exit_access,
    )


def cluster_values_from_state(state: Mapping[str, Any]) -> dict[str, Any]:
    values = {
        "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
        "task_planner_instructions": str(state.get("task_planner_instructions", "") or ""),
        "responder_instructions": str(state.get("responder_instructions", "") or ""),
        "decomposition_instructions": str(state.get("decomposition_instructions", "") or ""),
        "tool_planner_instructions": str(state.get("tool_planner_instructions", "") or ""),
        "authored_task": str(state.get("authored_task", "") or ""),
        "authored_items": authored_items_from_cards(state.get("authored_item_rows", [])),
        "termination_condition": str(state.get("termination_condition", "") or ""),
        "temporary_exit_rules": deepcopy(state.get("temporary_exit_rules", [])),
    }
    policy_text = str(state.get("sharing_policy_text") or "").strip()
    if policy_text:
        values["sharing_policy"] = json.loads(policy_text)
    return values


def render_cluster_contract_cards(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    draft: Mapping[str, Any],
    self_termination_access: bool,
    temporary_exit_access: bool = False,
    saved_pages: set[str],
    invalid_pages: set[str],
    child_grounding: list[dict[str, Any]],
    ready_to_publish: bool,
    start_position: int = 1,
    identity_active_key: str | None = None,
    active_section: str | None = None,
) -> dict[str, Any]:
    """Render cluster page cards while retaining existing draft/publish actions."""

    state = ensure_cluster_state(
        session_state,
        element_id,
        draft=draft,
        self_termination_access=self_termination_access,
        temporary_exit_access=temporary_exit_access,
    )
    _render_pending_card_toast(state)
    version = int(state.get("version", 0))
    sections = [
        CLUSTER_SECTION_SIMULATION_AGENT,
        CLUSTER_SECTION_TASK_PLANNER,
        CLUSTER_SECTION_DECOMPOSITION,
        CLUSTER_SECTION_TOOL_PLANNING,
    ]
    lifecycle_pages = [
        page
        for page, enabled in (
            ("tool_planner", self_termination_access),
            ("temporary_exit", temporary_exit_access),
        )
        if enabled
    ]
    required_pages = {"simulation_agent", "task_planner", *lifecycle_pages}
    state["expanded_section"] = normalize_section_id(
        "cluster", state.get("expanded_section")
    )
    if state.get("expanded_section") not in sections:
        state["expanded_section"] = sections[0]
    active = state["expanded_section"]
    active_section = normalize_section_id("cluster", active_section)
    # Optional active-section-only presentation (Preview window): one
    # page card at a time; per-page saves, child summaries and publish
    # readiness keep their native owners and semantics.
    section_only = active_section is not None and active_section in sections
    if section_only:
        state["expanded_section"] = active_section
        active = active_section
    identity_active = bool(
        identity_active_key and st.session_state.get(identity_active_key, False)
    )
    if state.get("dirty"):
        st.caption("Unsaved changes" if section_only else "Unsaved changes are preserved while you move between sections.")
    action: str | None = None
    with st.expander(
        f"Child agent data · {len(child_grounding)} children · read-only",
        expanded=False,
    ):
        st.caption(
            "Edit each child's profile and relationships "
            + ("from the Elements tree." if section_only else "in Element setup.")
        )
        if not child_grounding:
            st.caption("No current child agents.")
        for child in child_grounding:
            st.markdown(f"**{child.get('element_id', 'Agent')}**")
            st.caption(
                f"{child.get('profile_count', 0)} profile variables · "
                f"{child.get('pathway_count', 0)} relationships"
            )
    summaries = {
        CLUSTER_SECTION_TASK_PLANNER: (
            "Needs attention" if "task_planner" in invalid_pages else
            "Draft saved" if "task_planner" in saved_pages else "Draft not saved"
        ),
        CLUSTER_SECTION_SIMULATION_AGENT: (
            "Needs attention" if "simulation_agent" in invalid_pages else
            "Draft saved" if "simulation_agent" in saved_pages else "Draft not saved"
        ),
        CLUSTER_SECTION_DECOMPOSITION: "Draft saved" if "decomposition" in saved_pages else "Optional",
        CLUSTER_SECTION_TOOL_PLANNING: (
            "Needs attention" if set(lifecycle_pages) & set(invalid_pages) else
            "Draft saved" if lifecycle_pages and set(lifecycle_pages) <= set(saved_pages) else
            "Draft not saved" if lifecycle_pages else
            "Draft saved" if "tool_planning" in saved_pages else "Optional"
        ),
    }
    section_help = {
        CLUSTER_SECTION_SIMULATION_AGENT: (
            "Author the shared tasks, outcomes, and behaviour for current child Agents."
        ),
        CLUSTER_SECTION_DECOMPOSITION: "Guide each child's profile decomposition and pathway search. Save this draft before publishing it to children.",
        CLUSTER_SECTION_TASK_PLANNER: (
            "Define how child Agents select and order the shared authored work."
        ),
        CLUSTER_SECTION_TOOL_PLANNING: (
            TOOL_PLANNER_SECTION_HELP
            + " Save this draft before publishing it to children."
        ),
    }
    for position, section in enumerate(sections, start=start_position):
        if section_only and section != active:
            continue
        label = CLUSTER_SECTION_LABELS[section]
        card = _render_section_card(
            state,
            element_id=element_id,
            version=version,
            section_id=section,
            position=position,
            label=label,
            summary=summaries[section],
            active=section == active and not identity_active,
            key_prefix="cluster",
            help_text=section_help.get(section),
            identity_active_key=identity_active_key,
            compact=section_only,
        )
        if section != active or identity_active:
            continue
        with card:
            if section == CLUSTER_SECTION_SIMULATION_AGENT:
                with (st.container(height=420, border=True, key="preview_element_tasks_scroll")
                      if section_only else nullcontext()):
                    task_value = st.text_area(
                        "Task context",
                        value=state["authored_task"],
                        height=160,
                        key=_widget_key(element_id, version, "cluster_authored_task"),
                        **_preview_scalar_callback(section_only, element_id, 'authored_task', _widget_key(element_id, version, "cluster_authored_task")),
                    )
                    _mark_dirty_if_changed(state, "authored_task", task_value)
                    _render_authored_items_editor(
                        state, element_id, name_prefix="cluster", compact=section_only
                    )
                    value = st.text_area(
                        "Behaviour instructions",
                        value=state["responder_instructions"],
                        height=180,
                        key=_widget_key(element_id, version, "cluster_responder"),
                        **_preview_scalar_callback(section_only, element_id, 'responder_instructions', _widget_key(element_id, version, "cluster_responder")),
                    )
                    _mark_dirty_if_changed(state, "responder_instructions", value)
                if _commit_button(
                    "Save tasks and behaviour draft",
                    element_id=element_id,
                    action="cluster_save_agent",
                    section_only=section_only,
                    key=_widget_key(element_id, version, "cluster_save_agent"),
                    width="stretch",
                ):
                    action = "save_simulation_agent"
            elif section == CLUSTER_SECTION_TASK_PLANNER:
                value = st.text_area(
                    "Task selection rules",
                    value=state["task_planner_instructions"],
                    height=220,
                    key=_widget_key(element_id, version, "cluster_planner"),
                    **_preview_scalar_callback(section_only, element_id, 'task_planner_instructions', _widget_key(element_id, version, "cluster_planner")),
                            label_visibility="collapsed" if section_only else "visible",
                )
                _mark_dirty_if_changed(state, "task_planner_instructions", value)
                if _commit_button(
                    "Save task-selection draft",
                    element_id=element_id,
                    action="cluster_save_planner",
                    section_only=section_only,
                    key=_widget_key(element_id, version, "cluster_save_planner"),
                    width="stretch",
                ):
                    action = "save_task_planner"
            elif section == CLUSTER_SECTION_DECOMPOSITION:
                _render_decomposition_instructions(state, element_id, "cluster", section_only)
                if _commit_button("Save decomposition draft", element_id=element_id, action="cluster_save_decomposition", section_only=section_only, key=_widget_key(element_id, version, "cluster_save_decomposition"), width="stretch"):
                    action = "save_decomposition"
            elif section == CLUSTER_SECTION_TOOL_PLANNING:
                _render_tool_planner_panel(
                    state,
                    element_id,
                    prefix="cluster",
                    self_termination_access=self_termination_access,
                    temporary_exit_access=temporary_exit_access,
                    preserve_drafts=section_only,
                )
                if _commit_button(
                    "Save Tool Planner draft",
                    element_id=element_id,
                    action="cluster_save_tool",
                    section_only=section_only,
                    key=_widget_key(element_id, version, "cluster_save_tool"),
                    width="stretch",
                ):
                    action = "save_tool_planning"
    saved_count = len(set(saved_pages) & required_pages)
    st.caption(f"{saved_count} of {len(required_pages)} required drafts saved.")
    publish_clicked = _commit_button(
        "Publish design to child agents",
        element_id=element_id,
        action="cluster_publish",
        section_only=section_only,
        key=_widget_key(element_id, version, "cluster_publish"),
        help="Publish saved drafts to current child agents. Save each edited section first." if section_only else None,
        type="primary",
        width="stretch",
        disabled=not ready_to_publish or bool(invalid_pages),
    )
    return {
        "state": state,
        "action": action,
        "publish_clicked": publish_clicked,
    }


def _new_generator_state(
    draft: Mapping[str, Any],
    *,
    version: int = 0,
) -> dict[str, Any]:
    cards = generator_draft_to_cards(draft)
    return {
        "kind": "generator",
        "version": int(version),
        "source_fingerprint": canonical_fingerprint(dict(draft)),
        "dirty": False,
        "expanded_section": GENERATOR_CARD_FIELDS[0][0],
        "cards": cards,
    }


def _seed_generator_task_limit_card(
    state: MutableMapping[str, Any],
    draft: Mapping[str, Any],
) -> None:
    """Seed the limit card once for card states that predate the field.

    A restored checkpoint cannot hold edits to a field that did not exist
    when it was saved, so the first ensure backfills the saved integer's
    string; the one-time flag then keeps later operator edits (including a
    cleared input) untouched.
    """
    if state.get("task_limit_seeded"):
        return
    state["task_limit_seeded"] = True
    cards = state.get("cards", [])
    by_field = {
        str(card.get("field")): card
        for card in cards
        if isinstance(card, Mapping)
    }
    card = by_field.get("max_tool_tasks")
    if card is not None and str(card.get("value", "") or "").strip() != "":
        return
    saved = str(
        draft.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS)
        if isinstance(draft, Mapping)
        else DEFAULT_GENERATOR_MAX_TOOL_TASKS
    )
    if card is None:
        card = {
            "field": "max_tool_tasks",
            "label": GENERATOR_FIELD_LABELS["max_tool_tasks"],
            "value": saved,
        }
        cards.append(card)
        by_field["max_tool_tasks"] = card
    else:
        card["value"] = saved
    state["cards"] = [
        by_field.get(name, {"field": name, "label": label, "value": ""})
        for name, label in GENERATOR_FIELD_LABELS.items()
    ]


def ensure_generator_state(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    draft: Mapping[str, Any],
) -> dict[str, Any]:
    registry = _registry(session_state)
    existing = registry.get(element_id)
    fingerprint = canonical_fingerprint(dict(draft))
    if not isinstance(existing, dict) or existing.get("kind") != "generator":
        existing = _new_generator_state(draft)
        registry[element_id] = existing
    elif not existing.get("dirty") and existing.get("source_fingerprint") != fingerprint:
        existing = _new_generator_state(
            draft, version=int(existing.get("version", 0)) + 1
        )
        registry[element_id] = existing
    elif _fold_generator_role_cards(existing):
        # New widget keys so the Role text area shows the folded text.
        existing["version"] = int(existing.get("version", 0)) + 1
    _seed_generator_task_limit_card(existing, draft)
    return existing


def mark_generator_saved(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    draft: Mapping[str, Any],
) -> None:
    registry = _registry(session_state)
    previous = registry.get(element_id)
    registry[element_id] = _new_generator_state(
        draft,
        version=(int(previous.get("version", 0)) + 1 if isinstance(previous, dict) else 0),
    )


_GENERATOR_SECTION_HELP = {
    "role_operational_scope": (
        "What this Generator is responsible for, its boundaries, and how it weighs evidence."
    ),
    "tool_planning_policy": "When the Generator should send, and when it should not.",
    "content_requirements": "Who receives messages, and what every message must contain.",
    "tracking": "Configure optional trend and snapshot tracking.",
}
_GENERATOR_TEXT_FIELDS = {
    # field: (height, placeholder, help)
    "role_operational_scope": (
        220,
        "Monitors reported workplace incidents for the regional labour market. "
        "Treats verified reports as stronger evidence than rumours. Never "
        "contacts the public directly.",
        "Responsibilities, who it serves, what it must not do, and how it weighs "
        "evidence. Describe the role once, here.",
    ),
    "tool_planning_policy": (
        220,
        "Send when a verified incident affects a reachable party; otherwise "
        "decide no_action. Don't resend an incident already reported.",
        "Triggers, no-action conditions, and deduplication. Don't restate the role.",
    ),
    "content_requirements": (
        180,
        "Include event, affected group, evidence, uncertainty, and required action.",
        "Fields every outbound message must contain.",
    ),
}


def _render_generator_field(
    element_id: str,
    version: int,
    field_name: str,
    raw_value: Any,
    *,
    section_only: bool,
    collapse_label: bool,
) -> Any:
    """Render one stored Generator draft field and return its widget value."""

    callback = _preview_generator_callback(section_only, element_id, version, field_name)
    if field_name == "broadcast_policy":
        current_policy = (
            str(raw_value)
            if str(raw_value) in cbh.GENERATOR_BROADCAST_POLICY_OPTIONS
            else cbh.GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY
        )
        return st.selectbox(
            GENERATOR_FIELD_LABELS[field_name],
            options=list(cbh.GENERATOR_BROADCAST_POLICY_OPTIONS),
            index=list(cbh.GENERATOR_BROADCAST_POLICY_OPTIONS).index(current_policy),
            format_func=lambda item: cbh.GENERATOR_BROADCAST_POLICY_LABELS[item],
            key=_widget_key(element_id, version, "generator_broadcast_policy"),
            label_visibility="collapsed" if collapse_label else "visible",
            **callback,
        )
    if field_name == "max_tool_tasks":
        # Text entry keeps values above JavaScript's exact integer range
        # representable; the raw text survives while the operator types.
        raw_text = st.text_input(
            GENERATOR_FIELD_LABELS[field_name],
            value=str(raw_value if raw_value is not None else ""),
            key=_widget_key(element_id, version, "generator_max_tool_tasks"),
            help=GENERATOR_TASK_LIMIT_HELP,
            label_visibility="collapsed" if collapse_label else "visible",
            **callback,
        )
        try:
            parse_task_limit_input(raw_text, generator_id=element_id)
        except ValueError:
            st.error("Enter a whole number of 1 or greater")
        return raw_text
    if field_name == "tracking":
        tracking_value = cbh.normalize_generator_tracking(raw_value)
        trend_enabled = st.checkbox(
            "Allow trend tracking",
            value=tracking_value["trend"]["enabled"],
            key=_widget_key(
                element_id,
                version,
                "generator_tracking_trend_enabled",
            ),
            help=(
                "Allows the Generator Tool Planner to submit one numerical "
                "trend observation per activation."
            ),
            **callback,
        )
        trend_directive = ""
        if trend_enabled:
            trend_directive = st.text_area(
                "Trend tracking directive",
                value=tracking_value["trend"]["directive"],
                height=150,
                key=_widget_key(
                    element_id,
                    version,
                    "generator_tracking_trend_directive",
                ),
                placeholder=(
                    "Track crime_rate as a numerical trend. State the exact "
                    "variables the Generator should gather."
                ),
                **callback,
            )

        snapshot_enabled = st.checkbox(
            "Allow snapshot tracking",
            value=tracking_value["snapshot"]["enabled"],
            key=_widget_key(
                element_id,
                version,
                "generator_tracking_snapshot_enabled",
            ),
            help=(
                "Allows the Generator Tool Planner to maintain one latest-only "
                "free-form JSON snapshot per activation."
            ),
            **callback,
        )
        snapshot_directive = ""
        if snapshot_enabled:
            snapshot_directive = st.text_area(
                "Snapshot tracking directive",
                value=tracking_value["snapshot"]["directive"],
                height=170,
                key=_widget_key(
                    element_id,
                    version,
                    "generator_tracking_snapshot_directive",
                ),
                placeholder=(
                    "Maintain a JSON snapshot of the current causes, affected "
                    "areas, severity, and interpretation."
                ),
                **callback,
            )

        return {
            "trend": {
                "enabled": trend_enabled,
                "directive": (
                    str(trend_directive or "").strip()
                    if trend_enabled
                    else ""
                ),
            },
            "snapshot": {
                "enabled": snapshot_enabled,
                "directive": (
                    str(snapshot_directive or "").strip()
                    if snapshot_enabled
                    else ""
                ),
            },
        }
    height, placeholder, help_text = _GENERATOR_TEXT_FIELDS[field_name]
    return st.text_area(
        GENERATOR_FIELD_LABELS[field_name],
        value=str(raw_value or ""),
        height=height,
        key=_widget_key(element_id, version, f"generator_{field_name}"),
        placeholder=placeholder,
        help=None if section_only else help_text,
        label_visibility="collapsed" if collapse_label else "visible",
        **callback,
    )


def render_generator_contract_cards(
    session_state: MutableMapping[str, Any],
    element_id: str,
    *,
    draft: Mapping[str, Any],
    start_position: int = 1,
    identity_active_key: str | None = None,
    active_section: str | None = None,
    preview_design: bool = False,
) -> dict[str, Any]:
    """Render the four Generator design sections as compact in-place cards."""

    state = ensure_generator_state(
        session_state, element_id, draft=draft
    )
    version = int(state.get("version", 0))
    field_ids = [field_name for field_name, _ in GENERATOR_CARD_FIELDS]
    state["expanded_section"] = normalize_section_id(
        "generator", state.get("expanded_section")
    )
    active_section = normalize_section_id("generator", active_section)
    if state.get("expanded_section") not in field_ids:
        state["expanded_section"] = field_ids[0]
    active = state["expanded_section"]
    # Optional active-section-only presentation (Preview window): one
    # field card at a time; card state, tracking validation and the
    # save-all action are unchanged.
    section_only = active_section is not None and active_section in field_ids
    if section_only:
        state["expanded_section"] = active_section
        active = active_section
    identity_active = bool(
        identity_active_key and st.session_state.get(identity_active_key, False)
    )
    if state.get("dirty") and not preview_design:
        st.caption("Unsaved changes" if section_only else "Unsaved changes are preserved while you move between sections.")
    card_by_field = {
        str(card["field"]): card for card in state.get("cards", [])
    }

    def card_for(field_name: str) -> dict[str, Any]:
        return card_by_field.setdefault(
            field_name,
            {"field": field_name, "label": GENERATOR_FIELD_LABELS[field_name], "value": ""},
        )

    for position, (section_id, label, fields) in enumerate(
        GENERATOR_CARD_SECTIONS,
        start=start_position,
    ):
        if section_only and section_id != active:
            continue
        values = {name: card_for(name).get("value", "") for name in fields}
        if section_id == "tracking":
            tracking_value = cbh.normalize_generator_tracking(values["tracking"])
            enabled_count = sum(
                int(tracking_value[channel]["enabled"])
                for channel in ("trend", "snapshot")
            )
            summary = (
                "Disabled"
                if enabled_count == 0
                else f"{enabled_count} tracker(s) enabled"
            )
        else:
            summary = "Complete" if str(values[fields[-1]] or "").strip() else "Needs content"
            if "broadcast_policy" in fields:
                policy = cbh.GENERATOR_BROADCAST_POLICY_LABELS.get(
                    str(values["broadcast_policy"]), "Choose a recipient policy"
                )
                summary = f"{policy} · {summary}"
        card = st.container() if preview_design else _render_section_card(
            state,
            element_id=element_id,
            version=version,
            section_id=section_id,
            position=position,
            label=label,
            summary=summary,
            active=section_id == active and not identity_active,
            key_prefix="generator",
            help_text=_GENERATOR_SECTION_HELP.get(section_id),
            identity_active_key=identity_active_key,
            compact=section_only,
        )
        if not preview_design and (section_id != active or identity_active):
            continue
        with card:
            if preview_design:
                st.markdown(f"**{label}**")
            for field_name in fields:
                raw_value = values[field_name]
                value = _render_generator_field(
                    element_id,
                    version,
                    field_name,
                    raw_value,
                    section_only=section_only or preview_design,
                    collapse_label=(section_only or preview_design) and len(fields) == 1,
                )
                if value != raw_value:
                    card_for(field_name)["value"] = value
                    state["cards"] = [card_for(name) for name in GENERATOR_FIELD_LABELS]
                    state["dirty"] = True
    submitted = _commit_button(
        "Save generator design",
        element_id=element_id,
        action="generator_save_contract",
        section_only=section_only or preview_design,
        key=_widget_key(element_id, version, "generator_save_contract"),
        help=("Save the public description and all design sections." if preview_design else
              "Save all design sections. Identity and runtime settings are saved separately." if section_only else None),
        type="primary",
        width="stretch",
    )
    return {"submitted": submitted, "state": state}


def generator_candidate_from_state(
    state: Mapping[str, Any],
    *,
    narrative: str,
    generator_id: Any = "",
) -> dict[str, Any]:
    return generator_draft_from_cards(
        state.get("cards", []), narrative=narrative, generator_id=generator_id
    )



# Pure draft-staging handlers (each only folds one widget value into this
# module's card registry and is idempotent). Update checkpoint replays them for
# widgets changed in the same interaction as its click, so a final keystroke
# is captured even when Streamlit runs the button callback first.
from simulation_engine.interface_designs.checkpoint_action_view import (  # noqa: E402
    register_draft_staging_callback as _register_draft_staging_callback,
)

for _staging_callback in (
    _preview_scalar_widget_changed,
    _capture_preview_authored_widgets,
    _preview_outcome_key_changed,
    _preview_generator_widget_changed,
    _capture_preview_temporary_exit_widgets,
    _update_advanced_json_widget,
    _update_profile_row_widget,
    _update_pathway_row_widget,
):
    _register_draft_staging_callback(_staging_callback)

__all__ = [
    "AGENT_SECTION_BEHAVIOUR",
    "AGENT_SECTION_DECOMPOSITION",
    "AGENT_SECTION_PATHWAYS",
    "AGENT_SECTION_PROFILE",
    "AGENT_SECTION_TASK_PLANNER",
    "AGENT_SECTION_TASKS",
    "AGENT_SECTION_TEMPORARY_EXIT",
    "AGENT_SECTION_TERMINATION",
    "AGENT_SECTION_TOOL_PLANNING",
    "CARD_STATE_PREFIX",
    "CARD_STATE_REGISTRY_KEY",
    "CLUSTER_SECTION_CHILD_GROUNDING",
    "CLUSTER_SECTION_DECOMPOSITION",
    "CLUSTER_SECTION_SIMULATION_AGENT",
    "CLUSTER_SECTION_TASK_PLANNER",
    "CLUSTER_SECTION_TEMPORARY_EXIT",
    "CLUSTER_SECTION_TOOL_PLANNER",
    "CLUSTER_SECTION_TOOL_PLANNING",
    "GENERATOR_CARD_FIELDS",
    "GENERATOR_CARD_SECTIONS",
    "GENERATOR_FIELD_LABELS",
    "agent_candidate_from_state",
    "authored_items_from_cards",
    "authored_items_to_cards",
    "canonical_fingerprint",
    "clear_orphaned_card_state",
    "cluster_values_from_state",
    "ensure_agent_state",
    "ensure_cluster_state",
    "ensure_generator_state",
    "generator_candidate_from_state",
    "generator_draft_from_cards",
    "generator_draft_to_cards",
    "mark_agent_saved",
    "mark_cluster_saved",
    "mark_generator_saved",
    "merge_generator_role",
    "normalize_section_id",
    "pathways_from_cards",
    "pathways_to_cards",
    "profile_from_cards",
    "profile_to_cards",
    "rebase_agent_profile_state",
    "rebase_cluster_child_prompt_state",
    "render_agent_contract_cards",
    "render_pathway_runtime_fields",
    "render_cluster_contract_cards",
    "render_generator_contract_cards",
]
