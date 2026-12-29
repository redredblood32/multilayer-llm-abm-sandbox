"""Strict authored prompt schema shared by the Agent UI and runtime."""

from __future__ import annotations

import json
from collections.abc import Mapping
import re
from typing import Any

from simulation_engine.sub_agents.agent_grounding_schema import validate_agent_profile


AGENT_PROMPT_DESIGN_SCHEMA_VERSION = "simulation_agent_prompt_design.v3"
AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4 = "simulation_agent_prompt_design.v4"
AGENT_PROMPT_DESIGN_BASE_FIELDS = {
    "schema_version",
    "task_planner_instructions",
    "responder_instructions",
    "authored_task",
    "authored_items",
}
AGENT_PROMPT_DESIGN_FIELDS = AGENT_PROMPT_DESIGN_BASE_FIELDS | {
    "termination_condition",
}
AGENT_PROMPT_DESIGN_FIELDS_V4 = AGENT_PROMPT_DESIGN_BASE_FIELDS | {
    "termination_condition",
    "temporary_exit_rules",
}
# Optional supplementary guidance; blank values are omitted when normalized.
OPTIONAL_INSTRUCTION_FIELDS = (
    "decomposition_instructions",
    "tool_planner_instructions",
)
SHARING_POLICY_SCHEMA_VERSION = "tool_planner_sharing_policy.v1"
TEMPORARY_EXIT_RULE_KEYS = {
    "rule_id",
    "exit_colors",
    "condition",
    "return_colors",
}
MAX_TEMPORARY_EXIT_RULES = 50
MAX_TEMPORARY_EXIT_COLORS = 64
LEGACY_AGENT_PROMPT_FIELDS = {
    "contract",
    "contract_builder",
    "pipeline",
    "pipeline_contracts",
    "prompt_static",
}


class AgentPromptDesignError(ValueError):
    """Raised when authored Agent prompt content is missing or malformed."""


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise AgentPromptDesignError(f"{label} must be JSON-compatible") from exc


def _validate_outcome_contract(value: Any, *, item_id: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"mode", "options"}:
        raise AgentPromptDesignError(
            f"{item_id}.outcome_contract must contain exactly mode/options"
        )
    mode = str(value.get("mode") or "").strip()
    if mode not in {"catalogue", "open_response"}:
        raise AgentPromptDesignError(
            f"{item_id}.outcome_contract.mode must be catalogue or open_response"
        )
    options = value.get("options")
    if not isinstance(options, list) or not options:
        raise AgentPromptDesignError(
            f"{item_id}.outcome_contract.options must be a non-empty list"
        )
    normalized: list[dict[str, str]] = []
    keys: set[str] = set()
    labels: set[str] = set()
    for index, option in enumerate(options, start=1):
        if not isinstance(option, Mapping) or set(option) != {"key", "label"}:
            raise AgentPromptDesignError(
                f"{item_id} outcome option {index} must contain key/label"
            )
        key = str(option.get("key") or "").strip()
        label = " ".join(str(option.get("label") or "").split())
        if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", key):
            raise AgentPromptDesignError(
                f"{item_id} outcome option {index} has an invalid key"
            )
        if (
            re.fullmatch(r"(?:L|M|V|P|SURR)[1-9][0-9]*", key)
            or key in {"L", "M", "V", "P", "SURR"}
        ):
            raise AgentPromptDesignError(
                f"{item_id} outcome key collides with evidence vocabulary"
            )
        if not label or len(label) > 120:
            raise AgentPromptDesignError(
                f"{item_id} outcome option {index} has an invalid label"
            )
        if key in keys or label in labels:
            raise AgentPromptDesignError(
                f"{item_id} outcome option keys and labels must be unique"
            )
        keys.add(key)
        labels.add(label)
        normalized.append({"key": key, "label": label})
    if mode == "open_response" and normalized != [
        {"key": "OPEN_RESPONSE", "label": "Open response"}
    ]:
        raise AgentPromptDesignError(
            f"{item_id} open_response must use OPEN_RESPONSE / Open response"
        )
    return {"mode": mode, "options": normalized}


def validate_authored_items(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise AgentPromptDesignError("authored_items must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(value, start=1):
        if not isinstance(item, Mapping) or set(item) != {
            "item_id",
            "kind",
            "text",
            "authored_subitem_ordinal",
            "outcome_contract",
        }:
            raise AgentPromptDesignError(
                f"authored_items[{index - 1}] must use the atomic item schema"
            )
        item_id = str(item.get("item_id") or "").strip()
        if not re.fullmatch(r"A[1-9][0-9]*", item_id):
            raise AgentPromptDesignError(
                f"authored_items[{index - 1}].item_id must use A1..AN"
            )
        if item_id in seen_ids:
            raise AgentPromptDesignError(f"duplicate authored item_id {item_id}")
        seen_ids.add(item_id)
        kind = str(item.get("kind") or "").strip().casefold()
        if kind not in {"question", "task"}:
            raise AgentPromptDesignError(f"{item_id}.kind must be question or task")
        text = str(item.get("text") or "").strip()
        if not text:
            raise AgentPromptDesignError(f"{item_id}.text must be non-empty")
        ordinal = item.get("authored_subitem_ordinal")
        if (
            isinstance(ordinal, bool)
            or not isinstance(ordinal, int)
            or ordinal < 1
        ):
            raise AgentPromptDesignError(
                f"{item_id}.authored_subitem_ordinal must be a positive integer"
            )
        normalized.append(
            {
                "item_id": item_id,
                "kind": kind,
                "text": text,
                "authored_subitem_ordinal": ordinal,
                "outcome_contract": _validate_outcome_contract(
                    item.get("outcome_contract"),
                    item_id=item_id,
                ),
            }
        )
    return _json_copy(normalized, label="authored_items")


def validate_sharing_policy(value: Any, authored_items: Any) -> dict[str, Any]:
    """Check an opt-in, study-authored permission row for every authored item."""
    items = validate_authored_items(authored_items)
    by_id = {item["item_id"]: item for item in items}
    if not isinstance(value, Mapping) or set(value) != {"schema_version", "items"}:
        raise AgentPromptDesignError("sharing_policy must contain schema_version and items")
    if value["schema_version"] != SHARING_POLICY_SCHEMA_VERSION:
        raise AgentPromptDesignError("unsupported sharing_policy.schema_version")
    rows = value["items"]
    if not isinstance(rows, list):
        raise AgentPromptDesignError("sharing_policy.items must be a list")
    normalized = []
    seen = set()
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "authored_item_id", "permitted_answer_keys", "related_authored_item_id"
        }:
            raise AgentPromptDesignError(
                "each sharing_policy item requires authored_item_id, "
                "permitted_answer_keys and related_authored_item_id"
            )
        item_id = row["authored_item_id"]
        if not isinstance(item_id, str) or item_id not in by_id or item_id in seen:
            raise AgentPromptDesignError(f"unknown or duplicate sharing_policy item {item_id!r}")
        seen.add(item_id)
        keys = row["permitted_answer_keys"]
        allowed_keys = {option["key"] for option in by_id[item_id]["outcome_contract"]["options"]}
        if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys) or len(keys) != len(set(keys)) or not set(keys) <= allowed_keys:
            raise AgentPromptDesignError(f"{item_id} has invalid permitted_answer_keys")
        related = row["related_authored_item_id"]
        if related is not None and (
            not isinstance(related, str) or related not in by_id or related == item_id
        ):
            raise AgentPromptDesignError(f"{item_id} has an invalid related_authored_item_id")
        if related is not None and not keys:
            raise AgentPromptDesignError(f"{item_id} cannot pair a decision without a permitted answer")
        normalized.append({
            "authored_item_id": item_id,
            "permitted_answer_keys": list(keys),
            "related_authored_item_id": related,
        })
    if seen != set(by_id):
        raise AgentPromptDesignError(
            "sharing_policy needs a row for every authored item; missing "
            + ", ".join(sorted(set(by_id) - seen))
        )
    return _json_copy({"schema_version": SHARING_POLICY_SCHEMA_VERSION, "items": normalized}, label="sharing_policy")


def validate_temporary_exit_rules(value: Any) -> list[dict[str, Any]]:
    """Validate and normalize ordered temporary-exit rows."""
    if not isinstance(value, list) or not value:
        raise AgentPromptDesignError(
            "temporary_exit_rules must be a non-empty list when "
            "temporary-exit access is enabled"
        )
    if len(value) > MAX_TEMPORARY_EXIT_RULES:
        raise AgentPromptDesignError(
            f"temporary_exit_rules must contain at most "
            f"{MAX_TEMPORARY_EXIT_RULES} ordered rows"
        )
    normalized: list[dict[str, Any]] = []
    seen_rule_ids: set[str] = set()
    for index, row in enumerate(value, start=1):
        if not isinstance(row, Mapping) or set(row) != TEMPORARY_EXIT_RULE_KEYS:
            raise AgentPromptDesignError(
                f"temporary_exit_rules row {index} must contain exactly "
                "rule_id/exit_colors/condition/return_colors"
            )
        raw_rule_id = row.get("rule_id")
        rule_id = raw_rule_id.strip() if isinstance(raw_rule_id, str) else ""
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", rule_id):
            raise AgentPromptDesignError(
                f"temporary_exit_rules row {index}.rule_id must use 1-64 "
                "characters: letters, digits, '_' or '-', starting with a letter"
            )
        if rule_id in seen_rule_ids:
            raise AgentPromptDesignError(
                f"duplicate temporary_exit_rules rule_id {rule_id!r}"
            )
        seen_rule_ids.add(rule_id)
        raw_condition = row.get("condition")
        condition = raw_condition.strip() if isinstance(raw_condition, str) else ""
        if not condition:
            raise AgentPromptDesignError(
                f"{rule_id}.condition must be a non-empty researcher-authored "
                "string about the completed narrated action"
            )
        colors: dict[str, tuple[str, ...]] = {}
        for field_name in ("exit_colors", "return_colors"):
            raw_colors = row.get(field_name)
            if not isinstance(raw_colors, list) or not raw_colors:
                raise AgentPromptDesignError(
                    f"{rule_id}.{field_name} must be a non-empty list of colours"
                )
            if len(raw_colors) > MAX_TEMPORARY_EXIT_COLORS:
                raise AgentPromptDesignError(
                    f"{rule_id}.{field_name} must contain at most "
                    f"{MAX_TEMPORARY_EXIT_COLORS} colours"
                )
            cleaned: list[str] = []
            seen_colors: set[str] = set()
            for color_index, raw_color in enumerate(raw_colors, start=1):
                if isinstance(raw_color, bool) or not isinstance(raw_color, str):
                    raise AgentPromptDesignError(
                        f"{rule_id}.{field_name} item {color_index} must be a "
                        "non-empty string"
                    )
                color = raw_color.strip().lower()
                if not color:
                    raise AgentPromptDesignError(
                        f"{rule_id}.{field_name} item {color_index} must be a "
                        "non-empty string"
                    )
                if color in seen_colors:
                    raise AgentPromptDesignError(
                        f"{rule_id}.{field_name} contains duplicate colour "
                        f"{color!r}"
                    )
                seen_colors.add(color)
                cleaned.append(color)
            colors[field_name] = tuple(cleaned)
        normalized.append(
            {
                "rule_id": rule_id,
                "exit_colors": list(colors["exit_colors"]),
                "condition": condition,
                "return_colors": list(colors["return_colors"]),
            }
        )
    return _json_copy(normalized, label="temporary_exit_rules")


def validate_agent_prompt_design(
    value: Any,
    *,
    self_termination_access: bool | None = None,
    temporary_exit_access: bool | None = None,
) -> dict[str, Any]:
    """Validate and detach the complete no-fallback Agent prompt design."""
    if not isinstance(value, Mapping):
        raise AgentPromptDesignError("agent_prompt_design must be a dictionary")
    keys = set(value)
    termination_enabled = (
        "termination_condition" in keys
        if self_termination_access is None
        else self_termination_access
    )
    if not isinstance(termination_enabled, bool):
        raise AgentPromptDesignError("self_termination_access must be a boolean")
    temporary_exit_enabled = (
        "temporary_exit_rules" in keys
        if temporary_exit_access is None
        else temporary_exit_access
    )
    if not isinstance(temporary_exit_enabled, bool):
        raise AgentPromptDesignError(
            "temporary_exit_access must be a boolean"
        )
    schema_version = value.get("schema_version")
    if temporary_exit_enabled:
        if schema_version != AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4:
            raise AgentPromptDesignError(
                "temporary-exit access requires agent_prompt_design."
                f"schema_version {AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4!r}; "
                f"got {schema_version!r}"
            )
        expected_fields = AGENT_PROMPT_DESIGN_BASE_FIELDS | {
            "temporary_exit_rules"
        }
        if termination_enabled:
            expected_fields = expected_fields | {"termination_condition"}
    else:
        if schema_version == AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4:
            raise AgentPromptDesignError(
                "agent_prompt_design.schema_version "
                f"{AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4!r} requires "
                "temporary-exit access to be enabled"
            )
        if schema_version != AGENT_PROMPT_DESIGN_SCHEMA_VERSION:
            raise AgentPromptDesignError(
                "agent_prompt_design.schema_version must be "
                f"{AGENT_PROMPT_DESIGN_SCHEMA_VERSION!r} or "
                f"{AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4!r}"
            )
        expected_fields = (
            AGENT_PROMPT_DESIGN_FIELDS
            if termination_enabled
            else AGENT_PROMPT_DESIGN_BASE_FIELDS
        )
    for optional_field in OPTIONAL_INSTRUCTION_FIELDS:
        if optional_field in keys:
            expected_fields = expected_fields | {optional_field}
    if "sharing_policy" in keys:
        expected_fields = expected_fields | {"sharing_policy"}
    if keys != expected_fields:
        missing = sorted(expected_fields - keys)
        extra = sorted(keys - expected_fields)
        details: list[str] = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if extra:
            details.append("unsupported: " + ", ".join(extra))
        raise AgentPromptDesignError(
            "agent_prompt_design must contain exactly the enabled prompt-design "
            f"fields ({'; '.join(details)})"
        )
    normalized: dict[str, Any] = {
        "schema_version": schema_version,
    }
    for field_name in (
        "task_planner_instructions",
        "responder_instructions",
        "authored_task",
    ):
        raw = value.get(field_name)
        if not isinstance(raw, str) or not raw.strip():
            raise AgentPromptDesignError(
                f"agent_prompt_design.{field_name} must be a non-empty string"
            )
        normalized[field_name] = raw.strip()
    for optional_field in OPTIONAL_INSTRUCTION_FIELDS:
        instructions = value.get(optional_field, "")
        if not isinstance(instructions, str):
            raise AgentPromptDesignError(f"agent_prompt_design.{optional_field} must be a string")
        if instructions.strip():
            normalized[optional_field] = instructions.strip()
    normalized["authored_items"] = validate_authored_items(
        value.get("authored_items")
    )
    if "sharing_policy" in keys:
        normalized["sharing_policy"] = validate_sharing_policy(
            value["sharing_policy"], normalized["authored_items"]
        )
    if termination_enabled:
        condition = value.get("termination_condition")
        if not isinstance(condition, str) or not condition.strip():
            raise AgentPromptDesignError(
                "agent_prompt_design.termination_condition must be a non-empty "
                "researcher-authored string when self-termination access is enabled"
            )
        normalized["termination_condition"] = condition.strip()
    if temporary_exit_enabled:
        normalized["temporary_exit_rules"] = validate_temporary_exit_rules(
            value.get("temporary_exit_rules")
        )
    return _json_copy(normalized, label="agent_prompt_design")


def reject_legacy_agent_prompt_fields(value: Mapping[str, Any], *, label: str) -> None:
    """Fail closed when an Agent descriptor still carries legacy prompt fields."""
    legacy = sorted(LEGACY_AGENT_PROMPT_FIELDS & set(value))
    if legacy:
        raise AgentPromptDesignError(
            f"{label} uses unsupported legacy Agent prompt fields: "
            + ", ".join(legacy)
        )


__all__ = [
    "AGENT_PROMPT_DESIGN_BASE_FIELDS",
    "AGENT_PROMPT_DESIGN_FIELDS",
    "AGENT_PROMPT_DESIGN_FIELDS_V4",
    "AGENT_PROMPT_DESIGN_SCHEMA_VERSION",
    "AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4",
    "AgentPromptDesignError",
    "LEGACY_AGENT_PROMPT_FIELDS",
    "MAX_TEMPORARY_EXIT_COLORS",
    "MAX_TEMPORARY_EXIT_RULES",
    "OPTIONAL_INSTRUCTION_FIELDS",
    "SHARING_POLICY_SCHEMA_VERSION",
    "TEMPORARY_EXIT_RULE_KEYS",
    "reject_legacy_agent_prompt_fields",
    "validate_authored_items",
    "validate_sharing_policy",
    "validate_agent_profile",
    "validate_agent_prompt_design",
    "validate_temporary_exit_rules",
]
