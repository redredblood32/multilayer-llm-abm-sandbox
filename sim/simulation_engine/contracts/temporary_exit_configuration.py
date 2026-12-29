"""Shared grid/policy checks for temporary exit, independent of Streamlit."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TemporaryExitConfigurationIssue:
    agent_id: str
    code: str
    message: str


def configured_abm_colors(payload: Mapping[str, Any] | None) -> tuple[str, ...]:
    payload = payload if isinstance(payload, Mapping) else {}
    colors = {str(payload.get("default_color", "white")).strip().lower()}
    schedule = payload.get("dp_colors", {})
    if isinstance(schedule, Mapping):
        for color_map in schedule.values():
            if isinstance(color_map, Mapping):
                colors.update(value.strip().lower() for value in color_map.values()
                              if isinstance(value, str) and value.strip())
    return tuple(sorted(colors - {""}))


def _agent_type(value: Any) -> str | None:
    return None if value is None or isinstance(value, bool) else str(value).strip() or None


def validate_temporary_exit_configuration(
    agent_descriptors: Mapping[Any, Any],
    lifecycle_payload: Mapping[str, Any] | None,
    abm_payload: Mapping[str, Any] | None,
) -> tuple[TemporaryExitConfigurationIssue, ...]:
    """Return actionable cross-configuration errors; structural checks live elsewhere.

    Activation eligibility here is by type and positive budget. Spatial/layer
    matching and eventual colour reachability remain runtime responsibilities.
    """
    rules = lifecycle_payload.get("rules", []) if isinstance(lifecycle_payload, Mapping) else []
    if not isinstance(rules, list):
        rules = []
    colors = configured_abm_colors(abm_payload)
    issues = []
    for agent_id, agent in agent_descriptors.items():
        if not isinstance(agent, Mapping) or agent.get("temporary_exit_access") is not True:
            continue
        agent_type = _agent_type(agent.get("agent_type"))
        eligible = False
        for rule in rules:
            if not isinstance(rule, Mapping):
                continue
            budget = rule.get("budget", rule.get("depth", 1))
            if (str(rule.get("target_element_type", "agent")).strip().lower() == "agent"
                    and str(rule.get("action", "activate")).strip().lower() == "activate"
                    and isinstance(budget, int) and not isinstance(budget, bool) and budget > 0
                    and _agent_type(rule.get("agent_type", "*")) in ("*", agent_type)):
                eligible = True
                break
        if not eligible:
            issues.append(TemporaryExitConfigurationIssue(str(agent_id), "activation", (
                f"Agent {agent_id} has Temporary exit enabled, but no positive-budget "
                "activation rule applies to its agent type. Configure an activation "
                "rule or disable Temporary exit."
            )))
        design = agent.get("agent_prompt_design", {})
        exit_rules = design.get("temporary_exit_rules", []) if isinstance(design, Mapping) else []
        if not isinstance(exit_rules, list):
            continue
        for rule in exit_rules:
            if not isinstance(rule, Mapping):
                continue
            for field in ("exit_colors", "return_colors"):
                values = rule.get(field, [])
                if not isinstance(values, list):
                    continue
                for value in values:
                    if isinstance(value, str) and value.strip().lower() not in colors:
                        issues.append(TemporaryExitConfigurationIssue(str(agent_id), "color", (
                            f"Agent {agent_id}, rule {rule.get('rule_id', '?')}: {field} "
                            f"colour {value!r} is not configured in the grid. "
                            f"Available colours: {', '.join(colors)}."
                        )))
    return tuple(issues)
