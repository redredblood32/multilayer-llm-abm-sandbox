"""Structured readiness diagnostics for the Simulation Engine run controls."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any

from simulation_engine.contracts.agent_grounding_contract import (
    normalize_agent_pathways,
    validate_agent_profile,
)
from simulation_engine.sub_agents.agent_prompt_design import (
    LEGACY_AGENT_PROMPT_FIELDS,
    validate_agent_prompt_design,
)
from simulation_engine.contracts.temporary_exit_configuration import validate_temporary_exit_configuration


_PROMPT_FIELD_LABELS = {
    "task_planner_instructions": "Task Selection and Routing Instructions",
    "responder_instructions": "Agent Behaviour Instructions",
    "authored_task": "Authored Agent Task",
    "authored_items": "Atomic Authored Items",
    "termination_condition": "Self-Termination Condition",
    "temporary_exit_rules": "Temporary-Exit Rules",
}
_AGENT_ISSUE_ORDER = {
    "invalid_descriptor": 0,
    "legacy_prompt_fields": 1,
    "missing_profile": 2,
    "invalid_profile": 3,
    "invalid_pathways": 4,
    "missing_prompt": 5,
    "incomplete_prompt": 6,
    "invalid_prompt": 7,
}


@dataclass(frozen=True)
class SimulationReadinessIssue:
    """One safe, actionable readiness issue for the compact run UI."""

    key: str
    action: str
    affected_ids: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class SimulationRunReadinessReport:
    """One immutable snapshot of run-gate state and its UI explanations."""

    lock_state: dict[str, bool]
    blockers: tuple[str, ...]
    issues: tuple[SimulationReadinessIssue, ...] = ()

    @property
    def ready(self) -> bool:
        return all(self.lock_state.values())


@dataclass(frozen=True)
class SimulationRunReadinessView:
    """Bounded primary copy plus complete optional readiness details."""

    headline: str
    actions: tuple[str, ...]
    remaining_action_count: int
    details: tuple[str, ...]


def _natural_key(value: Any) -> tuple[tuple[int, Any], ...]:
    parts = re.split(r"(\d+)", str(value).casefold())
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in parts
        if part
    )


def _clean_reason(value: Any) -> str:
    return str(value or "Validation failed").strip().rstrip(".")


def _agent_list(agent_ids: list[str]) -> str:
    return ", ".join(sorted(agent_ids, key=_natural_key))


def _missing_prompt_fields(
    value: Mapping[Any, Any],
    *,
    self_termination_access: bool,
    temporary_exit_access: bool = False,
) -> tuple[str, ...]:
    missing: list[str] = []
    for field_name, field_label in _PROMPT_FIELD_LABELS.items():
        if field_name == "termination_condition" and not self_termination_access:
            continue
        if field_name == "temporary_exit_rules" and not temporary_exit_access:
            continue
        raw_value = value.get(field_name)
        if field_name in {"authored_items", "temporary_exit_rules"}:
            missing_value = not isinstance(raw_value, list) or not raw_value
        else:
            missing_value = not isinstance(raw_value, str) or not raw_value.strip()
        if missing_value:
            missing.append(field_label)
    return tuple(missing)


def _collect_agent_issues(
    agent_descriptors: Mapping[Any, Any],
) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for raw_agent_id, raw_descriptor in agent_descriptors.items():
        agent_id = str(raw_agent_id)
        if not isinstance(raw_descriptor, Mapping):
            grouped[("invalid_descriptor", "expected a dictionary")].append(agent_id)
            continue
        descriptor = raw_descriptor
        self_termination_access = descriptor.get("self_termination_access", False)
        if not isinstance(self_termination_access, bool):
            grouped[("invalid_descriptor", "self_termination_access must be a boolean")].append(agent_id)
            continue
        temporary_exit_access = descriptor.get("temporary_exit_access", False)
        if not isinstance(temporary_exit_access, bool):
            grouped[("invalid_descriptor", "temporary_exit_access must be a boolean")].append(agent_id)
            continue

        legacy_fields = sorted(
            LEGACY_AGENT_PROMPT_FIELDS & set(descriptor),
            key=str.casefold,
        )
        if legacy_fields:
            grouped[
                ("legacy_prompt_fields", ", ".join(legacy_fields))
            ].append(agent_id)

        if "profile" not in descriptor:
            grouped[("missing_profile", "")].append(agent_id)
        else:
            try:
                validate_agent_profile(descriptor.get("profile"))
            except (TypeError, ValueError) as exc:
                grouped[("invalid_profile", _clean_reason(exc))].append(agent_id)

        try:
            normalize_agent_pathways(descriptor.get("pathways"))
        except (TypeError, ValueError) as exc:
            grouped[("invalid_pathways", _clean_reason(exc))].append(agent_id)

        raw_prompt = descriptor.get("agent_prompt_design")
        if raw_prompt is None:
            grouped[("missing_prompt", "")].append(agent_id)
            continue
        if isinstance(raw_prompt, Mapping):
            missing_fields = _missing_prompt_fields(
                raw_prompt,
                self_termination_access=self_termination_access,
                temporary_exit_access=temporary_exit_access,
            )
            if missing_fields:
                grouped[
                    ("incomplete_prompt", ", ".join(missing_fields))
                ].append(agent_id)
                continue
        try:
            validate_agent_prompt_design(
                raw_prompt,
                self_termination_access=self_termination_access,
                temporary_exit_access=temporary_exit_access,
            )
        except (TypeError, ValueError) as exc:
            grouped[("invalid_prompt", _clean_reason(exc))].append(agent_id)
    return grouped


def _format_agent_issue(
    issue_kind: str,
    detail: str,
    agent_ids: list[str],
) -> str:
    ids = _agent_list(agent_ids)
    count = len(agent_ids)
    if issue_kind == "invalid_descriptor":
        if count == 1:
            return f"Agent {ids} has an invalid descriptor: {detail}."
        return (
            f"Descriptors are invalid for {count} agents: {ids}. "
            f"Reason: {detail}."
        )
    if issue_kind == "legacy_prompt_fields":
        if count == 1:
            return (
                f"Unsupported legacy prompt fields were found for agent {ids}: "
                f"{detail}."
            )
        return (
            f"Unsupported legacy prompt fields were found for {count} agents: "
            f"{ids}. Fields: {detail}."
        )
    if issue_kind == "missing_profile":
        if count == 1:
            return f"Agent {ids} is missing a profile."
        return f"Profiles are missing for {count} agents: {ids}."
    if issue_kind == "invalid_profile":
        if count == 1:
            return f"Agent {ids} has an invalid profile: {detail}."
        return (
            f"Profiles are invalid for {count} agents: {ids}. "
            f"Reason: {detail}."
        )
    if issue_kind == "invalid_pathways":
        if count == 1:
            return f"Agent {ids} has invalid pathways: {detail}."
        return (
            f"Pathways are invalid for {count} agents: {ids}. "
            f"Reason: {detail}."
        )
    if issue_kind == "missing_prompt":
        if count == 1:
            return f"Agent {ids} is missing an Agent Prompt Design."
        return f"Agent Prompt Design is missing for {count} agents: {ids}."
    if issue_kind == "incomplete_prompt":
        if count == 1:
            return (
                f"Agent {ids} has an incomplete Agent Prompt Design. "
                f"Missing: {detail}."
            )
        return (
            f"Agent Prompt Design is incomplete for {count} agents: {ids}. "
            f"Missing: {detail}."
        )
    if count == 1:
        return f"Agent {ids} has an invalid Agent Prompt Design: {detail}."
    return (
        f"Agent Prompt Design is invalid for {count} agents: {ids}. "
        f"Reason: {detail}."
    )


def _agent_issue_action(issue_kind: str, count: int) -> str:
    suffix = "1 agent" if count == 1 else f"{count} agents"
    if issue_kind == "invalid_descriptor":
        return f"Correct invalid descriptors for {suffix}."
    if issue_kind == "legacy_prompt_fields":
        return f"Remove unsupported prompt fields for {suffix}."
    if issue_kind == "missing_profile":
        return f"Add profiles for {suffix}."
    if issue_kind == "invalid_profile":
        return f"Correct invalid profiles for {suffix}."
    if issue_kind == "invalid_pathways":
        return f"Correct pathways for {suffix}."
    return f"Complete Agent Prompt Design for {suffix}."


def _readiness_detail(issue: SimulationReadinessIssue) -> str:
    if not issue.affected_ids:
        return issue.action
    return (
        f"{issue.action} Affected agents: "
        f"{', '.join(issue.affected_ids)}."
    )


def build_simulation_run_readiness(
    *,
    network_locked: bool,
    abm_locked: bool,
    agent_descriptors: Mapping[Any, Any],
    lifecycle_locked: bool,
    exposure_locked: bool,
    exposure_error: str | None,
    llm_locked: bool,
    sim_loop_locked: bool,
    lifecycle_payload: Mapping[str, Any] | None = None,
    abm_payload: Mapping[str, Any] | None = None,
) -> SimulationRunReadinessReport:
    """Build the canonical run-gate state and grouped user-facing blockers."""

    blockers: list[str] = []
    issues: list[SimulationReadinessIssue] = []
    if not network_locked:
        blockers.append("Network Design is not locked.")
        issues.append(
            SimulationReadinessIssue(
                key="network",
                action="Lock Network Design.",
            )
        )
    if not abm_locked:
        blockers.append("ABM Design is not locked.")
        issues.append(
            SimulationReadinessIssue(
                key="abm",
                action="Lock ABM Design.",
            )
        )

    agent_issues = _collect_agent_issues(agent_descriptors)
    for (issue_kind, detail), agent_ids in sorted(
        agent_issues.items(),
        key=lambda item: (
            _AGENT_ISSUE_ORDER[item[0][0]],
            item[0][1].casefold(),
        ),
    ):
        blockers.append(
            _format_agent_issue(issue_kind, detail, agent_ids)
        )
        sorted_agent_ids = tuple(sorted(agent_ids, key=_natural_key))
        issues.append(
            SimulationReadinessIssue(
                key=f"agent_prompts.{issue_kind}",
                action=_agent_issue_action(issue_kind, len(agent_ids)),
                affected_ids=sorted_agent_ids,
                detail=detail,
            )
        )
    agent_prompts_ready = not agent_issues
    if lifecycle_locked and abm_locked:
        for issue in validate_temporary_exit_configuration(
            agent_descriptors, lifecycle_payload, abm_payload,
        ):
            blockers.append(issue.message)
            issues.append(SimulationReadinessIssue(
                key=f"temporary_exit.{issue.code}",
                action=issue.message,
                affected_ids=(issue.agent_id,),
                detail=issue.message,
            ))
            agent_prompts_ready = False

    if not lifecycle_locked:
        blockers.append("Lifecycle Configuration is not locked.")
        issues.append(
            SimulationReadinessIssue(
                key="lifecycle",
                action="Lock Lifecycle Configuration.",
            )
        )
    if not exposure_locked:
        blockers.append("Exposure Design is not locked.")
        issues.append(
            SimulationReadinessIssue(
                key="exposure",
                action="Lock Exposure Design.",
            )
        )
        exposure_ready = False
    elif exposure_error:
        blockers.append(
            f"Exposure Design is invalid: {_clean_reason(exposure_error)}."
        )
        issues.append(
            SimulationReadinessIssue(
                key="exposure.invalid",
                action="Review and relock Exposure Design.",
            )
        )
        exposure_ready = False
    else:
        exposure_ready = True
    if not llm_locked:
        blockers.append("LLM Configuration is not fully locked.")
        issues.append(
            SimulationReadinessIssue(
                key="llm",
                action="Complete and lock LLM Configuration.",
            )
        )
    if not sim_loop_locked:
        blockers.append("Simulation Loop is not locked.")
        issues.append(
            SimulationReadinessIssue(
                key="sim_loop",
                action="Lock the Simulation Loop.",
            )
        )

    lock_state = {
        "network": bool(network_locked),
        "abm": bool(abm_locked),
        "agent_prompts": agent_prompts_ready,
        "lifecycle": bool(lifecycle_locked),
        "exposure": exposure_ready,
        "llm": bool(llm_locked),
        "sim_loop": bool(sim_loop_locked),
    }
    return SimulationRunReadinessReport(
        lock_state=lock_state,
        blockers=tuple(blockers),
        issues=tuple(issues),
    )


def build_simulation_run_readiness_view(
    report: SimulationRunReadinessReport,
    *,
    max_actions: int = 3,
) -> SimulationRunReadinessView:
    """Build compact primary readiness copy without losing complete details."""

    if max_actions < 1:
        raise ValueError("max_actions must be at least 1")
    if report.ready:
        return SimulationRunReadinessView(
            headline="Ready to run",
            actions=(),
            remaining_action_count=0,
            details=(),
        )

    if report.issues:
        actions = tuple(issue.action for issue in report.issues)
        details = tuple(_readiness_detail(issue) for issue in report.issues)
    else:
        # Preserve a compact view for older callers that construct reports directly.
        actions = tuple(report.blockers)
        details = tuple(report.blockers)
    item_word = "item" if len(actions) == 1 else "items"
    return SimulationRunReadinessView(
        headline=f"Needs attention · {len(actions)} setup {item_word} remain",
        actions=actions[:max_actions],
        remaining_action_count=max(0, len(actions) - max_actions),
        details=details,
    )


def format_simulation_run_readiness_warning(
    report: SimulationRunReadinessReport,
) -> str:
    """Render a readiness report as the warning Markdown shown by Streamlit."""

    if report.ready:
        return ""
    return (
        "**Simulation is not ready.**\n\n"
        + "\n".join(f"- {blocker}" for blocker in report.blockers)
    )


__all__ = [
    "SimulationReadinessIssue",
    "SimulationRunReadinessReport",
    "SimulationRunReadinessView",
    "build_simulation_run_readiness",
    "build_simulation_run_readiness_view",
    "format_simulation_run_readiness_warning",
]
