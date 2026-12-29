from __future__ import annotations

import pytest

from simulation_engine.interface_designs.run_readiness import (
    build_simulation_run_readiness,
    build_simulation_run_readiness_view,
    format_simulation_run_readiness_warning,
)
from simulation_engine.sub_agents.agent_prompt_design import (
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
)


def _prompt(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
        "task_planner_instructions": "Select the applicable work.",
        "responder_instructions": "Respond consistently with the profile.",
        "authored_task": "Review the current scenario and choose an action.",
        "authored_items": [
            {
                "item_id": "A1",
                "kind": "task",
                "text": "Review the current scenario and choose an action.",
                "authored_subitem_ordinal": 1,
                "outcome_contract": {
                    "mode": "open_response",
                    "options": [
                        {"key": "OPEN_RESPONSE", "label": "Open response"}
                    ],
                },
            }
        ],
    }
    value.update(overrides)
    return value


def _agent(agent_id: str = "agent-0", **overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "id": agent_id,
        "profile": {"age": 30},
        "pathways": None,
        "agent_prompt_design": _prompt(),
    }
    value.update(overrides)
    return value


def _report(
    *,
    agent_descriptors: dict[str, object] | None = None,
    **overrides: object,
):
    values: dict[str, object] = {
        "network_locked": True,
        "abm_locked": True,
        "agent_descriptors": (
            {"agent-0": _agent()} if agent_descriptors is None
            else agent_descriptors
        ),
        "lifecycle_locked": True,
        "exposure_locked": True,
        "exposure_error": None,
        "llm_locked": True,
        "sim_loop_locked": True,
    }
    values.update(overrides)
    return build_simulation_run_readiness(**values)


def test_fully_ready_report_preserves_lock_state_schema() -> None:
    report = _report()

    assert report.ready is True
    assert report.blockers == ()
    assert report.lock_state == {
        "network": True,
        "abm": True,
        "agent_prompts": True,
        "lifecycle": True,
        "exposure": True,
        "llm": True,
        "sim_loop": True,
    }
    assert format_simulation_run_readiness_warning(report) == ""


@pytest.mark.parametrize(
    ("override", "lock_key", "message"),
    [
        (
            {"network_locked": False},
            "network",
            "Network Design is not locked.",
        ),
        (
            {"abm_locked": False},
            "abm",
            "ABM Design is not locked.",
        ),
        (
            {"lifecycle_locked": False},
            "lifecycle",
            "Lifecycle Configuration is not locked.",
        ),
        (
            {"exposure_locked": False},
            "exposure",
            "Exposure Design is not locked.",
        ),
        (
            {"llm_locked": False},
            "llm",
            "LLM Configuration is not fully locked.",
        ),
        (
            {"sim_loop_locked": False},
            "sim_loop",
            "Simulation Loop is not locked.",
        ),
    ],
)
def test_each_stage_lock_has_an_exact_message(
    override: dict[str, object],
    lock_key: str,
    message: str,
) -> None:
    report = _report(**override)

    assert report.ready is False
    assert report.lock_state[lock_key] is False
    assert report.blockers == (message,)


def test_missing_and_invalid_agent_grounding_retains_agent_ids() -> None:
    missing_profile = _agent("agent-2")
    missing_profile.pop("profile")
    report = _report(
        agent_descriptors={
            "agent-10": _agent("agent-10", profile=[]),
            "agent-2": missing_profile,
            "agent-3": _agent("agent-3", pathways="not-an-array"),
        }
    )

    assert report.lock_state["agent_prompts"] is False
    assert report.blockers == (
        "Agent agent-2 is missing a profile.",
        (
            "Agent agent-10 has an invalid profile: "
            "Agent profile must be a non-empty JSON object."
        ),
        (
            "Agent agent-3 has invalid pathways: "
            "Agent pathways must be a JSON array, null, or omitted."
        ),
    )


def test_optional_absent_pathways_remain_ready() -> None:
    agent = _agent()
    agent.pop("pathways")

    report = _report(agent_descriptors={"agent-0": agent})

    assert report.ready is True


def test_prompt_problems_are_human_readable_and_grouped() -> None:
    missing_prompt = _agent("agent-10")
    missing_prompt.pop("agent_prompt_design")
    incomplete_prompt = _agent(
        "agent-2",
        agent_prompt_design=_prompt(
            responder_instructions="",
            authored_task=None,
        ),
    )
    malformed_prompt = _agent(
        "agent-3",
        agent_prompt_design="not-a-dictionary",
    )
    legacy_prompt = _agent("agent-4", contract={"legacy": True})
    report = _report(
        agent_descriptors={
            "agent-10": missing_prompt,
            "agent-2": incomplete_prompt,
            "agent-3": malformed_prompt,
            "agent-4": legacy_prompt,
        }
    )

    assert report.blockers == (
        "Unsupported legacy prompt fields were found for agent agent-4: contract.",
        "Agent agent-10 is missing an Agent Prompt Design.",
        (
            "Agent agent-2 has an incomplete Agent Prompt Design. Missing: "
            "Agent Behaviour Instructions, Authored Agent Task."
        ),
        (
            "Agent agent-3 has an invalid Agent Prompt Design: "
            "agent_prompt_design must be a dictionary."
        ),
    )


def test_identical_problems_are_grouped_and_naturally_sorted() -> None:
    agents: dict[str, dict[str, object]] = {}
    for agent_id in ("agent-10", "agent-2", "agent-1"):
        agent = _agent(agent_id)
        agent.pop("agent_prompt_design")
        agents[agent_id] = agent

    report = _report(agent_descriptors=agents)

    assert report.blockers == (
        (
            "Agent Prompt Design is missing for 3 agents: "
            "agent-1, agent-2, agent-10."
        ),
    )


def test_different_validation_reasons_remain_separate_groups() -> None:
    report = _report(
        agent_descriptors={
            "agent-1": _agent("agent-1", profile=[]),
            "agent-2": _agent("agent-2", profile={"": 1}),
        }
    )

    assert len(report.blockers) == 2
    assert report.blockers[0].startswith(
        "Agent agent-1 has an invalid profile:"
    )
    assert report.blockers[1].startswith(
        "Agent agent-2 has an invalid profile:"
    )


def test_invalid_exposure_reports_the_validation_reason() -> None:
    report = _report(
        exposure_error=(
            "Exposure Design inputs changed; relock Exposure Design."
        )
    )

    assert report.lock_state["exposure"] is False
    assert report.blockers == (
        (
            "Exposure Design is invalid: Exposure Design inputs changed; "
            "relock Exposure Design."
        ),
    )


def test_current_thirty_agent_shape_produces_one_complete_group() -> None:
    agents: dict[str, dict[str, object]] = {}
    for index in range(30):
        agent_id = f"agent-{index}"
        agent = _agent(agent_id)
        agent.pop("agent_prompt_design")
        agents[agent_id] = agent

    report = _report(agent_descriptors=agents)

    expected_ids = ", ".join(f"agent-{index}" for index in range(30))
    assert report.blockers == (
        f"Agent Prompt Design is missing for 30 agents: {expected_ids}.",
    )
    warning = format_simulation_run_readiness_warning(report)
    assert warning == (
        "**Simulation is not ready.**\n\n"
        f"- Agent Prompt Design is missing for 30 agents: {expected_ids}."
    )


def test_compact_view_caps_actions_and_keeps_complete_agent_ids() -> None:
    agents: dict[str, dict[str, object]] = {}
    for index in range(30):
        agent_id = f"agent-{index}"
        agent = _agent(agent_id)
        agent.pop("agent_prompt_design")
        agents[agent_id] = agent

    report = _report(
        agent_descriptors=agents,
        network_locked=False,
        abm_locked=False,
        lifecycle_locked=False,
        exposure_locked=False,
        llm_locked=False,
        sim_loop_locked=False,
    )
    view = build_simulation_run_readiness_view(report)

    assert view.headline == "Needs attention · 7 setup items remain"
    assert len(view.actions) == 3
    assert view.remaining_action_count == 4
    assert "agent-29" not in " ".join(view.actions)
    assert "agent-29" in " ".join(view.details)
    assert report.blockers
