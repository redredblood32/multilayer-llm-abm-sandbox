"""Section 2 joins authored permission to the Tool Planner's current story."""

from copy import deepcopy
import json

import pytest

from simulation_engine.sub_agents.agent_main import Agent
from simulation_engine.sub_agents.agent_prompt_design import (
    AgentPromptDesignError,
    validate_agent_prompt_design,
)
from simulation_engine.sub_agents.agent_tool_planner import Agent_tool_planner
from simulation_engine.sub_agents.agent_tool_planner_contract import contract
from simulation_engine.interface_designs.run_readiness import _collect_agent_issues
from simulation_engine.interface_designs import element_settings_card_editor as cards
from tests.test_agent_reflection_envelope_v2 import _agent, _roles
from tests.test_tool_planner_sharing import variables_for


def _policy(*, share_key="YES"):
    return {
        "schema_version": "tool_planner_sharing_policy.v1",
        "items": [
            {"authored_item_id": "A1", "permitted_answer_keys": [], "related_authored_item_id": None},
            {"authored_item_id": "A2", "permitted_answer_keys": [share_key], "related_authored_item_id": "A1"},
        ],
    }


def test_policy_requires_every_item_and_existing_answer_keys():
    design = deepcopy(_agent(2).agent_prompt_design)
    design["sharing_policy"] = _policy()
    assert validate_agent_prompt_design(design)["sharing_policy"] == _policy()
    design["sharing_policy"]["items"].pop()
    with pytest.raises(AgentPromptDesignError, match="missing A2"):
        validate_agent_prompt_design(design)
    design["sharing_policy"] = _policy(share_key="UNKNOWN")
    with pytest.raises(AgentPromptDesignError, match="permitted_answer_keys"):
        validate_agent_prompt_design(design)


def test_policy_survives_cluster_draft_and_readiness_reports_missing_rows():
    agent = _agent(2)
    design = deepcopy(agent.agent_prompt_design)
    design["sharing_policy"] = _policy()
    draft = {"values": design}
    state = cards._new_cluster_state(draft, False)
    restored = cards.cluster_values_from_state(state)
    assert restored["sharing_policy"] == _policy()
    agent_state = cards._new_agent_state(
        {"mobility": "limited"}, [], design, False
    )
    saved = cards.agent_candidate_from_state(
        agent_state, self_termination_access=False
    )
    assert saved["prompt_design"]["sharing_policy"] == _policy()
    assert not _collect_agent_issues({"agent-1": {
        "profile": {"mobility": "limited"}, "pathways": [],
        "agent_prompt_design": design,
    }})
    incomplete = deepcopy(design)
    incomplete["sharing_policy"]["items"].pop()
    issues = _collect_agent_issues({"agent-1": {
        "profile": {"mobility": "limited"}, "pathways": [],
        "agent_prompt_design": incomplete,
    }})
    assert any(kind == "invalid_prompt" and "missing A2" in detail
               for kind, detail in issues)


def test_real_agent_handoff_attaches_authority_without_changing_bundle():
    agent = _agent(2)
    design = deepcopy(agent.agent_prompt_design)
    design["sharing_policy"] = _policy()
    agent.configure_prompt_design(design)
    roles = _roles(2)
    captured = []
    old_planner = roles["tool_planner"]

    def tool_planner(payload):
        captured.append(payload)
        return old_planner(payload)

    roles["tool_planner"] = tool_planner
    agent.configure_agentic_runtime(run_id="section2-handoff", llm_roles=roles)
    result = agent.dock_and_send()
    assert result["tools_total"] == 0
    assert len(captured) == 1
    prompt = captured[0]["prompt"]
    context = json.loads(prompt.split("CURRENT TOOL-PLANNING CONTEXT\n\n", 1)[1].split("\n\nOUTPUT RULES", 1)[0])
    rows = context["response_bundle"]["tasks"]
    assert rows[0]["sharing_context"]["sharing_permitted_by_answer"] is False
    share = rows[1]["sharing_context"]
    assert share["authored_item_id"] == "A2"
    assert share["authored_question"] == "Make decision 2."
    assert share["selected_answer"] == {"key": "YES", "label": "Yes"}
    assert share["sharing_permitted_by_answer"] is True
    assert share["related_decision"]["task_id"] == "T1"
    assert rows[1]["responder"]["story"] == "I choose yes for decision 2."
    assert "sharing_context" not in result["generation_pipeline"]["response_bundle"]["tasks"][1]
    assert "STUDY-AUTHORED SHARING POLICY" in prompt
    assert "explicit, current intention to share" not in prompt


def test_open_response_permission_depends_on_authored_item():
    design = deepcopy(_agent(2).agent_prompt_design)
    for item, text in zip(design["authored_items"], ["Write a warning to your neighbour", "Explain your choice"]):
        item["text"] = text
        item["outcome_contract"] = {"mode": "open_response", "options": [{"key": "OPEN_RESPONSE", "label": "Open response"}]}
    design["sharing_policy"] = {
        "schema_version": "tool_planner_sharing_policy.v1",
        "items": [
            {"authored_item_id": "A1", "permitted_answer_keys": ["OPEN_RESPONSE"], "related_authored_item_id": None},
            {"authored_item_id": "A2", "permitted_answer_keys": [], "related_authored_item_id": None},
        ],
    }
    assert validate_agent_prompt_design(design)["sharing_policy"]["items"][0]["permitted_answer_keys"] == ["OPEN_RESPONSE"]


def test_pairing_uses_authored_ids_when_tasks_reorder_or_pair_is_missing():
    authored = deepcopy(_agent(2).agent_prompt_design["authored_items"])
    frozen = {"sharing_policy": _policy(), "authored_items": authored}
    tasks = [
        {"task_id": "T1", "answer_slot_basis": {"authored_item_id": "A2"},
         "status": "completed", "answer": {"key": "YES", "label": "Yes"}},
        {"task_id": "T2", "answer_slot_basis": {"authored_item_id": "A1"},
         "status": "completed", "answer": {"key": "NO", "label": "No"}},
    ]
    rows = Agent._tool_planner_sharing_context(frozen, tasks)["tasks"]
    assert rows[0]["related_decision"]["task_id"] == "T2"
    assert rows[0]["sharing_permitted_by_answer"] is True
    missing = Agent._tool_planner_sharing_context(frozen, tasks[:1])["tasks"][0]
    assert missing["related_decision"]["task_id"] is None
    assert missing["related_decision"]["content_available"] is False
    failed = Agent._tool_planner_sharing_context(frozen, [dict(tasks[0], status="failed", answer=None)])
    assert failed["tasks"][0]["sharing_permitted_by_answer"] is False


def test_global_sharing_off_keeps_independent_lifecycle_instructions():
    prompt = contract(sharing_policy_enabled=True, allow_sharing=False,
                      temporary_exit_enabled=True, self_termination_enabled=False)["prompt"]
    assert "Do not plan outgoing communication" in prompt
    assert "Permanent termination takes precedence" in prompt
    assert "append one canonical\nexit task last" in prompt


def test_legacy_tool_planner_request_remains_unchanged_and_policy_is_prompt_only():
    variables = variables_for()
    legacy = Agent_tool_planner(variables)
    assert "sharing_context" not in legacy._prompt_context()["response_bundle"]["tasks"][0]
    assert "STUDY-AUTHORED SHARING POLICY" not in legacy.read_contract()[0]
    variables["sharing_context"] = {"schema_version": "tool_planner_sharing_policy.v1", "tasks": [{
        "task_id": "T1", "authored_item_id": "A1", "authored_question": "Explain your choice",
        "selected_answer": {"key": "NO", "label": "No"},
        "sharing_permitted_by_answer": False, "related_decision": None,
    }]}
    opted = Agent_tool_planner(variables)
    assert opted._prompt_context()["response_bundle"]["tasks"][0]["sharing_context"]["sharing_permitted_by_answer"] is False
    assert set(opted.response_bundle["tasks"][0]) == set(legacy.response_bundle["tasks"][0])
