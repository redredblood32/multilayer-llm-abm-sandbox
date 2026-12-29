"""Survey v2 prompts, frozen routing, and compatibility with pre-v2 checkpoints."""
import copy
import json
from types import SimpleNamespace

import pytest

from pre_simulation.pathway_builder.survey import legacy_prompts as prompts
from pre_simulation.pathway_builder.survey.legacy_questions import ingest_survey, plan_survey
from pre_simulation.pathway_builder.agents import chat_agent as chat
from pre_simulation.pathway_builder.agents.decomposition_agent import DecompositionAgent
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
from test_pathway_survey import question, answer, setup_run, Harness


def context(**extra):
    return {"prompt_contract_version": prompts.PROMPT_CONTRACT_VERSION,
            "agent_id": "respondent-7", "instructions": "Assume the hypothetical budget lasts one year.", **extra}


class Client:
    def __init__(self, responses, mode="prompt_json"):
        self.responses = iter(responses)
        self.calls = []
        self.structured_output_mode = mode

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return next(self.responses)


def test_planner_gets_separate_instructions_and_no_profile():
    source = ingest_survey("One distinctive survey instruction.", filename="survey.txt", content=b"Which option suits you?")
    source["prompt_contract_version"] = prompts.PROMPT_CONTRACT_VERSION
    client = Client(["{}", json.dumps({"questions": [question()]})])
    plan = plan_survey(source, client)
    assert len(client.calls) == 2
    for prompt, kwargs in client.calls:
        assert prompt.count(source["instructions"]) == 1
        assert kwargs["system_message"] == prompts.PLANNER_SYSTEM
        assert "respondent_profile" not in prompt
    assert plan["instructions"] == source["instructions"]
    assert source["instructions"] not in plan["plan"]["tasks"][0]["instruction"]


def test_deterministic_plan_preserves_scope_without_repeating_question():
    source = ingest_survey("Section A: Work\n1. Consider a new job in another city.\na. Would you relocate?\nb. What would matter?")
    source["prompt_contract_version"] = prompts.PROMPT_CONTRACT_VERSION
    plan = plan_survey(source, None)
    assert plan["plan"]["attempts"] == 0
    assert "Consider a new job" in plan["question_contexts"]["1a"]
    assert "Would you relocate?" not in plan["question_contexts"]["1a"]
    assert plan["plan"]["tasks"][0]["instruction"].count("Would you relocate?") == 1
    assert "What would matter?" not in plan["plan"]["tasks"][0]["instruction"]


@pytest.mark.parametrize("mode", ["prompt_json", "json_object", "forced_tool"])
def test_responder_has_one_contract_and_one_question_with_correction(mode):
    q = question()
    client = Client(["{}", json.dumps(answer(q))], mode)
    result = chat.chat_agent_detailed([], "LEGACY TASK MUST NOT LEAK", [], [], client,
                                     survey_question=q, survey_context=context())
    assert result.valid and len(client.calls) == 2
    for prompt, kwargs in client.calls:
        assert kwargs["system_message"] == prompts.RESPONDER_SYSTEM
        assert prompt.count(q["question"]) == 1
        assert prompt.count(context()["instructions"]) == 1
        assert "LEGACY TASK" not in prompt and "supersedes" not in prompt
        assert "submit_pathway_chat" not in prompt
        assert "Micro-example" not in prompt
        if mode == "forced_tool":
            assert '"properties"' not in prompt
            assert kwargs["request_kwargs"]["tools"][0]["function"]["name"] == "submit_survey_answer"
        else:
            assert prompt.count("Required JSON schema:") == 1
    assert "immediate predecessor" in client.calls[0][1]["system_message"]


def test_question_value_mapping_reaches_decomposition_without_changing_schema():
    output = {"profile_fields": [{"domain": "income", "role": "context"}],
              "queries": [{"domains": ["income"], "question": "How do resource constraints interact with opportunity seeking?"}]}
    client = Client([json.dumps(output)])
    result = DecompositionAgent(client, None).decompose(
        task="unused legacy wrapper", profile_domains=["income", "interest"],
        profile_values={"income": "limited", "interest": "music", "other_agent_secret": "excluded"},
        survey_context=context(), survey_question=question(), survey_memory={})
    prompt, kwargs = client.calls[0]
    assert '"income": "limited"' in prompt and '"interest": "music"' in prompt
    assert "other_agent_secret" not in prompt
    assert prompt.count(context()["instructions"]) == 1
    assert kwargs["system_message"] == prompts.DECOMPOSITION_SYSTEM
    assert "Keep alternatives open" in kwargs["system_message"]
    assert result.queries[0].question == output["queries"][0]["question"]


def test_memory_deduplicates_records_without_losing_nonreferencable_turns():
    prior = [{"interaction_id": "q1", "question_text": "Old question", "response_text": "Old answer",
              "interaction_points": ["Reusable claim"]}]
    history = [{"interaction_id": "q1", "role": "user", "content": "Old question"},
               {"interaction_id": "q1", "role": "assistant", "content": "Old answer"},
               {"interaction_id": "q2", "role": "assistant", "content": "Answer with no reusable points"}]
    before = copy.deepcopy(prior)
    payload = prompts.memory_payload(history, prior, {})
    encoded = json.dumps(payload)
    assert encoded.count("Old question") == encoded.count("Old answer") == 1
    assert "Answer with no reusable points" in encoded
    assert prior == before


def test_summary_scopes_instructions_and_preserves_recursive_attribution():
    summary = {"facts": ["Q1 hypothetical: an attributed report, not personal income."]}
    records = [{"interaction_id": "q2", "question_text": "Q2 scenario", "response_text": "Conditional answer"}]
    prompt = prompts.summary_prompt(summary, records, context(), chat.MEMORY_OUTPUT_TOOL, False)
    assert prompt.count(context()["instructions"]) == 1
    assert "survey_instructions_read_only" in prompt
    assert "not personal income" in prompt and "Conditional answer" in prompt
    assert "when summarizing an earlier summary" in prompts.SUMMARY_SYSTEM


@pytest.mark.parametrize("failure", [False, True])
def test_actual_compaction_routes_survey_context_and_retains_fallback(monkeypatch, failure):
    monkeypatch.setattr(chat, "count_chat_memory_tokens", lambda value, model_name="": len(str(value)))
    records = [{"interaction_id": "q1", "question_text": "Q1 hypothetical case",
                "response_text": "long answer " * 100, "interaction_points": ["Exact conditional claim"]}]
    response = {"operational_summary": {field: [] for field in chat.CHAT_MEMORY_SUMMARY_FIELDS},
                "retained_interactions": []}
    response["operational_summary"]["important_facts_and_preferences"] = ["Q1 concerns a hypothetical case, not an actual event."]
    client = Client(["bad JSON" if failure else json.dumps(response)])
    result = chat.prepare_chat_memory([], records, {}, True, client, "test", token_limit=500,
                                     recent_tail_tokens=100, survey_context=context())
    assert client.calls[0][1]["system_message"] == prompts.SUMMARY_SYSTEM
    assert context()["instructions"] in client.calls[0][0]
    assert result["compaction_failed"] is failure
    assert result["compacted"] is not failure
    assert records[0]["response_text"] == "long answer " * 100


@pytest.mark.parametrize("legacy", [False, True])
def test_runtime_freezes_prompt_version_and_resumes_without_replanning(tmp_path, monkeypatch, legacy):
    _, _, store, payload, _ = setup_run(tmp_path, monkeypatch, n=1, concurrency=1)
    request = store.input()
    if legacy:
        request.pop("prompt_contract_version")
        atomic_write_json(store.directory / "input.json", request)
        from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
        state = store.state()
        state["input_fingerprint"] = json_fingerprint(request)
        atomic_write_json(store.directory / "state.json", state)
    harness = Harness(monkeypatch, store, payload)
    harness.fail = ("a0", "Q2")
    harness.run()
    assert store.agent("a0")["conversation"]["active_plan"]["current_task_index"] == 1
    shared = store.plan()
    assert shared.get("prompt_contract_version") == (None if legacy else prompts.PROMPT_CONTRACT_VERSION)
    harness.fail = None
    # Same coordinator can resume the failed checkpoint; existing API retry coverage
    # separately exercises attempt ownership and lease transitions.
    harness.run()
    assert store.state()["status"] == "completed"
    assert harness.plan_calls == 1
    assert harness.calls.count(("a0", "Q1")) == 1
    assert len(store.agent("a0")["conversation"]["interaction_nodes"]) == 3


def test_unknown_prompt_version_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        prompts.check_context(context(prompt_contract_version="future-version"))


def test_denied_authoritative_boot_check_never_declares_live_worker_dead(monkeypatch):
    import psutil
    from pre_simulation.shared.worker_runtime import process_manager
    def denied():
        raise psutil.AccessDenied()
    monkeypatch.setattr(process_manager.psutil, "boot_time", denied)
    monkeypatch.setattr(process_manager, "current_host_boot_time", lambda: 9000.0)
    monkeypatch.setattr(process_manager.psutil, "Process", lambda pid: object())
    identity = SimpleNamespace(host_boot_time=1000.0, pid=123)
    result = process_manager.worker_liveness(identity, expected_module="survey.worker", run_dir="/tmp/run")
    assert result.status == "unknown"
    assert result.reason == "AccessDenied"


def test_schema_correction_names_missing_and_unexpected_fields():
    from pre_simulation.pathway_builder.survey.answers import parse_survey_result
    with pytest.raises(chat.ChatValidationError) as error:
        parse_survey_result('{"reasoning": "wrong envelope"}', question(), set(), {}, set())
    assert "Missing fields:" in str(error.value)
    assert "question_id" in str(error.value)
    assert "unexpected fields: ['reasoning']" in str(error.value)


def test_missing_pid_still_proves_death_when_boot_inspection_is_denied(monkeypatch):
    import psutil
    from pre_simulation.shared.worker_runtime import process_manager
    def denied():
        raise psutil.AccessDenied()
    def missing(pid):
        raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(process_manager.psutil, "boot_time", denied)
    monkeypatch.setattr(process_manager.psutil, "Process", missing)
    result = process_manager.worker_liveness(SimpleNamespace(host_boot_time=1000.0, pid=123),
                                             expected_module="survey.worker", run_dir="/tmp/run")
    assert result.status == "dead" and result.reason == "process_missing"


def test_pathway_prompt_uses_citable_aliases_instead_of_storage_offsets():
    from pre_simulation.pathway_builder.survey.answers import survey_output_tool
    q = question()
    prompt = prompts.responder_prompt(q, context(), {}, [],
        [{"pid": 7, "mechanism": "Balances stability and growth", "source_item_index": 3, "mechanism_index": 1}],
        survey_output_tool(q), True)
    payload = json.JSONDecoder().raw_decode(prompt)[0]
    assert payload["pathways"] == [{"evidence_id": "P7", "mechanism": "Balances stability and growth"}]
