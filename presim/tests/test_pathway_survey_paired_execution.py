"""Model inputs, evidence ownership and recovery through the paired survey worker."""
import json

from test_pathway_survey_native import Fixture, QUESTIONS
from pre_simulation.pathway_builder.survey import api
from pre_simulation.pathway_builder.survey.harness import memory
from pre_simulation.pathway_builder.survey.resume import read_preparation_manifest


AGENT = "owner0"
PROFILE_ONLY = "owner0::profile_only"


def profile(agent_id):
    return {
        "profile": {"constraint": f"private-{agent_id}", "agent_id": agent_id, "time": "limited"},
        "variable_names": ["constraint", "agent_id", "time"],
        "pathways": [{"kind": "pathway", "variables": ["constraint"], "reasonings": ["Cost limits my choices."]}],
    }


def observe(fixture):
    calls = []
    dependencies = fixture.dependencies

    def forbidden(*args, **kwargs):
        raise AssertionError("Profile-only respondent attempted decomposition or retrieval")

    class Observer:
        def __init__(self, agent_id, role, generate):
            self.agent_id, self.role, self.generate_response = agent_id, role, generate

        def generate(self, text, **kwargs):
            payload = json.JSONDecoder().raw_decode(text)[0]
            role = "memory_summary" if "historical_answers" in payload else self.role
            calls.append((self.agent_id, role, text, kwargs["system_message"]))
            return self.generate_response(text, **kwargs)

    def factory(agent_id, callback):
        deps = dependencies(agent_id, callback)
        decompose = deps.decomposition_client.generate
        if agent_id == PROFILE_ONLY:
            decompose = deps.retrieve = forbidden
        deps.chat_client = Observer(agent_id, "responder", deps.chat_client.generate)
        deps.decomposition_client = Observer(agent_id, "decomposition", decompose)
        deps.memory_token_limit = 170
        return deps

    fixture.dependencies = factory
    return calls


def test_paired_worker_evidence_prompts_and_model_identity(tmp_path, monkeypatch):
    # Deterministic token accounting using the production offline fallback. An
    # older row exceeds this budget, so we actually exercise the summary client.
    monkeypatch.setattr(memory, "encoding", lambda model: None)
    monkeypatch.setattr(memory, "RECENT_TAIL", 1)

    def run(mode):
        fixture = Fixture(tmp_path / mode, monkeypatch, count=1, concurrency=2,
                          respondent_design=mode, load_profile=profile)
        calls = observe(fixture)
        fixture.approve()
        fixture.run()
        assert fixture.store.state()["status"] == "completed", [
            fixture.store.agent(s["agent_id"])["error"] for s in fixture.store.input()["agents"]]
        return fixture, calls

    paired, calls = run("paired")
    standalone, standalone_calls = run("pathway")
    assert [call for call in calls if call[0] == AGENT] == standalone_calls
    assert paired.store.input()["responder_policy"] == standalone.store.input()["responder_policy"]
    assert read_preparation_manifest(paired.store, PROFILE_ONLY) is None

    prompts = {}
    for aid, role, text, system in calls:
        payload = json.JSONDecoder().raw_decode(text)[0]
        assert payload["agent_id"] == AGENT
        assert "profile_only" not in text and "profile_only" not in system
        if role == "responder":
            prompts[aid, payload["current_question"]["question_id"]] = system
            if aid == PROFILE_ONLY:
                assert "pathways" not in payload
                assert payload["profile_facts"] == [
                    {"id": "V1", "field": "constraint", "value": "private-owner0", "role": "context"},
                    {"id": "V3", "field": "time", "value": "limited", "role": "context"}]

    assert {role for aid, role, *_ in calls if aid == PROFILE_ONLY} == {"responder", "memory_summary"}
    assert {role for aid, role, *_ in calls if aid == AGENT} == {"responder", "decomposition", "memory_summary"}
    for question in QUESTIONS:
        qid = question["question_id"]
        assert prompts[AGENT, qid] == prompts[PROFILE_ONLY, qid]
        unit = paired.store.answer(PROFILE_ONLY, qid)
        catalogue = unit["catalogue"]
        assert all(item["owner"]["agent_id"] == PROFILE_ONLY for item in catalogue.values())
        assert {eid for eid, item in catalogue.items() if item["family"] == "V"} == {"V1", "V3"}
        assert {item["family"] for item in catalogue.values()} <= {"V", "L"}
        assert unit["retrieval_diagnostics"]["retrieved_pathways"] == []
    assert "L1" in paired.store.answer(PROFILE_ONLY, "follow")["catalogue"]


def test_retry_just_the_failed_profile_only_respondent(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch, count=1, respondent_design="paired")
    fixture.approve()
    fixture.fail = (PROFILE_ONLY, "follow")
    fixture.run()
    assert fixture.store.state()["status"] == "failed"
    partner = fixture.store.checkpoint(AGENT)
    failed = fixture.store.checkpoint(PROFILE_ONLY)
    assert partner["status"] == "completed"
    assert failed["failed_question_id"] == "follow"
    first_answer = fixture.store.answer(PROFILE_ONLY, "start")
    api.retry_survey_agent(fixture.projects, fixture.pid, fixture.sid, fixture.store.state()["attempt_id"],
                           PROFILE_ONLY, failed["revision"])
    fixture.fail = None
    fixture.calls.clear()
    fixture.run()
    assert fixture.store.state()["status"] == "completed"
    assert fixture.calls == [(PROFILE_ONLY, "follow"), (PROFILE_ONLY, "explain")]
    assert fixture.store.checkpoint(AGENT)["revision"] == partner["revision"]
    assert fixture.store.answer(PROFILE_ONLY, "start") == first_answer


def test_cancel_and_resume_the_pair(tmp_path, monkeypatch):
    fixture = Fixture(tmp_path, monkeypatch, count=1, concurrency=1, respondent_design="paired")
    fixture.approve()
    fixture.cancel = True
    fixture.run()
    assert fixture.store.state()["status"] == "cancelled"
    assert fixture.store.agent(AGENT)["next_question_index"] == 0
    api.retry_survey(fixture.projects, fixture.pid, fixture.sid, fixture.store.state()["attempt_id"])
    fixture.cancel = False
    fixture.run()
    assert fixture.store.state()["status"] == "completed"
    for aid in (AGENT, PROFILE_ONLY):
        assert [unit["question"]["question_id"] for unit in fixture.store.agent(aid)["answers"]] == [
            q["question_id"] for q in QUESTIONS]
