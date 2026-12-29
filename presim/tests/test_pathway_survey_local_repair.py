"""Shared 0.90 name repair in survey calls, and the chain-only responder contract."""
import json

import pytest

from pre_simulation.pathway_builder.survey.harness import batch_decomposition as batch
from pre_simulation.pathway_builder.survey.harness import contracts, policy, prompts, repair_policies
from pre_simulation.pathway_builder.survey.harness.calls import QuestionFailed, call
from pre_simulation.pathway_builder.survey.json_io import diagnostic_scope

DOMAINS = [
    "believes local disaster risk is low",
    "believes there will be time to prepare when disaster approaches",
    "does not know how to prepare for disasters",
    "household emergency plan",
]
QUESTIONS = [{"question_id": f"F{i}", "question": f"Question {i}?", "question_type": "single_choice",
              "options": [{"id": "A", "label": "Yes"}, {"id": "B", "label": "No"}],
              "min_selections": 1, "max_selections": 1} for i in (11, 12)]


class Client:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []
        self.last_response_package = {"finish_reason": "stop"}

    def generate(self, prompt, system_message=None, request_kwargs=None):
        self.prompts.append(prompt)
        return json.dumps(self.responses.pop(0))


class Deps:
    @staticmethod
    def should_cancel():
        return False


def batch_body(domain):
    tiers = {"tier_1": [{"domain": domain, "role": "context", "queries": ["How is risk judged?"]}], "tier_2": []}
    return {"questions": {q["question_id"]: tiers for q in QUESTIONS}}


def run_batch(client):
    events = []
    with diagnostic_scope(events.append):
        value = call(client, "prompt", "system", {},
                     lambda v: batch.normalize(v, DOMAINS, QUESTIONS), "decomposition", Deps(),
                     repair=repair_policies.batch_decomposition(DOMAINS, ["F11", "F12"]))
    return value, events


def test_misspelt_domain_is_repaired_locally_without_a_second_call():
    client = Client(batch_body("beliefs local disaster risk is low"))
    value, events = run_batch(client)
    assert len(client.prompts) == 1
    assert value["F11"]["profile_fields"] == [{"domain": "believes local disaster risk is low", "role": "context"}]
    repair = [e for e in events if e["event"] == "local_repair"]
    assert repair and repair[0]["category"] == "accepted"
    assert {c["original"] for c in repair[0]["corrections"]} == {"beliefs local disaster risk is low"}
    assert all(c["score"] >= 0.90 for c in repair[0]["corrections"])
    assert any(e.get("category") == "validated_after_repair" for e in events)


def test_near_opposite_domain_is_not_matched_and_goes_to_the_model():
    # 0.87 similar to "does not know how to prepare for disasters": below threshold.
    client = Client(batch_body("knows how to prepare for disasters"),
                    batch_body("does not know how to prepare for disasters"))
    value, events = run_batch(client)
    assert len(client.prompts) == 2 and "Correction required" in client.prompts[1]
    assert value["F12"]["profile_fields"][0]["domain"] == "does not know how to prepare for disasters"
    assert not [e for e in events if e["event"] == "local_repair"]


def test_unrepairable_domain_still_exhausts():
    client = Client(*[batch_body("has an emergency plan")] * 3)
    with pytest.raises(QuestionFailed, match="validation exhausted"):
        run_batch(client)
    assert len(client.prompts) == 3


def test_without_a_policy_call_behaves_as_before():
    client = Client(batch_body("beliefs local disaster risk is low"), batch_body(DOMAINS[0]))
    call(client, "prompt", "system", {}, lambda v: batch.normalize(v, DOMAINS, QUESTIONS),
         "decomposition", Deps())
    assert len(client.prompts) == 2


QUESTION = QUESTIONS[0]
CATALOGUE = {"V1": {}, "P1": {}, "L1": {}}


def answer(**changes):
    return {"question_id": "F11", "answer_status": "answered", "selected_option_ids": ["A"],
            "answer_text": "", "response": "Yes, I would.", "evidence_chain": ["V1", "P1", "L1"], **changes}


def test_chain_only_answer_derives_reasoning_steps():
    schema = contracts.answer_schema(QUESTION, CATALOGUE, steps=False)
    assert "reasoning_steps" not in schema["properties"]
    result = contracts.validate_answer(answer(), QUESTION, CATALOGUE, steps=False)
    assert result["reasoning_steps"] == [
        {"evidence_id": "V1", "stage": "framing", "contribution": ""},
        {"evidence_id": "P1", "stage": "narrowing", "contribution": ""},
        {"evidence_id": "L1", "stage": "decision", "contribution": ""}]
    with pytest.raises(contracts.ContractError, match="unexpected fields: reasoning_steps"):
        contracts.validate_answer(answer(reasoning_steps=[]), QUESTION, CATALOGUE, steps=False)
    with pytest.raises(contracts.ContractError, match="'O2'"):
        contracts.validate_answer(answer(evidence_chain=["V1", "O2"]), QUESTION, CATALOGUE, steps=False)


def test_step_contract_is_unchanged_by_default():
    with pytest.raises(contracts.ContractError, match="missing reasoning_steps"):
        contracts.validate_answer(answer(), QUESTION, CATALOGUE)


def test_responder_field_name_is_repaired_but_evidence_ids_are_not():
    bad = answer()
    bad["evidence_chian"] = bad.pop("evidence_chain")
    client = Client(bad)
    with diagnostic_scope(lambda event: None):
        value = call(client, "prompt", "system", {},
                     lambda v: contracts.validate_answer(v, QUESTION, CATALOGUE, steps=False),
                     "responder", Deps(), repair=repair_policies.answer(steps=False))
    assert value["evidence_chain"] == ["V1", "P1", "L1"] and len(client.prompts) == 1
    client = Client(answer(evidence_chain=["V1", "P11"]), answer())
    call(client, "prompt", "system", {},
         lambda v: contracts.validate_answer(v, QUESTION, CATALOGUE, steps=False),
         "responder", Deps(), repair=repair_policies.answer(steps=False))
    assert len(client.prompts) == 2


@pytest.mark.parametrize("boundary", [False, True])
def test_chain_only_policy_versions(boundary):
    frozen = policy.freeze_responder(boundary=boundary, steps=False)
    assert frozen["version"] == ("pathway_survey_responder.v5" if boundary else "pathway_survey_responder.v4")
    policy.validate_responder(frozen)
    assert policy.requests_steps(frozen) is False
    assert policy.requests_steps(policy.freeze_responder(boundary=boundary)) is True
    assert policy.requests_steps(None) is True
    for item in frozen["prompts"].values():
        assert "reasoning_steps" not in item["text"]
        assert "never put option IDs in evidence_chain" in item["text"]
    # A step-asking bundle cannot be relabelled as chain-only, or the reverse.
    stepped = policy.freeze_responder(boundary=boundary)
    with pytest.raises(ValueError):
        policy.validate_responder({**stepped, "version": frozen["version"]})
    with pytest.raises(ValueError):
        policy.validate_responder({**frozen, "version": stepped["version"]})


def test_chain_only_text_rejects_drift():
    with pytest.raises(ValueError, match="drifted"):
        prompts.chain_only_text(prompts.RESPONDER.replace("If none contributes, both audit arrays are empty.", ""))
