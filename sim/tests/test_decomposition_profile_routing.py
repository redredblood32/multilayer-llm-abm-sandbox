"""Exercise the Decomposition → retrieval → Responder boundary on one household."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from simulation_engine.sub_agents.agent_decomposition import Agent_decomposition
from simulation_engine.sub_agents.agent_responder import Agent_responder
from simulation_engine.sub_agents.decomposition_v2 import VERSION
from simulation_engine.sub_agents.pathway_retrieval import PathwayRetriever, PathwayRetrievalRegistry


TRANSPORT = "planned transport for evacuating"
KIT = "emergency kit"
CARS = "number of vehicles"
EXPERIENCE = "prior flood experience"
TRANSPORT_QUERY = "How can access to transport influence departure timing?"
INDIRECT_QUERY = "How can resources affect readiness to leave?"
PROFILE = {KIT: "No", CARS: 0, TRANSPORT: "Lift arranged", EXPERIENCE: None}
PATHWAY = {
    "kind": "edge", "source_var": "road access", "target_var": "departure timing",
    "reasoning": "When floodwater is rising and the road is open, leaving early can preserve access.",
}
SURROUNDINGS = [{
    "surrounding_id": "SURR1", "source": "ABM", "path": "ABM.current_subgrid[1]",
    "value": {"road_open": True, "floodwater": "rising"},
    "prompt_text": "[SURR1] Floodwater is rising and the road is currently open.",
}]


class Encoder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4))


def make_workers(instruction, labels, decomposition_llm, responder_llm, version=VERSION):
    task = {
        "task_id": "T1", "authored_item_id": "A1", "kind": "question", "title": "Flood preparation",
        "instruction": instruction, "outcome_contract": {"mode": "catalogue", "options": [
            {"key": key, "label": label} for key, label in labels]},
    }
    variables = {"agent_id": "household", "run_identity": "routing-check", "current_task": task,
                 "profile": PROFILE, "pathway_package": [PATHWAY], "surroundings": SURROUNDINGS,
                 "decomposition_query_limit": 3}
    retriever = PathwayRetriever(PathwayRetrievalRegistry(encoder_factory=lambda _: Encoder()))
    retriever.retrieve = Mock(wraps=retriever.retrieve)
    router = Agent_decomposition(variables, llm=decomposition_llm, retriever=retriever,
                                 decomposition_contract_version=version, retry_count=1)
    package = router.decompose_and_retrieve()
    responder = Agent_responder({
        "agent_id": variables["agent_id"], "current_task": task, "surroundings": SURROUNDINGS,
        "responder_instructions": "Answer the current question in the first person.",
        "grounding_package": package,
    }, llm=responder_llm, retry_count=1)
    return router, package, responder


@pytest.mark.parametrize("version", [VERSION, None])
@pytest.mark.parametrize("case", ["behaviour", "transport", "kit", "count", "compound"])
def test_profile_routing_at_both_llm_boundaries(version, case):
    # Selecting the same field can mean either a search query or a citable fact.
    questions = {
        "behaviour": "Would you evacuate early?",
        "transport": "What transport have you arranged?",
        "kit": "Do you have an emergency kit?",
        "count": "How many vehicles do you have?",
        "compound": "Would you evacuate early, and what transport have you arranged?",
    }
    direct = {"transport": (TRANSPORT, "V3"), "compound": (TRANSPORT, "V3"),
              "kit": (KIT, "V1"), "count": (CARS, "V2")}.get(case)
    contextual = [(TRANSPORT, TRANSPORT_QUERY)] if case == "behaviour" else []
    indirect = []
    if case == "compound":
        contextual = [(CARS, TRANSPORT_QUERY)]
        indirect = [(KIT, INDIRECT_QUERY)]
    tier1 = [{"domain": d, "role": "context", "queries": [q]} for d, q in contextual]
    if direct:
        tier1.append({"domain": direct[0], "role": "direct_candidate", "queries": []})
    tier2 = [{"domain": d, "queries": [q]} for d, q in indirect]
    fields = [{"domain": item["domain"], "role": item.get("role", "context")} for item in tier1 + tier2]
    queries = [{"domains": [d], "question": q} for d, q in contextual + indirect]
    body = {"tier_1": tier1, "tier_2": tier2} if version else {"profile_fields": fields, "queries": queries}
    decomposition_llm = Mock(spec=[], return_value={"decomposition": body})

    if case in {"behaviour", "compound"}:
        labels = [("EARLY", "Leave early"), ("WAIT", "Wait")]
        story = "I would leave while the road is still open."
        audit = [("SURR1", "framing", "The road is open while water is rising."),
                 ("P1", "decision", "Leaving early preserves access under those conditions.")]
        if direct:
            story += " I have a lift arranged."
            audit.insert(1, ("V3", "narrowing", "The arranged lift supplies the requested transport detail."))
    else:
        value = PROFILE[direct[0]]
        labels = [("ANSWER", str(value)), ("UNKNOWN", "Unknown")]
        story = str(value) + "."
        audit = [(direct[1], "decision", "The recorded value directly answers the question.")]
    responder_llm = Mock(spec=[], return_value={
        "outcome": {"key": labels[0][0], "label": labels[0][1]}, "story": story,
        "evidence_chain": [alias for alias, _, _ in audit],
        "reasoning_steps": [{"evidence_id": alias, "stage": stage, "contribution": text}
                            for alias, stage, text in audit],
    })
    router, package, responder = make_workers(questions[case], labels, decomposition_llm, responder_llm, version)
    answer = responder.generate_response()

    decomposition_llm.assert_called_once()
    rendered = decomposition_llm.call_args.args[0]
    assert "only if its stored value directly answers" in rendered["system_message"] + rendered["prompt"]
    assert "when the field could contain the requested datum" not in rendered["system_message"]
    assert "Use no more than 3 distinct retrieval queries" in rendered["system_message"]
    assert package["decomposition"]["profile_fields"] == fields
    router.retriever.retrieve.assert_called_once()
    received = router.retriever.retrieve.call_args.kwargs
    assert received["allow_full_pathspace_fallback"] is False
    expected = [((d,), q) for d, q in contextual + indirect]
    assert [(q.domains, q.question) for q in received["queries"]] == (
        expected or ([((), questions[case])] if version else []))

    responder_llm.assert_called_once()
    rendered = responder_llm.call_args.args[0]
    prompt = rendered["prompt"]
    assert "Use no more than 3 distinct retrieval queries" not in prompt + rendered["system_message"]
    assert "Use whichever are supplied and relevant to the task" in prompt
    context = json.loads(prompt.split("CURRENT RESPONDER CONTEXT\n\n")[1])
    facts = package["evidence"]["profile_facts"]
    if direct:
        domain, alias = direct
        assert [(f["domain"], f["fact_id"], f["value"]) for f in facts] == [(domain, alias, PROFILE[domain])]
        assert [f["fact_id"] for f in context["profile_facts"]] == [alias]
        assert json.dumps(PROFILE[domain]) in context["profile_facts"][0]["llm_input"]
    else:
        assert facts == context["profile_facts"] == []
        assert "Lift arranged" not in prompt
    if case in {"behaviour", "compound"}:
        assert [p["pid"] for p in context["pathways"]] == [1]
    assert answer["story"] == story
    assert answer["evidence_chain"] == [alias for alias, _, _ in audit]
