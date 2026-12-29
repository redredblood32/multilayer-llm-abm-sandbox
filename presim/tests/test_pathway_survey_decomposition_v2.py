"""Cross-application contract parity and production survey integration."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))

from pre_simulation.pathway_builder.survey.harness import decomposition_v2 as survey
from simulation_engine.sub_agents import decomposition_v2 as simulation
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAG, ChatRAGRegistry, ChatRAGSettings, RetrievalQuery
from simulation_engine.sub_agents.pathway_retrieval import (
    PathwayRetriever, PathwayRetrievalRegistry, PathwayRetrievalSettings,
    RetrievalQuery as SimQuery,
)
from pre_simulation.shared.json_repair import repair_json_object
from simulation_engine.shared.json_repair import repair_json_object_strict
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint
from pre_simulation.pathway_builder.survey import api
from test_pathway_survey_native import Fixture, asks_steps


def test_independent_contract_copies_cannot_drift():
    assert Path(survey.__file__).read_bytes() == Path(simulation.__file__).read_bytes()
    assert "maxItems" not in json.dumps(survey.schema(["a"]))


@pytest.mark.parametrize("module,envelope", [(survey, False), (simulation, True)])
def test_normalization_is_ordered_unbounded_and_does_not_leak_tiers(module, envelope):
    domains = ["a", "b"] + [f"extra{i}" for i in range(9)]
    body = {"tier_1": [
        {"domain": "a", "role": "direct_candidate", "queries": [" Same   query ", "one", "two", "three", " "]},
        {"domain": "a", "role": "context", "queries": ["four"]}],
        "tier_2": [{"domain": "b", "queries": ["same query", "five", "six"]},
                   {"domain": "a", "queries": ["seven"]}] +
                  [{"domain": d, "queries": [d]} for d in domains[2:]]}
    value = {"decomposition": body} if envelope else body
    before = copy.deepcopy(value)
    result = module.normalize(value, domains, active_question="Active task", envelope=envelope)
    assert value == before
    assert result["profile_fields"] == [{"domain": d, "role": "direct_candidate" if d == "a" else "context"} for d in domains]
    assert result["queries"][0] == {"domains": ["a", "b"], "question": "Same query"}
    assert [q["question"] for q in result["queries"]] == ["Same query", "one", "two", "three", "four", "five", "six", "seven"] + domains[2:]
    assert "tier_" not in json.dumps(result)


@pytest.mark.parametrize("fields", [[], [{"domain": "a", "role": "context", "queries": ["", "   "]}]])
def test_question_fallback_without_generated_queries(fields):
    result = survey.normalize({"tier_1": fields, "tier_2": []}, ["a"], active_question="What should I do?")
    assert result["queries"] == [{"domains": [], "question": "What should I do?"}]
    assert survey.normalize({"tier_1": [], "tier_2": []}, [], active_question="Task")["queries"][0]["question"] == "Task"


@pytest.mark.parametrize("entry", [
    {"domain": "invented", "role": "context", "queries": []},
    {"domain": "a", "role": "tier2", "queries": []},
    {"domain": "a", "role": "context", "queries": [5]},
    {"domain": "a", "role": "context", "queries": [], "value": "invented"},
])
def test_only_shape_and_source_errors_are_rejected(entry):
    with pytest.raises(ValueError):
        survey.normalize({"tier_1": [entry], "tier_2": []}, ["a"], active_question="Task")


@pytest.mark.parametrize("parser", [lambda raw: repair_json_object(raw, strict=True), repair_json_object_strict])
@pytest.mark.parametrize("raw", [
    '{"tier_1":[],"tier_1":[],"tier_2":[]}', '{"a":NaN}', '{"a":1e999}',
    '{"a":[{"b":1}', '{"a":1} {"a":2}', '{"a":Infinity}',
])
def test_strict_boundaries_reject_lossy_or_ambiguous_json(parser, raw):
    with pytest.raises(ValueError):
        parser(raw)


def test_strict_boundaries_preserve_repairable_older_json():
    raw = "Result:\n```json\n{'tier_1': [], 'tier_2': [],}\n```"
    assert repair_json_object_strict(raw) == repair_json_object(raw, strict=True) == {"tier_1": [], "tier_2": []}


class Encoder:
    def __init__(self):
        self.batches = []
    def encode(self, texts, **kwargs):
        self.batches.append(list(texts))
        # Distinct nearest mechanisms plus deterministic ties.
        return np.array([np.random.default_rng(int(text.rsplit(" ", 1)[-1])).normal(size=16) for text in texts])


def retrieval_fixture(kind):
    encoder = Encoder()
    if kind == "survey":
        registry = ChatRAGRegistry(encoder_factory=lambda _: encoder)
        retriever = ChatRAG(registry, ChatRAGSettings())
        query_type = RetrievalQuery
    else:
        registry = PathwayRetrievalRegistry(encoder_factory=lambda _: encoder)
        retriever = PathwayRetriever(registry, PathwayRetrievalSettings())
        query_type = SimQuery
    paths = [{"kind": "edge", "source_var": "a", "target_var": "b", "mechanism": f"mechanism {i}"} for i in range(120)]
    return retriever, encoder, query_type, paths


@pytest.mark.parametrize("kind", ["survey", "simulation"])
def test_retrieval_caps_global_rank_batching_and_legacy_defaults(kind):
    retriever, encoder, query_type, paths = retrieval_fixture(kind)
    queries = [query_type(f"Q{i+1}", ("a",), f"find {1000+i}") for i in range(75)]
    args = dict(run_identity="fixture", agent_id="A", pathways=paths, queries=queries,
                allow_full_pathspace_fallback=False)
    result = retriever.retrieve(**args, per_query_limit=10, total_pathway_limit=60)
    assert len(result.enumerated_pathways) == 60
    assert [len(b) for b in encoder.batches[1:]] == [32, 32, 11]
    best = {}
    for hit in result.hits:
        assert np.isfinite(hit.similarity) and -1 <= hit.similarity <= 1
        best[hit.pid] = max(best.get(hit.pid, -1), hit.similarity)
        assert hit.rank <= 10
    expected = sorted(best, key=lambda pid: (-best[pid], pid))[:60]
    assert [p["pid"] for p in result.enumerated_pathways] == expected
    # Independent whole-matrix result proves batching does not change ranking.
    matrix = np.array([np.random.default_rng(i).normal(size=16) for i in range(120)])
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    query_matrix = np.array([np.random.default_rng(1000+i).normal(size=16) for i in range(75)])
    query_matrix /= np.linalg.norm(query_matrix, axis=1, keepdims=True)
    scores = query_matrix @ matrix.T
    assert np.isfinite(scores).all()
    reference = {}
    reference_hits = []
    for query, row in zip(queries, scores):
        for position in sorted(range(120), key=lambda p: (-row[p], p))[:10]:
            reference[position + 1] = max(reference.get(position + 1, -1), row[position])
            reference_hits.append((query.query_id, position + 1))
    assert expected == sorted(reference, key=lambda p: (-reference[p], p))[:60]
    if kind == "simulation":
        reference_hits = [hit for hit in reference_hits if hit[1] in expected]
    assert [(hit.query_id, hit.pid) for hit in result.hits] == reference_hits
    legacy = retriever.retrieve(**args)
    assert len(legacy.hits) == 75 * 15
    assert len(legacy.enumerated_pathways) > 60


@pytest.mark.parametrize("kind", ["survey", "simulation"])
def test_domainless_fallback_and_empty_pathspace(kind):
    retriever, encoder, query_type, paths = retrieval_fixture(kind)
    args = dict(run_identity="fixture", agent_id="A", queries=[query_type("Q1", (), "find 0")],
                allow_full_pathspace_fallback=False, per_query_limit=10, total_pathway_limit=60)
    assert len(retriever.retrieve(pathways=paths, **args).enumerated_pathways) == 10
    assert retriever.retrieve(pathways=[], **args).status == "empty_pathspace"


@pytest.mark.parametrize("tier2", [False, True])
@pytest.mark.parametrize("enriched", [False, True])
def test_real_survey_fallback_and_tier2_use_existing_evidence(tmp_path, monkeypatch, tier2, enriched):
    f = Fixture(tmp_path, monkeypatch, count=1, enriched=enriched)
    f.approve()
    original = f.dependencies
    def dependencies(aid, callback):
        deps = original(aid, callback)
        class Client:
            def generate(self, text, **kwargs):
                assert "TIER 1" in kwargs["system_message"]
                body = {"tier_1": [], "tier_2": [{"domain": "constraint", "queries": []}] if tier2 else []}
                payload = json.JSONDecoder().raw_decode(text)[0]
                return json.dumps({"questions": {q["question_id"]: body for q in payload["requested_questions"]}}
                                  if "requested_questions" in payload else body)
        deps.decomposition_client = Client()
        if not tier2:
            base = deps.chat_client
            class Responder:
                def generate(self, *args, **kwargs):
                    answer = json.loads(base.generate(*args, **kwargs))
                    answer["evidence_chain"] = ["P1"]
                    if asks_steps(args[0]):
                        answer["reasoning_steps"] = [{"evidence_id": "P1", "stage": "decision", "contribution": "Mechanism informs the decision."}]
                    return json.dumps(answer)
            deps.chat_client = Responder()
        return deps
    f.dependencies = dependencies
    f.run()
    assert f.store.state()["status"] == "completed", f.store.state()
    for unit in f.store.agent("owner0")["answers"]:
        assert "P1" in unit["catalogue"]
        assert ("V1" in unit["catalogue"]) == (tier2 or enriched)
        assert "tier_" not in json.dumps(unit)
        assert unit["retrieval_diagnostics"]["queries"][0]["question"] == unit["question"]["question"]
        if tier2:
            assert unit["catalogue"]["V1"]["source"]["role"] == "context"


def test_old_survey_request_and_retry_do_not_upgrade(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    request = f.store.input()
    assert request.pop("decomposition_contract_version") == survey.VERSION
    request.pop("decomposition_batch_version")
    atomic_write_json(f.store.directory / "input.json", request)
    f.store.update(f.store.state()["attempt_id"], input_fingerprint=json_fingerprint(request))
    f.approve()
    f.fail = ("owner0", "follow")
    f.run()
    api.retry_survey(f.projects, f.pid, f.sid, f.store.state()["attempt_id"])
    assert "decomposition_contract_version" not in f.store.input()
    f.fail = None
    f.run()
    assert f.store.state()["status"] == "completed"


def sim_worker(*, profile=None, body=None, modern=True, retriever=None):
    from simulation_engine.sub_agents.agent_decomposition import Agent_decomposition
    task = {"task_id": "T1", "authored_item_id": "A1", "kind": "question", "title": "Decision",
            "instruction": "find 1000", "outcome_contract": {"mode": "catalogue", "options": [
                {"key": "YES", "label": "Yes"}, {"key": "NO", "label": "No"}]}}
    real, _, _, paths = retrieval_fixture("simulation")
    return Agent_decomposition({"agent_id": "A", "run_identity": "fixture", "current_task": task,
        "profile": {"a": "source a", "b": "source b"} if profile is None else profile,
        "pathway_package": paths}, llm=lambda _: {"decomposition": body}, retriever=retriever or real,
        decomposition_contract_version=simulation.VERSION if modern else None)


def test_simulation_modern_parser_overruns_and_source_owned_identifiers():
    worker = sim_worker(body={"tier_1": [{"domain": "b", "role": "direct_candidate",
        "queries": [f"find {i}" for i in range(14)]}], "tier_2": [{"domain": "a", "queries": []}]})
    package = worker.decompose_and_retrieve()
    assert package["decomposition"]["attempts"] == 1
    assert [q["query_id"] for q in package["decomposition"]["queries"]] == [f"Q{i}" for i in range(1, 15)]
    assert [(f["fact_id"], f["value"], f["role"]) for f in package["evidence"]["profile_facts"]] == [
        ("V2", "source b", "direct_candidate")]
    assert "tier_" not in json.dumps(package)


def test_simulation_without_public_profile_uses_exact_active_question():
    worker = sim_worker(profile={}, body={"tier_1": [], "tier_2": []})
    result = worker.decompose_and_retrieve()
    assert result["decomposition"]["queries"] == [{"query_id": "Q1", "domains": [], "question": "find 1000"}]
    assert len(result["evidence"]["pathways"]) == worker.pathway_retention_limit
    assert not result["retrieval"]["used_full_pathspace"]
    assert result["evidence"]["profile_facts"] == []


@pytest.mark.parametrize("selected", [False, True])
def test_simulation_legacy_empty_query_policy_is_preserved(selected):
    worker = sim_worker(modern=False, body={"profile_fields": [
        {"domain": "a", "role": "context"}] if selected else [], "queries": []})
    result = worker.decompose_and_retrieve()
    assert len(result["evidence"]["pathways"]) == (0 if selected else worker.pathway_retention_limit)
    assert result["retrieval"]["used_full_pathspace"] == (not selected)
    assert result["evidence"]["profile_facts"] == []


def test_simulation_structural_errors_retry_and_embedding_errors_remain_explicit():
    from simulation_engine.sub_agents.agent_decomposition import AgentDecompositionRetrievalError
    worker = sim_worker()
    responses = iter(['{"decomposition":{"tier_1":[],"tier_1":[],"tier_2":[]}}',
                      {"decomposition": {"tier_1": [], "tier_2": []}}])
    worker.llm = lambda _: next(responses)
    assert worker.decompose_and_retrieve()["decomposition"]["attempts"] == 2
    def failed(**kwargs):
        raise RuntimeError("embedding unavailable")
    worker.retriever.retrieve = failed
    with pytest.raises(AgentDecompositionRetrievalError, match="embedding unavailable"):
        worker.retrieve_pathways()


@pytest.mark.parametrize("always_empty", [False, True])
def test_simulation_unexpected_empty_search_falls_back_once(always_empty):
    from simulation_engine.sub_agents.agent_decomposition import AgentDecompositionRetrievalError
    from simulation_engine.sub_agents.pathway_retrieval import PathwayRetrievalResult
    real, _, _, _ = retrieval_fixture("simulation")
    calls = []
    class Retriever:
        def retrieve(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1 or always_empty:
                return PathwayRetrievalResult(queries=kwargs["queries"], pathspace_count=120)
            return real.retrieve(**kwargs)
    worker = sim_worker(body={"tier_1": [{"domain": "a", "role": "context", "queries": ["find 2"]}],
                              "tier_2": []}, retriever=Retriever())
    if always_empty:
        with pytest.raises(AgentDecompositionRetrievalError, match="nonempty pool"):
            worker.decompose_and_retrieve()
    else:
        result = worker.decompose_and_retrieve()
        assert len(result["evidence"]["pathways"]) == worker.pathway_retention_limit
    assert len(calls) == 2
    assert calls[1]["queries"] == [SimQuery("Q1", (), "find 1000")]


def test_survey_unexpected_empty_search_uses_active_question_once(tmp_path, monkeypatch):
    from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRetrievalResult
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    original = f.dependencies
    calls = []
    def dependencies(aid, callback):
        deps = original(aid, callback)
        real = ChatRAG(deps.rag_registry, deps.rag_settings).retrieve
        def retrieve(**kwargs):
            calls.append(kwargs)
            if len(calls) % 2:
                return ChatRetrievalResult(queries=kwargs["queries"], pathspace_count=1)
            assert not kwargs["queries"][0].domains
            return real(**kwargs)
        deps.retrieve = retrieve
        return deps
    f.dependencies = dependencies
    f.run()
    assert f.store.state()["status"] == "completed"
    answers = f.store.agent("owner0")["answers"]
    assert len(calls) == 2 * len(answers)
    assert [c["queries"][0].question for c in calls[1::2]] == [a["question"]["question"] for a in answers]


@pytest.mark.parametrize("kind", ["survey", "simulation"])
def test_retrieval_equal_scores_break_ties_by_source_pid(kind):
    retriever, encoder, query_type, paths = retrieval_fixture(kind)
    encoder.encode = lambda texts, **kwargs: np.ones((len(texts), 4))
    result = retriever.retrieve(run_identity="ties", agent_id="A", pathways=paths,
        queries=[query_type("Q1", (), "Active question")], allow_full_pathspace_fallback=False,
        per_query_limit=10, total_pathway_limit=60)
    assert [p["pid"] for p in result.enumerated_pathways] == list(range(1, 11))


@pytest.mark.parametrize("empty", [False, True])
def test_survey_context_keeps_frozen_source_ids_and_handles_empty_profile(empty):
    from pre_simulation.pathway_builder.survey.harness.execution import (
        Dependencies, new_record, invocation_for, prepare_context)
    from test_pathway_survey_native import Encoder as ConstantEncoder, QUESTIONS, DESC
    source = {"agent_id": "A", "profile": {} if empty else {"a": "source a", "b": "source b"},
              "variable_names": [] if empty else ["a", "b"], "pathways": [
                  {"kind": "edge", "source_var": "a", "target_var": "b", "mechanism": "A mechanism"}]}
    source["fingerprint"] = json_fingerprint(source)
    before = copy.deepcopy(source)
    record = new_record("project", "survey", source)
    shared = {"questions": QUESTIONS[:1], "completed_run_id": "original"}
    body = {"tier_1": [] if empty else [{"domain": "b", "role": "direct_candidate", "queries": [f"Mechanism {i}?" for i in range(14)]}],
            "tier_2": [] if empty else [{"domain": "a", "queries": []}]}
    calls = []
    class Client:
        def generate(self, *args, **kwargs):
            calls.append(args)
            return json.dumps(body)
    deps = Dependencies(Client(), None, DESC, DESC,
        ChatRAGRegistry(encoder_factory=lambda _: ConstantEncoder()), ChatRAGSettings(),
        decomposition_contract_version=survey.VERSION)
    inv = invocation_for(record, source, shared, "attempt")
    context, _, diagnostics = prepare_context(inv, record, source, shared, deps)
    assert len(calls) == 1
    assert source == before
    assert len(context.payload["pathways"]) == 1
    if empty:
        assert "profile_facts" not in context.payload
        assert diagnostics["queries"][0]["question"] == QUESTIONS[0]["question"]
    else:
        assert [(f["id"], f["field"], f["value"]) for f in context.payload["profile_facts"]] == [
            ("V2", "b", "source b"), ("V1", "a", "source a")]
        assert context.catalogue["V1"]["owner"]["source_fingerprint"] == source["fingerprint"]
    assert "tier_" not in json.dumps([context.payload, context.catalogue, diagnostics])


def test_legacy_simulation_query_limit_is_guidance_and_unknown_version_is_rejected():
    worker = sim_worker(modern=False)
    assert "never more than 10" in worker.read_contract()[0]
    parsed = worker.parse_response({"decomposition": {"profile_fields": [{"domain": "a", "role": "context"}],
        "queries": [{"domains": ["a"], "question": f"query {i}"} for i in range(11)]}})
    assert len(parsed["queries"]) == 11
    for module in (survey, simulation):
        with pytest.raises(ValueError, match="Unsupported"):
            module.check_version("future-version")
