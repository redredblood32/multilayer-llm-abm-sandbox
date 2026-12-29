"""Survey-native question execution and owner-bound immutable result envelopes."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAG, RetrievalQuery, enumerate_pathways
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from . import HARNESS_VERSION, CHECKPOINT_VERSION, ANSWER_VERSION
from . import repair_policies
from .calls import call, check_cancel
from .contracts import answer_schema, validate_answer, decomposition_schema, validate_decomposition
from .memory import project_memory, RowSerializationCache
from .profile_only import PATHWAY, PROFILE_ONLY, full_profile_evidence
from .prompts import prompt, DECOMPOSITION, dumps
from . import decomposition_v2, batch_decomposition
from . import policy


@dataclass
class Dependencies:
    decomposition_client: Any
    chat_client: Any
    decomposition_descriptor: dict
    chat_descriptor: dict
    rag_registry: Any
    rag_settings: Any
    should_cancel: Callable = lambda: False
    on_progress: Callable = lambda **event: None
    memory_token_limit: int = 65_000
    retrieve: Any = None
    memory_serialization_cache: Any = field(default_factory=RowSerializationCache, repr=False)
    decomposition_contract_version: str | None = None
    decomposition_batch_version: str | None = None
    evidence_context_version: str | None = None
    responder_policy: dict | None = None
    load_prepared: Callable = lambda question_id: None
    load_stage: Callable = lambda name: None
    save_stage: Callable = lambda name, value: None
    harness_variant: str = PATHWAY
    model_agent_id: str | None = None


@dataclass(frozen=True)
class Invocation:
    project_id: str
    sim_id: str
    attempt_id: str
    agent_id: str
    question_id: str
    question_index: int
    revision: int
    checkpoint_fingerprint: str
    source_fingerprint: str


@dataclass(frozen=True)
class QuestionContext:
    """JSON snapshots provide deep immutability, not just a frozen outer mapping."""
    invocation: Invocation
    payload_json: str
    catalogue_json: str

    @property
    def payload(self):
        return json.loads(self.payload_json)

    @property
    def catalogue(self):
        return json.loads(self.catalogue_json)


@dataclass(frozen=True)
class Result:
    invocation: Invocation
    unit_json: str
    memory_json: str


def new_record(project_id, sim_id, source):
    return {"schema_version": CHECKPOINT_VERSION, "harness_version": HARNESS_VERSION,
            "project_id": str(project_id), "sim_id": sim_id, "agent_id": str(source["agent_id"]),
            "source_fingerprint": source["fingerprint"], "status": "queued", "revision": -1,
            "next_question_index": 0, "answers": [], "memory": {"summaries": {}, "compaction_count": 0}, "error": None}


def invocation_for(record, source, shared, attempt_id):
    index = record["next_question_index"]
    if str(source["agent_id"]) != record["agent_id"] or source["fingerprint"] != record["source_fingerprint"]:
        raise ValueError("Respondent source does not own this checkpoint")
    return Invocation(record["project_id"], record["sim_id"], attempt_id, record["agent_id"],
                      shared["questions"][index]["question_id"], index, record["revision"],
                      json_fingerprint(record), source["fingerprint"])


def _base(record, shared, ledger, model_agent_id=None):
    payload = {"agent_id": model_agent_id or record["agent_id"]}
    if shared.get("instructions"):
        payload["survey_instructions"] = shared["instructions"]
    if ledger:
        payload["answer_ledger"] = ledger
    return payload


def question_projection(question, shared):
    result = copy.deepcopy(question)
    context = shared.get("question_contexts", {}).get(question["question_id"])
    if context:
        result["instructions"] = context
    return result


def retrieve_evidence(question, owner, source, shared, decomposed, deps):
    """Retrieve one question only; shared by legacy and upfront execution."""
    modern = decomposition_v2.check_version(deps.decomposition_contract_version)
    check_cancel(deps)
    queries = [RetrievalQuery(f"search{i}", tuple(q["domains"]), q["question"]) for i, q in enumerate(decomposed["queries"], 1)]
    retrieve = deps.retrieve or ChatRAG(deps.rag_registry, deps.rag_settings).retrieve
    retrieval_options = dict(run_identity=f"project:{owner['project_id']}:run:{shared['completed_run_id']}:source:{source['fingerprint']}",
                             agent_id=owner["agent_id"], pathways=copy.deepcopy(source["pathways"]),
                             allow_full_pathspace_fallback=False)
    if modern:
        retrieval_options.update(per_query_limit=decomposition_v2.PER_QUERY_LIMIT,
                                 total_pathway_limit=decomposition_v2.TOTAL_PATHWAY_LIMIT)
    retrieved = retrieve(queries=queries, **retrieval_options)
    if (modern and not retrieved.enumerated_pathways and retrieved.pathspace_count
            and not (len(queries) == 1 and not queries[0].domains
                     and queries[0].question == question["question"])):
        check_cancel(deps)
        retrieved = retrieve(queries=[RetrievalQuery("search1", (), question["question"])], **retrieval_options)
    if modern and not retrieved.enumerated_pathways and retrieved.pathspace_count:
        raise ValueError("Mechanism retrieval returned no pathways from a nonempty pool after active-question fallback")
    check_cancel(deps)
    from .evidence import project
    # Validate before rendering retrieval diagnostics, which assume source shape.
    source_paths = {p["pid"]: p for p in enumerate_pathways(source["pathways"])}
    if any(path != source_paths.get(path.get("pid")) for path in retrieved.enumerated_pathways):
        raise ValueError("Retrieved evidence does not belong to this frozen respondent source")
    return project(owner, source, decomposed["profile_fields"], retrieved.enumerated_pathways,
                   retrieved.diagnostics(), enriched=policy.check_evidence_version(deps.evidence_context_version))


def decompose_question(question, record, source, shared, ledger, deps):
    """Original per-question policy for frozen requests without batching."""
    payload = _base(record, shared, ledger, getattr(deps, "model_agent_id", None))
    payload["respondent_profile"] = {name: source["profile"].get(name) for name in source["variable_names"]}
    payload["current_question"] = question_projection(question, shared)
    modern = decomposition_v2.check_version(deps.decomposition_contract_version)
    if modern:
        schema = decomposition_v2.schema(source["variable_names"])
        system = decomposition_v2.INSTRUCTIONS + """

The active task is current_question, interpreted using applicable survey
instructions. The answer_ledger contains this respondent's historical answers,
not additional tasks or replacements for their frozen profile.

Use current_question.question as the active question. Do not answer other
questions or treat hypothetical historical conditions as current attributes."""
        validate = lambda value: decomposition_v2.normalize(
            value, source["variable_names"], active_question=question["question"])
        repair = repair_policies.decomposition(source["variable_names"])
    else:
        schema = decomposition_schema(source["variable_names"])
        system = DECOMPOSITION
        validate = lambda value: validate_decomposition(value, source["variable_names"])
        repair = repair_policies.legacy_decomposition(source["variable_names"])
    decomposed = deps.load_stage("decomposition")
    if decomposed is None:
        decomposed = call(deps.decomposition_client, prompt(payload, schema),
                          system, deps.decomposition_descriptor.get("request_kwargs", {}),
                          validate, "decomposition", deps, repair=repair)
        deps.save_stage("decomposition", decomposed)
    return decomposed


def prepare_context(invocation, record, source, shared, deps):
    check_cancel(deps)
    context_policy = policy.binding(deps)
    cached = deps.load_stage("context")
    if cached is not None:
        if cached.get("policy") != context_policy:
            raise ValueError("Saved answer context policy differs from the frozen request")
        return QuestionContext(invocation, cached["payload"], cached["catalogue"]), cached["memory"], cached["diagnostics"]
    question = shared["questions"][invocation.question_index]
    saved_memory = deps.load_stage("memory")
    if saved_memory is None:
        deps.on_progress(phase="memory", event="rebuild_task_memory")
        ledger, memory = project_memory(record, shared.get("instructions", ""), deps)
        deps.save_stage("memory", {"ledger": ledger, "memory": memory})
    else:
        ledger, memory = saved_memory["ledger"], saved_memory["memory"]
    owner = {"project_id": invocation.project_id, "sim_id": invocation.sim_id,
             "agent_id": invocation.agent_id, "source_fingerprint": source["fingerprint"]}
    if getattr(deps, "harness_variant", PATHWAY) == PROFILE_ONLY:
        evidence = full_profile_evidence(owner, source)
    elif batch_decomposition.check_version(deps.decomposition_batch_version, deps.decomposition_contract_version):
        from .preparation import validate_prepared
        prepared = deps.load_prepared(invocation.question_id)
        evidence = validate_prepared(prepared, record, source, shared, invocation.question_index, deps)
    else:
        deps.on_progress(phase="decomposition", event="decompose_and_retrieve")
        decomposed = decompose_question(question, record, source, shared, ledger, deps)
        evidence = retrieve_evidence(question, owner, source, shared, decomposed, deps)
    catalogue = copy.deepcopy(evidence["catalogue"])
    facts, paths, diagnostics = evidence["profile_facts"], evidence["pathways"], evidence["diagnostics"]
    answers = ({f"L{r['question_index'] + 1}": r for r in record["_answer_refs"]}
               if "_answer_refs" in record else
               {f"L{u['question_index'] + 1}": {"question_id": u["question"]["question_id"],
                  "question_index": u["question_index"], "answer_fingerprint": json_fingerprint(u["answer"])}
                for u in record["answers"]})
    for row in ledger:
        unit = answers[row["id"]]
        catalogue[row["id"]] = {"family": "L", "owner": owner,
            "source": {"question_id": unit["question_id"], "question_index": unit["question_index"],
                       "answer_fingerprint": unit["answer_fingerprint"], "visible": row},
            "fingerprint": json_fingerprint(row)}
    payload = _base(record, shared, ledger, getattr(deps, "model_agent_id", None))
    if facts:
        payload["profile_facts"] = facts
    if paths:
        payload["pathways"] = paths
    payload["current_question"] = question_projection(question, shared)
    cached_context = {"payload": dumps(payload), "catalogue": dumps(catalogue),
                      "memory": memory, "diagnostics": diagnostics}
    if context_policy is not None:
        cached_context["policy"] = context_policy
    deps.save_stage("context", cached_context)
    return QuestionContext(invocation, dumps(payload), dumps(catalogue)), memory, diagnostics


def execute_question(invocation, record, source, shared, deps):
    if invocation != invocation_for(record, source, shared, invocation.attempt_id):
        raise ValueError("Question invocation does not match the supplied checkpoint")
    check_cancel(deps)
    context_policy = policy.binding(deps)
    saved = deps.load_stage("result")
    if saved is not None:
        if saved.get("policy") != context_policy:
            raise ValueError("Saved answer result policy differs from the frozen request")
        return Result(invocation, saved["unit_json"], saved["memory_json"])
    context, memory, diagnostics = prepare_context(invocation, record, source, shared, deps)
    question = shared["questions"][invocation.question_index]
    deps.on_progress(phase="answering", event="draft_grounded_answer")
    catalogue = context.catalogue
    payload = context.payload
    steps = policy.requests_steps(deps.responder_policy)
    answer = call(deps.chat_client, prompt(payload, answer_schema(question, catalogue, steps=steps)),
                  policy.system_for(question, deps.responder_policy),
                  deps.chat_descriptor.get("request_kwargs", {}),
                  lambda value: validate_answer(value, question, catalogue, steps=steps),
                  "responder", deps, repair=repair_policies.answer(steps=steps))
    check_cancel(deps)
    unit = {"schema_version": ANSWER_VERSION, "question_index": invocation.question_index,
            "question": question, "answer": answer, "catalogue": catalogue,
            "context_fingerprint": json_fingerprint(payload), "retrieval_diagnostics": diagnostics}
    result = Result(invocation, dumps(unit), dumps(memory))
    saved_result = {"unit_json": result.unit_json, "memory_json": result.memory_json}
    if context_policy is not None:
        saved_result["policy"] = context_policy
    deps.save_stage("result", saved_result)
    return result


def apply_result(record, invocation, result, question_count):
    if not isinstance(result, Result) or result.invocation != invocation:
        raise ValueError("Misrouted result envelope")
    if json_fingerprint(record) != invocation.checkpoint_fingerprint:
        raise ValueError("Result checkpoint revision is stale")
    unit = json.loads(result.unit_json)
    if unit["question_index"] != invocation.question_index or unit["answer"]["question_id"] != invocation.question_id:
        raise ValueError("Result belongs to another question")
    if "_answer_refs" in record:
        candidate = {**record, "_pending_unit": unit}
    else:
        candidate = copy.deepcopy(record)
        candidate["answers"].append(unit)
    candidate["next_question_index"] += 1
    candidate["memory"] = json.loads(result.memory_json)
    candidate["status"] = "completed" if candidate["next_question_index"] == question_count else "running"
    candidate["error"] = None
    candidate.pop("failed_question_id", None)
    return candidate


def validate_commit(candidate, current, request, state, plan):
    """Check ownership and append-only publication, not the model schema a second time."""
    source = next((s for s in request["agents"] if str(s["agent_id"]) == candidate["agent_id"]), None)
    if (source is None or candidate["sim_id"] != state["sim_id"] or candidate["project_id"] != str(request["project_id"])
            or candidate["source_fingerprint"] != source["fingerprint"]):
        raise ValueError("Checkpoint owner/source mismatch")
    if candidate["harness_version"] != request.get("harness_version"):
        raise ValueError("Checkpoint harness mismatch")
    previous = current["answers"] if current else []
    answers = candidate["answers"]
    if answers[:len(previous)] != previous or len(answers) not in {len(previous), len(previous) + 1}:
        raise ValueError("Checkpoint must preserve committed answers and append at most one")
    if candidate["next_question_index"] != len(answers):
        raise ValueError("Question cursor does not match committed answers")
    if len(answers) > len(previous):
        refs = [{"question_id": u["question"]["question_id"], "answer_fingerprint": json_fingerprint(u["answer"])} for u in previous]
        validate_new_unit(answers[-1], candidate, refs, plan)


def validate_new_unit(unit, owner, previous, plan):
    """Validate a new unit against immutable committed answer references."""
    index = len(previous)
    if (index >= len(plan["questions"]) or unit["question_index"] != index
            or unit["question"] != plan["questions"][index]
            or unit["answer"]["question_id"] != unit["question"]["question_id"]):
        raise ValueError("Checkpoint question does not match the approved plan")
    for alias, item in unit["catalogue"].items():
        if any(item["owner"][k] != owner[k] for k in ("project_id", "sim_id", "agent_id", "source_fingerprint")):
            raise ValueError("Cross-agent evidence rejected")
        if item["family"] == "L":
            origin = item["source"]
            idx = origin["question_index"]
            if (not 0 <= idx < index or alias != f"L{idx + 1}"
                    or origin["question_id"] != previous[idx]["question_id"]
                    or origin["answer_fingerprint"] != previous[idx]["answer_fingerprint"]
                    or json_fingerprint(origin["visible"]) != item["fingerprint"]):
                raise ValueError("Ledger evidence must reference an earlier committed answer")
    if any(eid not in unit["catalogue"] for eid in unit["answer"]["evidence_chain"]):
        raise ValueError("Committed answer contains unresolved evidence")
