"""Prepare all evidence for one respondent before any answering begins."""
import copy

from pre_simulation.pathway_builder.llm.preview_context import preview_scope
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from . import batch_decomposition as batch
from .calls import call, check_cancel
from .execution import question_projection, retrieve_evidence
from .prompts import prompt
from . import policy
from . import repair_policies

LEGACY_EVIDENCE_VERSION = "pathway_survey_prepared_evidence.v1"
EVIDENCE_VERSION = "pathway_survey_prepared_evidence.v2"
OWNER_KEYS = ("project_id", "sim_id", "agent_id", "source_fingerprint")


def identity(record, source, shared, index, deps):
    if str(source["agent_id"]) != record["agent_id"] or source["fingerprint"] != record["source_fingerprint"]:
        raise ValueError("Prepared evidence source does not own this respondent")
    result = {**{key: record[key] for key in OWNER_KEYS},
            "question_id": shared["questions"][index]["question_id"], "question_index": index,
            "plan_fingerprint": json_fingerprint(shared),
            "decomposition_contract_version": deps.decomposition_contract_version,
            "decomposition_batch_version": deps.decomposition_batch_version}
    context_policy = policy.binding(deps)
    if context_policy is not None:
        result["policy"] = context_policy
    return result


def evidence_version(deps):
    return EVIDENCE_VERSION if policy.check_evidence_version(deps.evidence_context_version) else LEGACY_EVIDENCE_VERSION


def validate_prepared(value, record, source, shared, index, deps):
    expected = identity(record, source, shared, index, deps)
    if (not isinstance(value, dict) or set(value) != {"schema_version", "identity", "evidence"}
            or value.get("schema_version") != evidence_version(deps) or value.get("identity") != expected):
        raise ValueError("Missing or misrouted prepared question evidence")
    evidence = value["evidence"]
    if (not isinstance(evidence, dict)
            or set(evidence) != {"profile_facts", "pathways", "catalogue", "diagnostics"}
            or not isinstance(evidence["catalogue"], dict)
            or not isinstance(evidence["profile_facts"], list) or not isinstance(evidence["pathways"], list)
            or not isinstance(evidence["diagnostics"], dict)):
        raise ValueError("Invalid prepared evidence package")
    owner = {key: record[key] for key in OWNER_KEYS}
    for item in evidence["catalogue"].values():
        if (not isinstance(item, dict) or item.get("owner") != owner or item.get("family") not in {"V", "P"}
                or item.get("fingerprint") != json_fingerprint(item.get("source"))):
            raise ValueError("Invalid prepared evidence ownership or fingerprint")
    if policy.check_evidence_version(deps.evidence_context_version):
        from .evidence import validate_projection
        validate_projection(evidence, owner, source)
    return evidence


def prepare_all(record, source, shared, deps, *, load, save):
    """Callbacks acknowledge durable writes before a later model/retrieval call."""
    batch.check_version(deps.decomposition_batch_version, deps.decomposition_contract_version)
    questions = shared["questions"]
    count = (len(questions) + batch.BATCH_SIZE - 1) // batch.BATCH_SIZE
    owner = {key: record[key] for key in OWNER_KEYS}
    for start in range(0, len(questions), batch.BATCH_SIZE):
        check_cancel(deps)
        current = questions[start:start + batch.BATCH_SIZE]
        batch_index = start // batch.BATCH_SIZE
        key = f"batch:{batch_index}"
        ids = batch.question_ids(current)
        deps.on_progress(pipeline_stage="preparing", phase="decomposition", question_index=start,
                         batch_index=batch_index, batch_count=count, question_ids=ids,
                         event="prepare_question_batch")
        if load(key) is not None:
            continue
        payload = {"agent_id": getattr(deps, "model_agent_id", None) or record["agent_id"]}
        if shared.get("instructions"):
            payload["survey_instructions"] = shared["instructions"]
        payload["respondent_profile"] = {name: copy.deepcopy(source["profile"].get(name))
                                         for name in source["variable_names"]}
        payload["questionnaire_reference"] = [{"question_id": q["question_id"], "question": q["question"]}
                                               for q in questions]
        payload["requested_questions"] = [question_projection(q, shared) for q in current]
        # Batch labels are application-owned; no question is falsely named as
        # the sole owner of a five-question model call.
        with preview_scope(project_id=record["project_id"], sim_id=record["sim_id"],
                           attempt_id=record["attempt_id"], agent_id=record["agent_id"],
                           question_id=None, batch_index=batch_index, batch_count=count, question_ids=ids):
            normalized = call(deps.decomposition_client, prompt(payload, batch.schema(source["variable_names"], current)),
                              batch.INSTRUCTIONS, deps.decomposition_descriptor.get("request_kwargs", {}),
                              lambda value: batch.normalize(value, source["variable_names"], current),
                              "decomposition", deps,
                              repair=repair_policies.batch_decomposition(source["variable_names"], ids))
        deps.on_progress(pipeline_stage="preparing", phase="saving", question_index=start,
                         batch_index=batch_index, batch_count=count, question_ids=ids,
                         event="save_question_batch")
        save(key, normalized)

    # All batches complete before the first retrieval; every package completes
    # before returning control to the respondent's answering loop.
    for index, question in enumerate(questions):
        check_cancel(deps)
        qid = question["question_id"]
        key = f"evidence:{qid}"
        deps.on_progress(pipeline_stage="retrieving", phase="retrieval", question_index=index,
                         question_id=qid, event="retrieve_question_evidence")
        saved = load(key)
        if saved is not None:
            validate_prepared(saved, record, source, shared, index, deps)
            continue
        normalized = load(f"batch:{index // batch.BATCH_SIZE}")
        if not isinstance(normalized, dict) or qid not in normalized:
            raise ValueError("Missing decomposition for the requested question")
        evidence = retrieve_evidence(question, owner, source, shared, normalized[qid], deps)
        value = {"schema_version": evidence_version(deps), "identity": identity(record, source, shared, index, deps),
                 "evidence": evidence}
        validate_prepared(value, record, source, shared, index, deps)
        deps.on_progress(pipeline_stage="retrieving", phase="saving", question_index=index,
                         question_id=qid, event="save_question_evidence")
        save(key, value)
