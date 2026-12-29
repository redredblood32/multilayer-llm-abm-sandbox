"""Survey repair policies for the shared failure-only response repair.

Each policy names the object locations ``shared_json_io.response_repair`` may
touch after a role's validator rejects a response. Field names are corrected at
every registered object; profile-variable names (decomposition domains) are also
corrected as references. A match needs 0.90 similarity and a 0.05 lead over the
next name, so near-opposites such as "knows how to prepare" against "does not
know how to prepare" stay rejected. Evidence, option and ledger IDs are never
fuzzy-matched: short IDs such as V21 and V219 name different records.
"""
from shared_json_io.response_repair import RepairPolicy, Shape, names

ANSWER_FIELDS = ("question_id", "answer_status", "selected_option_ids", "answer_text",
                 "response", "evidence_chain")
STEP_FIELDS = ("evidence_id", "stage", "contribution")


def _tiers(domains):
    allowed = names(domains)
    return Shape(names({"tier_1", "tier_2"}), lists={
        "tier_1": Shape(names({"domain", "role", "queries"}), references={"domain": allowed}),
        "tier_2": Shape(names({"domain", "queries"}), references={"domain": allowed}),
    })


def decomposition(domains):
    """mechanism_decomposition.v2 body for one question."""
    return RepairPolicy("survey_decomposition", _tiers(domains))


def batch_decomposition(domains, question_ids):
    body = _tiers(domains)
    ids = tuple(question_ids)
    return RepairPolicy("survey_decomposition_batch", Shape(names({"questions"}), objects={
        "questions": Shape(names(ids), objects={qid: body for qid in ids})}))


def legacy_decomposition(domains):
    allowed = names(domains)
    return RepairPolicy("survey_decomposition_legacy", Shape(names({"profile_fields", "queries"}), lists={
        "profile_fields": Shape(names({"domain", "role"}), references={"domain": allowed}),
        "queries": Shape(names({"domains", "question"}), references={"domains": allowed}),
    }))


def answer(*, steps):
    if not steps:
        return RepairPolicy("survey_responder", Shape(names(ANSWER_FIELDS)))
    return RepairPolicy("survey_responder", Shape(names(ANSWER_FIELDS + ("reasoning_steps",)), lists={
        "reasoning_steps": Shape(names(STEP_FIELDS))}))


def summary():
    return RepairPolicy("survey_ledger_summary", Shape(names({"summaries"}), lists={
        "summaries": Shape(names({"id", "summary"}))}))
