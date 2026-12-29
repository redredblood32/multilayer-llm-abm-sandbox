"""Survey-only batching; each question retains the mechanism_decomposition.v2 contract."""
import copy

from . import decomposition_v2
from .contracts import obj, validate_shape

VERSION = "pathway_survey_decomposition_batches.v1"
BATCH_SIZE = 5

INSTRUCTIONS = """Prepare evidence for the requested_questions of ONE respondent.
This is a batch of independent tasks, not one combined task.

Process each requested question independently. For EACH question, complete
Tier 1 and then Tier 2 using that question's wording, options and applicable
instructions. Every variable/query allowance below applies separately to EACH
question, never to the batch. Do not pool selections, share a query budget,
merge tasks, or move one question's output into another question's result.
The same variable or search query may legitimately occur in several results;
repeat it independently wherever relevant. Never deduplicate across questions.

respondent_profile is the authoritative frozen profile. survey_instructions
apply to all questions; each requested question's instructions apply only to
that question. questionnaire_reference is read-only wording for interpreting
references to other questions, not additional tasks to decompose. There are
no historical answers at this stage. Never invent an earlier answer, assume
an outcome, or use another question's hypothetical conditions as profile facts.

In the rules below, 'current task' means the ONE question currently being
processed. Use its question text for any active-task interpretation.

""" + decomposition_v2.INSTRUCTIONS + """

BATCH OUTPUT CONTRACT
Return only one JSON object with the sole top-level key questions. Under it,
return exactly the supplied requested question IDs, each containing its OWN
tier_1 and tier_2 arrays. Finish both tiers for one question before processing
the next. Return every requested ID exactly once, including empty tier arrays
when appropriate. Do not return shared tier arrays, shared queries, answers,
profile values, extra IDs, or any batch-level explanation.
"""


def check_version(version, decomposition_version=None):
    if version not in (None, VERSION):
        raise ValueError("Unsupported survey decomposition batching version")
    if version and decomposition_version != decomposition_v2.VERSION:
        raise ValueError("Survey batching requires mechanism_decomposition.v2")
    return version == VERSION


def question_ids(questions):
    ids = [q["question_id"] for q in questions]
    if not 1 <= len(ids) <= BATCH_SIZE or len(set(ids)) != len(ids):
        raise ValueError("A decomposition batch requires one to five distinct question IDs")
    if any(not isinstance(qid, str) or not qid.strip() for qid in ids):
        raise ValueError("Decomposition question IDs must be nonblank strings")
    return ids


def schema(domains, questions):
    body = decomposition_v2.schema(domains)
    definitions = body.pop("$defs")
    result = obj({"questions": obj({qid: copy.deepcopy(body) for qid in question_ids(questions)})})
    # Existing domain references are root-relative, so their definitions belong
    # at the envelope root, not inside a nested question's schema.
    result["$defs"] = definitions
    return result


def normalize(value, domains, questions):
    validate_shape(value, schema(domains, questions))
    normalized = {}
    for question in questions:
        qid = question["question_id"]
        try:
            normalized[qid] = decomposition_v2.normalize(
                value["questions"][qid], domains, active_question=question["question"])
        except ValueError as exc:
            raise ValueError(f"Question {qid}: {exc}") from exc
    return normalized
