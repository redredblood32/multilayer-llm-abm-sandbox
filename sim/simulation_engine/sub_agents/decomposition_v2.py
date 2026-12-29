"""Internal mechanism decomposition v2; normalized evidence stays on the v1 contract.

Mirrored in the survey and simulation domains so each application remains independently
importable. Cross-domain contract tests prevent drift.
"""
from jsonschema import Draft202012Validator

VERSION = "mechanism_decomposition.v2"
PER_QUERY_LIMIT = 10
TOTAL_PATHWAY_LIMIT = 60

INSTRUCTIONS = """You prepare profile evidence and mechanism-search queries for one current task
for the assigned person. Do not answer the task, predict their decision, choose
an outcome, or invent a pathway.

Only the supplied current-person profile contains authoritative profile values.
Use exact supplied variable names. Unknown values remain unknown.

Complete the following stages in order.

TIER 1 — DIRECT OR STRONG CONTEXTUAL EVIDENCE

Inspect the current task and all available profile variables.

Select every variable whose value could directly supply a requested answer
component or provide strong contextual evidence for this task. There is no
limit on the number of Tier 1 variables.

Use role "direct_candidate" when the field could contain the requested datum,
category, preference, or answer component.
Use role "context" when its value provides strong explanatory context.

For each Tier 1 variable, write up to two distinct mechanism-search questions.
There is no total Tier 1 query limit.

Translate relevant values into behavioural concepts. Ask how mechanisms,
constraints, motives, tradeoffs, capabilities, or interactions could relate
that variable to the current task. Keep alternative outcomes open.

Finish Tier 1 and its queries before constructing Tier 2.

TIER 2 — POSSIBLE INDIRECT MECHANISMS

Inspect the variables not included in Tier 1. Do not stop because Tier 1 is empty.

Select up to seven variables whose meanings suggest a plausible indirect
mechanism relevant to the current task. Order them from strongest to weakest
plausible relevance. Do not fill the shortlist with unrelated variables.

For at most the first five candidates, write up to one mechanism-search
question each. The total Tier 2 query allowance is five.

Give any remaining shortlisted variables an empty queries array.

Build Tier 2 queries from the current task and the meaning of the variable.
Do not turn a weak association into an established explanation, infer an
unsupplied value, or predict the person's answer.

QUERY RULES

Every query is a semantic search for a stored mechanism, not another task for
the answering agent.

Queries belong to their enclosing variable. They may discuss interactions
with other relevant concepts without requiring those variables to be Tier 1.

Do not copy raw profile values or history identifiers into query text.
Avoid duplicate search questions.

If no variables are available, return empty tier arrays. If no coherent query
can be formed, do not invent one: the application will search with the
current task itself.

Return only the required JSON object, with tier_1 before tier_2."""


def check_version(version):
    if version not in (None, VERSION):
        raise ValueError("Unsupported decomposition contract version")
    return version == VERSION


def schema(domains, *, envelope=False):
    def obj(properties):
        return dict(type="object", additionalProperties=False,
                    required=list(properties), properties=properties)
    def item(tier):
        properties = {"domain": {"$ref": "#/$defs/domain"}}
        if tier == 1:
            properties["role"] = {"enum": ["direct_candidate", "context"]}
        properties["queries"] = {"type": "array", "items": {"type": "string"}}
        return obj(properties)
    body = obj({f"tier_{tier}": {"type": "array", "items": item(tier)} for tier in (1, 2)})
    result = obj({"decomposition": body}) if envelope else body
    result["$defs"] = {"domain": {"enum": list(domains)} if domains else False}
    return result


def normalize(value, domains, *, active_question, envelope=False):
    """Validate shape/source identity only; numerical generation quotas are soft."""
    errors = list(Draft202012Validator(schema(domains, envelope=envelope)).iter_errors(value))
    if errors:
        raise ValueError("; ".join(error.message for error in errors))
    body = value["decomposition"] if envelope else value
    fields, questions = {}, {}
    for tier in (1, 2):
        for entry in body[f"tier_{tier}"]:
            domain = entry["domain"]
            fields.setdefault(domain, entry["role"] if tier == 1 else "context")
            for text in entry["queries"]:
                text = " ".join(text.split())
                if not text:
                    continue
                query = questions.setdefault(text.casefold(), {"domains": [], "question": text})
                if domain not in query["domains"]:
                    query["domains"].append(domain)
    queries = list(questions.values())
    if not queries:
        if not isinstance(active_question, str) or not active_question.strip():
            raise ValueError("Active question is required for mechanism retrieval")
        queries = [{"domains": [], "question": active_question}]
    return {"profile_fields": [{"domain": d, "role": role} for d, role in fields.items()],
            "queries": queries}

