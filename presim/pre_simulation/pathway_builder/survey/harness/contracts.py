"""Single model-output contracts and boundary validation for survey roles."""
from __future__ import annotations

import copy
from jsonschema import Draft202012Validator


class ContractError(ValueError):
    pass


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


TEXT = {"type": "string", "minLength": 1}


def answer_schema(question, evidence_ids, *, steps=True):
    """steps=False omits reasoning_steps; the application derives them instead."""
    options = [o["id"] for o in question["options"]]
    properties = {
        "question_id": {"const": question["question_id"]},
        "answer_status": {"enum": ["answered", "unable_to_answer"]},
        "selected_option_ids": {"type": "array", "items": {"enum": options} if options else {"type": "string"}, "uniqueItems": True},
        "answer_text": {"type": "string"}, "response": TEXT,
        "evidence_chain": {"type": "array", "uniqueItems": True,
                           "items": {"enum": list(evidence_ids)} if evidence_ids else False},
        "reasoning_steps": {"type": "array", "items": obj({
            "evidence_id": {"enum": list(evidence_ids)} if evidence_ids else False,
            "stage": {"enum": ["framing", "narrowing", "decision"]}, "contribution": TEXT})},
    }
    if not steps:
        del properties["reasoning_steps"]
    schema = obj(properties)
    if question["question_type"] == "free_text":
        answered = {"selected_option_ids": {"maxItems": 0}, "answer_text": TEXT}
    else:
        answered = {"answer_text": {"const": ""}, "selected_option_ids": {
            "minItems": question.get("min_selections") or 1,
            "maxItems": question.get("max_selections") or (1 if question["question_type"] == "single_choice" else len(options))}}
    schema["allOf"] = [{"if": {"properties": {"answer_status": {"const": "answered"}}},
                        "then": {"properties": answered},
                        "else": {"properties": {"selected_option_ids": {"maxItems": 0}, "answer_text": {"const": ""}}}}]
    return schema


def schema_issues(value, schema):
    """Collect independent shape errors; never echo profile data into diagnostics."""
    issues = []
    for error in Draft202012Validator(schema).iter_errors(value):
        path = ".".join(map(str, error.absolute_path)) or "result"
        if error.validator == "enum":
            detail = f"{error.instance!r}; allowed: {error.validator_value!r}"
        elif error.validator == "const":
            detail = f"must be {error.validator_value!r}"
        elif error.validator == "required":
            detail = "missing " + ", ".join(sorted(set(error.validator_value) - set(error.instance)))
        elif error.validator == "additionalProperties":
            detail = "unexpected fields: " + ", ".join(sorted(set(error.instance) - set(error.schema["properties"])))
        elif error.validator in {"minItems", "maxItems", "minLength", "type"}:
            detail = f"requires {error.validator}={error.validator_value!r}"
        else:
            detail = f"violates {error.validator}"
        issues.append(f"{path}: {detail}")
    return list(dict.fromkeys(issues))


def validate_shape(value, schema):
    issues = schema_issues(value, schema)
    if issues:
        raise ContractError("\n".join(issues))
    return value


def stages(count):
    return [] if not count else ["decision"] if count == 1 else ["framing"] + ["narrowing"] * (count - 2) + ["decision"]


def derived_steps(chain):
    """Application-owned audit steps: the stage follows each ID's chain position."""
    return [{"evidence_id": eid, "stage": stage, "contribution": ""}
            for eid, stage in zip(chain, stages(len(chain)))]


def validate_answer(value, question, catalogue, *, steps=True):
    """steps=False validates a chain-only answer and stores derived reasoning_steps."""
    issues = schema_issues(value, answer_schema(question, catalogue, steps=steps))
    # Membership errors need not hide independent stage/count errors. Only malformed
    # shapes prevent semantic checks; all independently actionable issues travel together.
    structurally_safe = (isinstance(value, dict)
        and all(isinstance(value.get(k), str) for k in ("question_id", "answer_status", "answer_text", "response"))
        and all(isinstance(value.get(k), list) and all(isinstance(x, str) for x in value[k]) for k in ("selected_option_ids", "evidence_chain"))
        and (not steps or (isinstance(value.get("reasoning_steps"), list)
        and all(isinstance(s, dict) and all(isinstance(s.get(k), str) for k in ("evidence_id", "stage", "contribution")) for s in value["reasoning_steps"]))))
    if not structurally_safe:
        raise ContractError("\n".join(issues))
    selected = value["selected_option_ids"]
    if value["answer_status"] == "answered" and question["question_type"] == "free_text" and not value["answer_text"].strip():
        issues.append("free_text requires nonblank answer_text")
    chain = value["evidence_chain"]
    audit = value["reasoning_steps"] if steps else []
    if steps:
        expected = list(zip(chain, stages(len(chain))))
        received = [(s["evidence_id"], s["stage"]) for s in audit]
        if received != expected:
            issues.append(f"reasoning_steps must contain exactly these (ID, stage) pairs in order: {expected!r}; received: {received!r}")
    if not value["response"].strip():
        issues.append("response must contain text")
    for i, step in enumerate(audit):
        if not step["contribution"].strip():
            issues.append(f"reasoning_steps.{i}.contribution must contain text")
    if issues:
        raise ContractError("\n".join(issues))
    result = copy.deepcopy(value)
    if not steps:
        result["reasoning_steps"] = derived_steps(chain)
    result["selected_option_ids"] = [o["id"] for o in question["options"] if o["id"] in selected]
    return result


def decomposition_schema(domains, limit=10):
    domain = {"enum": list(domains)} if domains else False
    return obj({
        "profile_fields": {"type": "array", "items": obj({"domain": domain, "role": {"enum": ["direct_candidate", "context"]}})},
        "queries": {"type": "array", "maxItems": limit, "items": obj({
            "domains": {"type": "array", "minItems": 1, "uniqueItems": True, "items": domain}, "question": TEXT})},
    })


def validate_decomposition(value, domains):
    validate_shape(value, decomposition_schema(domains))
    names = [f["domain"] for f in value["profile_fields"]]
    issues = []
    if len(names) != len(set(names)):
        issues.append("profile_fields must select each domain once")
    if any(not set(q["domains"]) <= set(names) for q in value["queries"]):
        issues.append("query domains must also appear in profile_fields")
    if any(not q["question"].strip() for q in value["queries"]):
        issues.append("retrieval questions must contain text")
    if issues:
        raise ContractError("\n".join(issues))
    return value


def summary_schema(ids):
    return obj({"summaries": {"type": "array", "items": obj({
        "id": {"enum": list(ids)}, "summary": TEXT})}})


def validate_summary(value, ids):
    validate_shape(value, summary_schema(ids))
    actual = [item["id"] for item in value["summaries"]]
    if len(actual) != len(set(actual)) or set(actual) != set(ids):
        raise ContractError("Summarize each supplied ledger ID exactly once; never add or omit a source.")
    if any(not item["summary"].strip() for item in value["summaries"]):
        raise ContractError("Summaries must contain text.")
    return value["summaries"]
