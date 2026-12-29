"""Strict survey result schemas layered on the legacy grounded responder."""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field

from pre_simulation.pathway_builder.agents.chat_agent import (
    CHAT_OUTPUT_TOOL, ChatResult, ChatValidationError, _parse_chat_result,
)


@dataclass
class SurveyChatResult(ChatResult):
    survey_answer: dict = field(default_factory=dict)


def survey_output_tool(question):
    tool = copy.deepcopy(CHAT_OUTPUT_TOOL)
    function = tool["function"]
    function["name"] = "submit_survey_answer"
    function["description"] = "Submit exactly one survey answer and its grounded evidence."
    if "min_selections" in question:
        from .contracts import answer_schema
        function["parameters"] = answer_schema(question, function["parameters"])
        return tool
    schema = function["parameters"]
    schema["properties"].update({
        "question_id": {"type": "string", "enum": [question["question_id"]]},
        "answer_status": {"type": "string", "enum": ["answered", "unable_to_answer"]},
        "selected_option_ids": {"type": "array", "items": {"type": "string"}},
        "answer_text": {"type": "string"},
    })
    if question["options"]:
        schema["properties"]["selected_option_ids"]["items"]["enum"] = [o["id"] for o in question["options"]]
    schema["required"] = list(schema["properties"])
    return tool


def _validate(value, schema, path="result"):
    """Validate the exact subset of JSON Schema emitted by our tool contract."""
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict):
            raise ChatValidationError(f"{path}: expected an object.")
        missing = sorted(set(schema["required"]) - set(value))
        unexpected = sorted(set(value) - set(schema["required"]))
        if missing or unexpected:
            raise ChatValidationError(
                f"{path}: required fields must match the schema exactly. "
                f"Missing fields: {missing}; unexpected fields: {unexpected}."
            )
        for key, sub in schema["properties"].items():
            _validate(value[key], sub, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list):
            raise ChatValidationError(f"{path}: expected an array.")
        for item in value:
            _validate(item, schema["items"], path + "[]")
    elif kind == "string":
        if not isinstance(value, str):
            raise ChatValidationError(f"{path}: expected a string.")
        if schema.get("minLength") and not value.strip():
            raise ChatValidationError(f"{path}: text cannot be empty.")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            raise ChatValidationError(f"{path}: invalid evidence ID; expected pattern {schema['pattern']}.")
    if "enum" in schema and value not in schema["enum"]:
        raise ChatValidationError(f"{path}: value is outside the allowed choices.")


def parse_survey_result(raw, question, valid_pids, valid_interactions, valid_fact_ids):
    try:
        from .json_io import parse_json
        data = parse_json(raw, label="Survey answer")
    except (ValueError, TypeError) as exc:
        raise ChatValidationError(f"Expected an exact JSON survey result: {exc}") from exc
    schema = survey_output_tool(question)["function"]["parameters"]
    try:
        if "min_selections" in question:
            from .contracts import validate_schema
            validate_schema(data, schema, "survey answer")
        else:
            _validate(data, schema)
    except ValueError as exc:
        raise ChatValidationError(str(exc)) from exc
    selected = data["selected_option_ids"]
    if len(selected) != len(set(selected)):
        raise ChatValidationError("Selected options must be distinct.")
    if data["answer_status"] == "unable_to_answer":
        if selected or data["answer_text"]:
            raise ChatValidationError("An unanswered question must have empty answer fields; explain in response.")
    elif question["question_type"] == "free_text":
        if selected or not data["answer_text"].strip():
            raise ChatValidationError("Free text needs answer_text and no selected options.")
    else:
        if data["answer_text"] or not selected:
            raise ChatValidationError("Choice answers need selected options and empty answer_text.")
        if question["question_type"] == "single_choice" and len(selected) != 1:
            raise ChatValidationError("Single choice requires exactly one option.")
    evidence = data["evidence_chain"]
    allowed = {f"P{pid}" for pid in valid_pids} | set(valid_fact_ids)
    if len(evidence) != len(set(evidence)) or any(eid not in allowed for eid in evidence):
        raise ChatValidationError("Evidence must contain distinct, supplied fact/pathway IDs.")
    steps = data["reasoning_steps"]
    if any(not step["contribution"].strip() for step in steps):
        raise ChatValidationError("Evidence contributions must contain non-empty text.")
    if not data["response"].strip() or not data["conclusion"].strip():
        raise ChatValidationError("Response and conclusion must contain non-empty text.")
    expected_stages = ["decision"] if len(evidence) == 1 else (["framing"] + ["narrowing"] * (len(evidence)-2) + ["decision"] if evidence else [])
    if [s["evidence_id"] for s in steps] != evidence or [s["stage"] for s in steps] != expected_stages:
        expected = [{"evidence_id": eid, "stage": stage} for eid, stage in zip(evidence, expected_stages)]
        received = [{"evidence_id": step["evidence_id"], "stage": step["stage"]} for step in steps]
        raise ChatValidationError(
            f"Evidence steps must match the evidence order and framing/narrowing/decision stages. "
            f"Required steps (add a non-empty contribution to each): {json.dumps(expected)}. "
            f"Received: {json.dumps(received)}."
        )
    seen = set()
    for item in data["context_interactions"]:
        iid, points = item["interaction_id"], item["reused_points"]
        if iid in seen or iid not in valid_interactions or not points or len(points) != len(set(points)):
            raise ChatValidationError("Invalid or duplicate prior interaction reference.")
        if any(point not in valid_interactions[iid] for point in points):
            raise ChatValidationError("Prior interaction points must be exact supplied strings.")
        seen.add(iid)
    result = _parse_chat_result(json.dumps(data, ensure_ascii=False, allow_nan=False), valid_pids, valid_interactions, valid_fact_ids)
    ordered = [o["id"] for o in question["options"] if o["id"] in selected]
    return SurveyChatResult(**vars(result), survey_answer={
        "question_id": data["question_id"], "answer_status": data["answer_status"],
        "selected_option_ids": ordered, "answer_text": data["answer_text"],
    })
