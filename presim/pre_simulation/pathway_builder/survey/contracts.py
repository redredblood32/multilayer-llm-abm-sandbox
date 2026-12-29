"""The schemas embedded in survey prompts and enforced locally (never on the wire)."""
from __future__ import annotations

import copy
from jsonschema import Draft202012Validator

PROMPT_VERSION = "pathway_survey_prompts.v3"
LEGACY_PROMPT_VERSION = "pathway_survey_prompts.v2"
ENTRY_VERSION = "pathway_survey_entry.v1"
ENTRY_PLANNER_VERSION = "pathway_survey_planner.v4"
QUESTION_FIELDS = ("question_id", "question", "question_type", "options", "min_selections", "max_selections")
MAX_SURVEY_QUESTIONS = 500
# There are six fields: the contract uses one question_type discriminator, not a
# second open/closed flag that could contradict it.
TEXT = {"type": "string", "minLength": 1, "pattern": r"\S"}


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


OPTION_SCHEMA = obj({"id": TEXT, "label": TEXT})


def question_variant(kind):
    return obj({
        "question_id": TEXT, "question": TEXT, "question_type": {"const": kind},
        "options": {"type": "array", "items": OPTION_SCHEMA,
                    **({"maxItems": 0} if kind == "free_text" else {"minItems": 1})},
        "min_selections": ({"type": "null"} if kind == "free_text" else
                           {"const": 1} if kind == "single_choice" else {"type": "integer", "minimum": 1}),
        "max_selections": ({"type": "null"} if kind == "free_text" else
                           {"const": 1} if kind == "single_choice" else {"type": "integer", "minimum": 1}),
    })


QUESTION_SCHEMA = {"oneOf": [question_variant(t) for t in ("free_text", "single_choice", "multi_select")]}
PLANNER_SCHEMA = obj({"questions": {"type": "array", "minItems": 1, "maxItems": MAX_SURVEY_QUESTIONS, "items": QUESTION_SCHEMA}})
PLANNER_INPUT_SCHEMA = obj({
    "survey_instructions": {"type": "string"},
    "questionnaire": {"type": "array", "items": QUESTION_SCHEMA, "minItems": 1, "maxItems": MAX_SURVEY_QUESTIONS},
    "question_contexts": {"type": "object", "additionalProperties": {"type": "string"}},
})
ENTRY_TYPES = {"free": "free_text", "single": "single_choice", "multi": "multi_select"}
ENTRY_QUESTION_SCHEMA = {"oneOf": [obj({
    "question_id": TEXT, "question": TEXT, "type": {"const": kind},
    "options": {"const": ""} if kind == "free" else TEXT,
}) for kind in ENTRY_TYPES]}
ENTRY_INPUT_SCHEMA = obj({
    "survey_instructions": {"type": "string"},
    "questionnaire": {"type": "array", "items": ENTRY_QUESTION_SCHEMA, "minItems": 1, "maxItems": MAX_SURVEY_QUESTIONS},
    "question_contexts": {"type": "object", "additionalProperties": {"type": "string"}},
})
SURVEY_INPUT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "questions": {"type": ["array", "string", "null"]},
        "instructions": {"type": "string"}, "text": {"type": "string"},
        "question_contexts": {"type": "object", "additionalProperties": {"type": "string"}},
        "source_rows": {"type": ["array", "null"]},
        "prompt_contract_version": {"const": PROMPT_VERSION},
        "entry_contract_version": {"const": ENTRY_VERSION},
        "planner_contract_version": {"const": ENTRY_PLANNER_VERSION},
    },
}
EXAMPLE_PLAN = {"questions": [
    {"question_id": "Q1", "question": "What helps you trust another person?", "question_type": "free_text",
     "options": [], "min_selections": None, "max_selections": None},
    {"question_id": "Q2", "question": "Most people keep their promises.", "question_type": "single_choice",
     "options": [{"id": "D", "label": "Disagree"}, {"id": "N", "label": "Neither agree nor disagree"},
                 {"id": "A", "label": "Agree"}], "min_selections": 1, "max_selections": 1},
    {"question_id": "Q3", "question": "Select up to two qualities you value in a teammate.", "question_type": "multi_select",
     "options": [{"id": "H", "label": "Honesty"}, {"id": "R", "label": "Reliability"}, {"id": "C", "label": "Creativity"}],
     "min_selections": 1, "max_selections": 2},
]}
ENTRY_EXAMPLE = [
    {"question_id": "Q1", "question": "What helps you trust someone?", "type": "free", "options": ""},
    {"question_id": "Q2", "question": "Most people keep their promises.", "type": "single", "options": "Disagree/Neutral/Agree"},
    {"question_id": "Q3", "question": "Select up to two qualities you value.", "type": "multi", "options": "Honesty/Reliability/Creativity"},
]
ENTRY_EXAMPLE_PLAN = {"questions": [{
    "question_id": row["question_id"], "question": row["question"], "question_type": ENTRY_TYPES[row["type"]],
    "options": [{"id": f"O{i}", "label": label} for i, label in enumerate(row["options"].split("/"), 1)] if row["options"] else [],
    "min_selections": None if row["type"] == "free" else 1,
    "max_selections": None if row["type"] == "free" else 1 if row["type"] == "single" else 2,
} for row in ENTRY_EXAMPLE]}


def validate_schema(value, schema, label="result"):
    errors = list(Draft202012Validator(schema).iter_errors(value))
    if errors:
        error = errors[0]
        path = ".".join(str(p) for p in error.absolute_path)
        # Do not interpolate potentially large profile/response values into diagnostics.
        if error.validator == "required":
            detail = "missing required fields: " + ", ".join(sorted(set(error.validator_value) - set(error.instance)))
        elif error.validator == "additionalProperties":
            detail = "unexpected fields: " + ", ".join(sorted(set(error.instance) - set(error.schema.get("properties", {}))))
        else:
            detail = f"violates {error.validator} constraint"
        raise ValueError(f"{label}{'.' + path if path else ''}: {detail}.")


def decomposition_schema(domains, max_queries):
    domain = {"type": "string", "enum": list(domains)}
    return obj({
        "profile_fields": {"type": "array", "items": obj({"domain": domain, "role": {"enum": ["direct_candidate", "context"]}})},
        "queries": {"type": "array", "maxItems": max_queries, "items": obj({
            "domains": {"type": "array", "minItems": 1, "uniqueItems": True, "items": domain}, "question": TEXT})},
    })


def role_input_schema(role):
    common = {"agent_id": TEXT, "survey_instructions": {"type": "string"},
              "question_context": {"type": "string"}, "current_question": QUESTION_SCHEMA,
              "operational_summary": {"type": "object"}, "prior_interactions": {"type": "array"},
              "additional_history": {"type": "array"}}
    if role == "decomposition":
        common["respondent_profile"] = {"type": "object"}
        required = ["agent_id", "current_question", "respondent_profile"]
    elif role == "responder":
        common.update(profile_facts={"type": "array"}, pathways={"type": "array"})
        required = ["agent_id", "current_question", "profile_facts", "pathways"]
    else:
        common = {"agent_id": TEXT, "survey_instructions_read_only": {"type": "string"},
                  "previous_summary": {"type": "object"}, "completed_interactions": {"type": "array"}}
        required = list(common)
    return {**obj(common), "required": required}


def answer_schema(question, base):
    schema = copy.deepcopy(base)
    ids = [o["id"] for o in question["options"]]
    props = schema["properties"]
    props.update(question_id={"const": question["question_id"]},
                 answer_status={"enum": ["answered", "unable_to_answer"]},
                 selected_option_ids={"type": "array", "uniqueItems": True, "items": {"type": "string", "enum": ids}},
                 answer_text={"type": "string"})
    if question["question_type"] == "free_text":
        props["selected_option_ids"]["maxItems"] = 0
        answered = {"properties": {"answer_text": TEXT}}
    else:
        props["answer_text"]["const"] = ""
        answered = {"properties": {"selected_option_ids": {
            "minItems": question["min_selections"], "maxItems": question["max_selections"]}}}
    schema["required"] = list(props)
    schema["allOf"] = [{"if": {"properties": {"answer_status": {"const": "answered"}}}, "then": answered,
                        "else": {"properties": {"selected_option_ids": {"maxItems": 0}, "answer_text": {"const": ""}}}}]
    return schema


def answer_example(question):
    opened = question["question_type"] == "free_text"
    ids = [] if opened else [o["id"] for o in question["options"][:question["min_selections"]]]
    return {"question_id": question["question_id"], "answer_status": "answered", "selected_option_ids": ids,
            "answer_text": "An original answer grounded in the supplied context." if opened else "",
            "evidence_chain": [], "reasoning_steps": [], "conclusion": "An illustrative conclusion.",
            "response": "An illustrative first-person explanation.", "interaction_points": [], "context_interactions": []}
