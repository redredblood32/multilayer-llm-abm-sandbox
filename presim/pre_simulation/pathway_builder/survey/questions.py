"""Explicit ingestion and profile-independent, source-checked survey planning."""
from __future__ import annotations

import copy
import csv
import io
import json
import re
from pathlib import Path

from pre_simulation.pathway_builder.agents.planner_agent import PlannerResult, PlannerTask
from .contracts import (PROMPT_VERSION, LEGACY_PROMPT_VERSION, MAX_SURVEY_QUESTIONS,
                        PLANNER_SCHEMA, QUESTION_FIELDS, question_variant, validate_schema)
from .json_io import parse_json, call_json
from . import legacy_questions
from .entry import entry_table, entry_text, mark_entry, normalize_entry

QUESTION_TYPES = {"single_choice", "multi_select", "free_text"}
planner_result = legacy_questions.planner_result


def validate_questions(rows, *, strict=True):
    if not strict:
        return legacy_questions.validate_questions(rows)
    if isinstance(rows, str):
        rows = parse_json(rows, array=True, label="Survey questions")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_SURVEY_QUESTIONS:
        raise ValueError(f"A survey must contain between 1 and {MAX_SURVEY_QUESTIONS} questions.")
    result, seen = [], set()
    for index, raw in enumerate(rows, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"Question {index} must be an object.")
        unknown = set(raw) - set(QUESTION_FIELDS)
        if unknown:
            raise ValueError(f"Question {index}: unexpected fields: {', '.join(sorted(unknown))}.")
        row = copy.deepcopy(raw)
        qid = row.get("question_id") or f"Q{index}"
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError(f"Question {index}: duplicate or invalid question_id.")
        kind = row.get("question_type")
        if not isinstance(kind, str) or kind not in QUESTION_TYPES:
            raise ValueError(f"{qid}: question_type is required; use free_text, single_choice, or multi_select.")
        options = row.get("options")
        if options is None or options == "":
            options = []
        elif isinstance(options, str):
            options = parse_json(options, array=True, label=f"{qid}: options")
        if not isinstance(options, list):
            raise ValueError(f"{qid}: options must be a JSON array.")
        options = [{"id": f"O{i}", "label": value} if isinstance(value, str) else value
                   for i, value in enumerate(options, 1)]
        def bound(name, default):
            value = row.get(name)
            if value is None or value == "":
                return default
            if isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
                value = int(value)
            if type(value) is not int:
                raise ValueError(f"{qid}: {name} must be an integer.")
            return value
        low = bound("min_selections", None if kind == "free_text" else 1)
        high = bound("max_selections", None if kind == "free_text" else 1 if kind == "single_choice" else len(options))
        question = {"question_id": qid, "question": row.get("question"), "question_type": kind,
                    "options": options, "min_selections": low, "max_selections": high}
        validate_schema(question, question_variant(kind), qid)
        for key in ("id", "label"):
            values = [o[key] for o in options]
            if len(values) != len(set(values)):
                raise ValueError(f"{qid}: option {key}s must be unique.")
        if kind != "free_text" and not 1 <= low <= high <= len(options):
            raise ValueError(f"{qid}: selection bounds must satisfy 1 <= min <= max <= option count.")
        seen.add(qid)
        result.append(question)
    return result


def _table(headers, numbered_rows, label, instructions=""):
    if "type" in headers or "question_type" not in headers:
        return entry_table(headers, numbered_rows, label, instructions)
    defaults = _instruction_defaults(instructions)
    if len(headers) != len(set(headers)):
        raise ValueError(f"{label} row 1: duplicate headers.")
    required = {"question", "question_type"}
    if required - set(headers):
        raise ValueError(f"{label} row 1: missing required columns: {', '.join(sorted(required - set(headers)))}.")
    unknown = set(headers) - set(QUESTION_FIELDS)
    if unknown:
        raise ValueError(f"{label} row 1: unknown columns: {', '.join(sorted(unknown))}.")
    rows, locations = [], []
    for number, values in numbered_rows:
        if not any(value is not None and value != "" for value in values):
            continue
        if len(values) > len(headers):
            raise ValueError(f"{label} row {number}: more values than headers.")
        if any(isinstance(v, str) and v.startswith("=") for v in values):
            raise ValueError(f"{label} row {number}: use literal values, not formulas.")
        row = dict(zip(headers, values))
        if row.get("question_type") in {"single_choice", "multi_select"} and (
                not defaults.get("question_type") or defaults["question_type"] == row["question_type"]):
            for key in ("options", "min_selections", "max_selections"):
                if row.get(key) in (None, "") and key in defaults:
                    row[key] = defaults[key]
        row["question_id"] = row.get("question_id") or f"Q{len(rows)+1}"
        try:
            rows.extend(validate_questions([row]))
        except ValueError as exc:
            raise ValueError(f"{label} row {number}: {exc}") from exc
        locations.append(number)
    try:
        return validate_questions(rows)
    except ValueError as exc:
        raise ValueError(f"{label} rows {', '.join(map(str, locations))}: {exc}") from exc


def _instruction_defaults(instructions):
    result = {}
    for line in instructions.splitlines():
        match = re.match(r"^(question_type|options|min_selections|max_selections)\s*:\s*(.*)$", line.strip(), re.I)
        if match:
            key, value = match.groups()
            if key.lower() in result:
                raise ValueError(f"Duplicate shared instruction: {key}.")
            result[key.lower()] = value.strip()
    return result


_QUESTION = re.compile(r"^(?:(?:Question\s+)?(?P<id>Q\d+|\d+(?:\.\d+)*|[A-Za-z][\w-]*)[.:]\s+|(?P<number>\d+)\)\s+)(?P<body>.+)$", re.I)


def _typed_text(text, instructions=""):
    """Explicit line grammar makes types and scoped scales verifiable locally."""
    if re.search(r"^\s*type\s*:", text, re.M | re.I):
        return entry_text(text, instructions)
    defaults, current, rows, contexts = {}, None, [], {}
    context_lines = []
    def declaration(line, target):
        match = re.match(r"^(question_type|options|min_selections|max_selections)\s*:\s*(.*)$", line, re.I)
        if match:
            key, value = match.groups()
            target[key.lower()] = value.strip()
            return True
        return False
    for line in instructions.splitlines():
        declaration(line.strip(), defaults)
    def finish():
        if current is not None:
            rows.append(current)
            contexts[current["question_id"]] = "\n".join(context_lines).strip()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"^(?:Section\b|#{1,6}\s)", line, re.I):
            finish()
            current = None
            defaults = {}
            for instruction_line in instructions.splitlines():
                declaration(instruction_line.strip(), defaults)
            context_lines = [line]
            continue
        match = _QUESTION.match(line)
        if match and (match.group("id") or "").lower() not in {"question_type", "options", "min_selections", "max_selections"}:
            finish()
            body = match.group("body")
            current = {**copy.deepcopy(defaults), "question_id": match.group("id") or match.group("number"), "question": body}
            tagged = re.match(r"^\[(free_text|single_choice|multi_select)\]\s*(.*)$", body, re.I)
            if tagged:
                kind = tagged.group(1).lower()
                current.update(question_type=kind, question=tagged.group(2))
                if kind == "free_text":
                    for key in ("options", "min_selections", "max_selections"):
                        current.pop(key, None)
            continue
        target = current if current is not None else defaults
        if declaration(line, target):
            continue
        option = re.match(r"^([A-Za-z])\)\s*(.+)$", line)
        if option and current and current.get("question_type") in {"single_choice", "multi_select"}:
            if isinstance(current.get("options"), str):
                raise ValueError(f"{current['question_id']}: use one option declaration, not a shared array plus option lines.")
            current.setdefault("options", []).append({"id": option.group(1), "label": option.group(2)})
        elif current:
            current["question"] += "\n" + line
        else:
            context_lines.append(line)
    finish()
    if not rows:
        raise ValueError("Text surveys need numbered questions and explicit question_type declarations. Example: Q1. [free_text] Why?")
    return validate_questions(rows), contexts


def ingest_survey(text="", *, filename=None, content=None):
    instructions = text.strip() if filename else ""
    contexts, source_text, source_rows = {}, "", None
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".txt", ".csv", ".xlsx"}:
            raise ValueError("Attach a TXT, CSV, or XLSX survey.")
        if not content:
            raise ValueError("The attached survey is empty.")
        if suffix == ".xlsx":
            from openpyxl import load_workbook
            book = None
            try:
                book = load_workbook(io.BytesIO(content), read_only=True, data_only=False)
                sheet = book.worksheets[0]
                values, label = list(sheet.values), sheet.title
            except Exception as exc:
                raise ValueError("Could not read the XLSX survey; attach a valid, unencrypted workbook.") from exc
            finally:
                if book is not None:
                    book.close()
            headers = [str(v or "").strip() for v in (values[0] if values else [])]
            questions = _table(headers, enumerate(values[1:], 2), label, instructions)
            source_rows = values
        else:
            try:
                source_text = content.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError("Save text and CSV attachments using UTF-8 encoding.") from exc
            if suffix == ".csv":
                values = list(csv.reader(io.StringIO(source_text)))
                questions = _table([h.strip() for h in values[0]] if values else [], enumerate(values[1:], 2), "CSV", instructions)
                source_rows = values
            else:
                questions, contexts = _typed_text(source_text, instructions)
    else:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a survey or attach a question file.")
        source_text = text
        if text.lstrip().startswith(("{", "[", "```")):
            from pre_simulation.shared.json_repair import repair_json_value
            value = repair_json_value(text, strict=True)
            if isinstance(value, dict):
                if set(value) != {"questions"}:
                    raise ValueError("Survey JSON must contain exactly questions.")
                value = value["questions"]
            if isinstance(value, list) and any(isinstance(row, dict) and "type" in row for row in value):
                normalize_entry(value)
                questions = value
            else:
                questions = validate_questions(value)
        else:
            questions, contexts = _typed_text(text)
    return mark_entry({"prompt_contract_version": PROMPT_VERSION, "instructions": instructions, "questions": questions, "text": source_text,
                       "source_rows": source_rows, "question_contexts": contexts})


def plan_survey(source, client, request_kwargs=None):
    version = source.get("prompt_contract_version")
    if version in (None, LEGACY_PROMPT_VERSION):
        return legacy_questions.plan_survey(source, client, request_kwargs)
    if version != PROMPT_VERSION:
        raise ValueError("Unsupported survey prompt contract version")
    from .prompts import PLANNER_SYSTEM, ENTRY_PLANNER_SYSTEM, planner_prompt
    source = copy.deepcopy(source)
    if source.get("questions") is None:
        original_instructions = source.get("instructions", "")
        source["questions"], source["question_contexts"] = _typed_text(source.get("text", ""), original_instructions)
    mark_entry(source)
    entry = bool(source.get("entry_contract_version"))
    expected = (normalize_entry(source["questions"], source.get("instructions", ""), source.get("question_contexts", {}))
                if entry else validate_questions(source["questions"]))
    if not entry:
        source["questions"] = expected
    calls = []
    def validate(payload):
        validate_schema(payload, PLANNER_SCHEMA, "plan")
        validated = validate_questions(payload["questions"])
        if validated != expected:
            if entry:
                if len(validated) != len(expected):
                    raise ValueError("Plan questions: preserve every uploaded question, with no omissions or additions.")
                for wanted, actual in zip(expected, validated):
                    for field in QUESTION_FIELDS:
                        if wanted[field] != actual[field]:
                            raise ValueError(f"Plan {wanted['question_id']}.{field}: must equal the permitted source normalization "
                                             + json.dumps(wanted[field], ensure_ascii=False) + ".")
            raise ValueError("Plan must preserve every supplied question, ID, wording, order, type, option and selection bound exactly.")
        return validated
    questions = call_json(client, planner_prompt(source), system_message=ENTRY_PLANNER_SYSTEM if entry else PLANNER_SYSTEM,
                          request_kwargs=request_kwargs, validate=validate, stage="planner", on_attempt=calls.append)
    contexts = source.get("question_contexts", {})
    tasks = [PlannerTask(f"T{i}", "question", q["question"], "Answer only this survey question:\n" +
                         json.dumps(q, ensure_ascii=False) +
                         ("\nQuestion context:\n" + contexts[q["question_id"]] if contexts.get(q["question_id"]) else ""))
             for i, q in enumerate(questions, 1)]
    return {"schema_version": "pathway_survey_plan.v2", "prompt_contract_version": version,
            **({key: source[key] for key in ("entry_contract_version", "planner_contract_version")} if entry else {}),
            "questions": questions, "instructions": source.get("instructions", ""), "question_contexts": contexts,
            "plan": PlannerResult(f"Survey — {len(tasks)} questions", tasks, attempts=len(calls)).as_dict()}
