"""Human survey entry and independently checked planner transformations.

Entry strings remain in the frozen input and planner prompt. Normalization here
is a reference validator, not an alternative plan that bypasses the planner.
"""
from __future__ import annotations

import copy
import re

from .contracts import (ENTRY_VERSION, ENTRY_PLANNER_VERSION, ENTRY_TYPES,
                        ENTRY_QUESTION_SCHEMA, MAX_SURVEY_QUESTIONS, validate_schema)

ENTRY_FIELDS = ("question_id", "question", "type", "options")


def split_options(value):
    """Only unescaped slashes delimit labels; no JSON interpretation or guessing."""
    if not isinstance(value, str):
        raise ValueError("options must be slash-separated text.")
    labels, current, escaped = [], [], False
    for char in value:
        if escaped:
            if char not in {"/", "\\"}:
                raise ValueError(r"options: invalid escape; use \/ for a slash or \\ for a backslash.")
            current.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "/":
            labels.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if escaped:
        raise ValueError("options: unfinished backslash escape.")
    labels.append("".join(current).strip())
    if any(not label for label in labels):
        raise ValueError("options: empty option; supply a label between every separator.")
    if len(labels) != len(set(labels)):
        raise ValueError("options: duplicate option labels.")
    return [{"id": f"O{i}", "label": label} for i, label in enumerate(labels, 1)]


_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_NUMBERS = {word: index for index, word in enumerate(_SMALL)}
for _ten, _value in (("twenty", 20), ("thirty", 30), ("forty", 40), ("fifty", 50)):
    _NUMBERS[_ten] = _value
    for _unit in range(1, 10):
        _NUMBERS[f"{_ten} {_SMALL[_unit]}"] = _value + _unit
_NUMBER_WORDS = re.compile(r"\b(?:" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")\b")
_COMMAND = re.compile(r"\b(?:select|choose|pick|tick|check|mark)\s+", re.I)
_QUALIFIER = r"(?:up to|at most|no more than|a maximum of|at least|no fewer than|a minimum of|exactly|only)"
_LIMIT = re.compile(rf"(?P<qualifier>{_QUALIFIER})\s+(?P<count>\d+)\b")
_TIME_UNIT = re.compile(r"\s+(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?)\b")


def _limits_in_text(text, *, instruction=False):
    """Extract explicit selection directives, ignoring unrelated numeric wording.

    Unrecognized quantified directives fail visibly instead of silently becoming
    unrestricted multi-select. This also prevents the planner inventing limits.
    """
    constraints = []
    if re.search(rf"\b(?:select|choose|pick|tick|check|mark)\s+(?:{_QUALIFIER}\s+)?\d+[.,]\d+", text, re.I):
        raise ValueError("selection limits must be whole numbers.")
    for sentence in re.split(r"[.!?\n]+", text.lower()):
        sentence = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", sentence)
        sentence = _NUMBER_WORDS.sub(lambda m: str(_NUMBERS[m[0]]), re.sub(r"\s+", " ", sentence))
        commands = list(_COMMAND.finditer(sentence))
        tails = [sentence[m.end():].strip() for m in commands]
        if instruction and not commands and re.match(rf"\s*{_QUALIFIER}\b", sentence):
            tails = [sentence.strip()]
        if not commands:
            # Parenthetical limits, e.g. "Which qualities? (up to two)", are
            # explicit. Do not treat ordinary references to years/counts as bounds.
            tails.extend(m[1] for m in re.finditer(rf"\(\s*({_QUALIFIER}\s+\d+(?:\s+(?:options?|choices?|selections?))?)\s*\)", sentence))
        for tail in tails:
            tail = re.sub(r"^(?:the|your top)\s+(?=\d)", "", tail)
            if re.match(rf"(?:{_QUALIFIER}\s+)?[-−]\s*\d+", tail):
                raise ValueError("selection limits must be positive whole numbers.")
            if re.match(rf"(?:{_QUALIFIER}\s+)?\d+\s*[-–—]\s*\d+", tail):
                raise ValueError("selection limits are ambiguous; use 'between N and M'.")
            if re.search(r"\b(?:if|unless|depending|either)\b", sentence) or re.search(r"\b(?:not|never|don't|do not)\s+(?:select|choose|pick|tick|check|mark)\b", sentence):
                raise ValueError("selection limits are conditional or ambiguous; state one explicit selection range.")
            match = re.match(r"between (\d+) and (\d+)\b", tail)
            if match:
                constraints.extend([("min", int(match[1])), ("max", int(match[2]))])
                continue
            matches = list(_LIMIT.finditer(tail))
            if matches and matches[0].start() == 0:
                for index, match in enumerate(matches):
                    if index and (not re.fullmatch(r"[^.;:!?]*\b(?:and|but)\s*", tail[matches[index-1].end():match.start()])
                                  or _TIME_UNIT.match(tail[match.end():])):
                        # A later quantity in the actual question is not a selection bound.
                        continue
                    qualifier, count = match["qualifier"], int(match["count"])
                    mode = "min" if qualifier in {"at least", "no fewer than", "a minimum of"} else "exact" if qualifier in {"exactly", "only"} else "max"
                    constraints.append((mode, count))
                if re.search(r"\d+\s*(?:or|to|/)\s*\d+", tail):
                    raise ValueError("selection limits are ambiguous; use 'between N and M' or 'exactly N'.")
            elif re.match(r"\d+\b", tail):
                flexible = re.match(r"(\d+) or (more|fewer|less)\b", tail)
                if flexible:
                    constraints.append(("min" if flexible[2] == "more" else "max", int(flexible[1])))
                    continue
                if re.match(r"\d+\s*(?:or|to|/)\s*\d+", tail):
                    raise ValueError("selection limits are ambiguous; use 'between N and M' or 'exactly N'.")
                constraints.append(("exact", int(re.match(r"\d+", tail)[0])))
            elif re.match(r"all\s+(?:options|choices|answers)\b", tail):
                constraints.append(("all", None))
            elif re.match(rf"(?:{_QUALIFIER}|between|(?:a )?few|several|some|a couple|a number|any\s+\d+|\d+[.,]\d+)\b", tail):
                raise ValueError("selection limits are ambiguous; use 'up to N', 'exactly N', or 'at least N'.")
    return constraints


def scoped_instructions(instructions, question_id, all_ids):
    """Plain instructions are shared; explicit ID scopes apply only to those IDs."""
    lines = []
    for line in instructions.splitlines():
        scope = re.match(r"^\s*For\s+(.+?):\s*(.*)$", line, re.I)
        if not scope and re.match(r"^\s*For\s+(?:" + "|".join(re.escape(qid) for qid in all_ids) + r")\b", line, re.I):
            raise ValueError("instructions: ambiguous question scope; use 'For Q1, Q2: ...' with a colon.")
        if scope and scope[1].lower() not in {"all questions", "all multi questions", "multi questions"}:
            ids = [v.strip() for v in re.split(r",|\band\b", scope[1])]
            if any(qid not in all_ids for qid in ids):
                raise ValueError("instructions: unknown or ambiguous question scope; use 'For Q1, Q2: ...'.")
            if question_id in ids:
                lines.append(scope[2])
        else:
            lines.append(scope[2] if scope else line)
    return "\n".join(lines)


def selection_bounds(row, count, instructions="", context=""):
    constraints = _limits_in_text(row["question"])
    constraints += _limits_in_text(instructions, instruction=True)
    constraints += _limits_in_text(context, instruction=True)
    lows, highs, exacts = set(), set(), set()
    for mode, value in constraints:
        if mode == "all":
            exacts.add(count)
        elif mode == "exact":
            exacts.add(value)
        elif mode == "min":
            lows.add(value)
        else:
            highs.add(value)
    if len(lows) > 1 or len(highs) > 1 or len(exacts) > 1:
        raise ValueError("selection limits conflict between wording or instructions; clarify the intended limits.")
    low, high = next(iter(lows), 1), next(iter(highs), count)
    if exacts:
        exact = next(iter(exacts))
        if not low <= exact <= high:
            raise ValueError("selection limits conflict with the exact selection count.")
        low = high = exact
    if not 1 <= low <= high <= count:
        raise ValueError("selection limits must satisfy 1 <= minimum <= maximum <= option count.")
    return low, high


def normalize_entry(rows, instructions="", contexts=None):
    """Validate raw entry and compute permitted output for local plan comparison."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_SURVEY_QUESTIONS:
        raise ValueError(f"A survey must contain between 1 and {MAX_SURVEY_QUESTIONS} questions.")
    contexts = contexts or {}
    seen, result = set(), []
    for index, row in enumerate(rows, 1):
        validate_entry_fields(row, f"Question {index}")
        validate_schema(row, ENTRY_QUESTION_SCHEMA, f"Question {index}")
        qid = row["question_id"]
        if qid in seen:
            raise ValueError(f"{qid}: duplicate question_id.")
        seen.add(qid)
    if set(contexts) - seen:
        raise ValueError("Survey context references unknown question IDs.")
    for row in rows:
        qid, kind = row["question_id"], row["type"]
        try:
            options = [] if kind == "free" else split_options(row["options"])
            applicable = scoped_instructions(instructions, qid, seen)
            if kind == "single" and _limits_in_text(row["question"]):
                if selection_bounds(row, len(options)) != (1, 1):
                    raise ValueError("selection limits conflict with type single, which requires exactly one selection.")
            low, high = (None, None) if kind == "free" else (1, 1) if kind == "single" else selection_bounds(
                row, len(options), applicable, scoped_instructions(contexts.get(qid, ""), qid, seen))
        except ValueError as exc:
            raise ValueError(f"{qid}: {exc}") from exc
        result.append({"question_id": qid, "question": row["question"], "question_type": ENTRY_TYPES[kind],
                       "options": options, "min_selections": low, "max_selections": high})
    return result


def validate_entry_fields(row, label):
    if not isinstance(row, dict):
        raise ValueError(f"{label}: question must be an object.")
    for field in ENTRY_FIELDS:
        if field not in row or not isinstance(row[field], str) or (field != "options" and not row[field].strip()):
            raise ValueError(f"{label}: {field} requires text.")
    if row["type"] not in ENTRY_TYPES:
        raise ValueError(f"{label}: type must be free, single, or multi.")
    if row["type"] == "free" and row["options"]:
        raise ValueError(f"{label}: options must be empty for type free.")
    if row["type"] != "free" and not row["options"].strip():
        raise ValueError(f"{label}: options are required for type {row['type']}.")


def mark_entry(source):
    """Tag newly supplied short-form rows without changing any saved contracts."""
    rows = source.get("questions")
    detected = isinstance(rows, list) and any(isinstance(q, dict) and "type" in q for q in rows)
    if detected or source.get("entry_contract_version"):
        if source.get("entry_contract_version", ENTRY_VERSION) != ENTRY_VERSION or source.get("planner_contract_version", ENTRY_PLANNER_VERSION) != ENTRY_PLANNER_VERSION:
            raise ValueError("Unsupported survey entry or planner contract version.")
        source.update(entry_contract_version=ENTRY_VERSION, planner_contract_version=ENTRY_PLANNER_VERSION)
    elif source.get("planner_contract_version"):
        raise ValueError("A planner entry version requires an entry contract.")
    return source


def entry_table(headers, numbered_rows, label, instructions=""):
    if len(headers) != len(set(headers)):
        raise ValueError(f"{label} row 1: duplicate headers.")
    missing, unknown = set(ENTRY_FIELDS) - set(headers), set(headers) - set(ENTRY_FIELDS)
    if missing or unknown:
        raise ValueError(f"{label} row 1: missing columns {sorted(missing)}; unexpected columns {sorted(unknown)}.")
    rows, locations = [], {}
    for number, values in numbered_rows:
        if not any(v is not None and v != "" for v in values):
            continue
        if len(values) > len(headers):
            raise ValueError(f"{label} row {number}: more values than headers.")
        row = dict(zip(headers, values))
        row.setdefault("options", "")
        if row["options"] is None:
            row["options"] = ""
        for field, value in row.items():
            if isinstance(value, str) and value.lstrip().startswith("="):
                raise ValueError(f"{label} row {number}: {field} contains a formula; use literal text.")
        try:
            validate_entry_fields(row, row.get("question_id") or "Question")
            if row["question_id"] in locations:
                raise ValueError(f"question_id duplicates row {locations[row['question_id']]}.")
            normalize_entry([row])
        except ValueError as exc:
            raise ValueError(f"{label} row {number}: {exc}") from exc
        rows.append(row)
        locations[row["question_id"]] = number
    try:
        normalize_entry(rows, instructions)
    except ValueError as exc:
        qid = str(exc).split(":", 1)[0]
        raise ValueError(f"{label} row {locations.get(qid, 1)}: {exc}") from exc
    return rows


def entry_text(text, instructions=""):
    rows, contexts, current, context_lines = [], {}, None, []
    global_lines, in_section = [], False
    question_pattern = re.compile(r"^(?:Question\s+)?([\w-]+)[.:]\s+(.+)$", re.I)
    def finish():
        if current is not None:
            current.setdefault("options", "")
            rows.append(copy.deepcopy(current))
            contexts[current["question_id"]] = "\n".join(context_lines)
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        declaration = re.match(r"^(type|options):\s*(.*)$", line, re.I)
        if declaration:
            if current is None:
                raise ValueError(f"Text line {number}: {declaration[1]} must follow its question.")
            field = declaration[1].lower()
            if field in current:
                raise ValueError(f"Text line {number}: duplicate {field} declaration.")
            current[field] = declaration[2]
        elif re.match(r"^(?:Section\b|#{1,6}\s)", line, re.I):
            finish()
            current, context_lines, in_section = None, [*global_lines, line], True
        else:
            match = question_pattern.match(line)
            if match and not line.lower().startswith("instructions:"):
                finish()
                current = {"question_id": match[1], "question": match[2]}
            elif current is not None:
                current["question"] += "\n" + line
            else:
                context_lines.append(line.removeprefix("Instructions:").strip())
                if not in_section:
                    global_lines.append(context_lines[-1])
    finish()
    normalize_entry(rows, instructions, contexts)
    return rows, contexts
