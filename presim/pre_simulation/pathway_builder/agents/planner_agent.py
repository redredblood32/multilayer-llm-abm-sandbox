"""Pure planner and runtime-plan helpers for multi-task profile chat.

The planner is deliberately independent of Streamlit.  Its validated output and
the runtime master plan are ordinary JSON-compatible dictionaries so a UI can
keep them in session memory without coupling the orchestration contract to a
particular frontend.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
from typing import Any
from uuid import uuid4

from pre_simulation.shared.json_repair import repair_json_object


CHAT_MASTER_PLAN_SCHEMA_VERSION = "chat_master_plan.v1"
MAX_PLANNER_TASKS = 50
PLANNER_TASK_KINDS = {"question", "task"}
PLANNER_SYSTEM_MESSAGE = """You are a planning agent for a simulated-profile chat system.
Convert the user's new request into an ordered execution plan. Do not
answer the request. Do not invent profile facts. Do not request or refer to
profile values, pathways, retrieval results, model configuration, or system
credentials.

Rules:
- Return one task for a simple request; every request must go through planning.
- Return between 1 and 50 tasks.
- Preserve the user's intent and the order of compound questions or actions.
- Use IDs T1, T2, ... in execution order.
- kind is exactly "question" or "task".
- A dependency may reference only an earlier task.
- A task instruction describes work for the downstream chat agent and must not
  contain an answer to the user's request.
- When plan memory is disabled, dependencies must be empty and every task
  instruction must be independently answerable without previous task results.
- Return JSON only.
"""


class PlannerError(RuntimeError):
    """Raised when the Planner LLM request cannot complete."""


class PlannerValidationError(ValueError):
    """Raised when Planner output violates the execution-plan contract."""


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_copy(value: Any) -> Any:
    """Return a detached JSON-compatible value or raise a useful error."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise PlannerValidationError(
            "Runtime plan values must be JSON-compatible."
        ) from exc


@dataclass(frozen=True)
class PlannerTask:
    """One validated unit of downstream chat work."""

    task_id: str
    kind: str
    title: str
    instruction: str
    depends_on: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "title": self.title,
            "instruction": self.instruction,
            "depends_on": list(self.depends_on),
        }


@dataclass
class PlannerResult:
    """Validated plan returned by :class:`PlannerAgent`."""

    plan_title: str
    tasks: list[PlannerTask]
    raw_response: str = ""
    attempts: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "plan_title": self.plan_title,
            "tasks": [task.as_dict() for task in self.tasks],
            "attempts": int(self.attempts),
        }


_COMBINED_SUBQUESTION_RE = re.compile(
    r"^(?P<indent>\s*)(?P<number>\d+)(?P<letter>[A-Za-z])"
    r"(?:[.)])?\s+(?P<text>\S.*)$"
)
_NUMBERED_QUESTION_RE = re.compile(
    r"^(?P<indent>\s*)(?P<number>\d+)[.)]\s+(?P<text>\S.*)$"
)
_LETTERED_ITEM_RE = re.compile(
    r"^(?P<indent>\s*)(?P<letter>[A-Za-z])[.)]\s+(?P<text>\S.*)$"
)
_QUESTION_START_RE = re.compile(
    r"^(?:how|what|why|when|where|which|who|would|will|should|could|can|"
    r"do|does|did|is|are|was|were|describe|explain|assess|evaluate|"
    r"identify|determine|compare|discuss|estimate|rate|state)\b",
    re.IGNORECASE,
)
_CHOICE_CUE_RE = re.compile(
    r"\b(?:choose|select|pick|option|answer choice|which of|most likely|"
    r"least likely|how likely|how much|to what extent)\b",
    re.IGNORECASE,
)


def _next_nonempty_line(lines: list[str], start: int) -> str:
    for line in lines[start:]:
        if line.strip():
            return line
    return ""


def _looks_like_section_heading(lines: list[str], index: int) -> bool:
    """Return whether an unnumbered line is a questionnaire section label."""
    raw = lines[index]
    text = raw.strip()
    if not text:
        return False
    if raw != raw.lstrip():
        return False
    if re.match(r"^#{1,6}\s+\S", text):
        return True
    if re.match(r"^(?:section|part)\s+[\w.-]+\s*[:\-]", text, re.I):
        return True
    next_line = _next_nonempty_line(lines, index + 1)
    if not (
        _COMBINED_SUBQUESTION_RE.match(next_line)
        or _NUMBERED_QUESTION_RE.match(next_line)
    ):
        return False
    if text.endswith(":") and "?" not in text:
        return True
    if len(text) > 100 or len(text.split()) > 12 or text[-1:] in ".?!":
        return False
    significant_words = [
        word
        for word in re.findall(r"[A-Za-z][A-Za-z'-]*", text)
        if word.casefold() not in {"and", "or", "of", "the", "in", "for", "to"}
    ]
    if not significant_words:
        return False
    capitalized = sum(word[0].isupper() for word in significant_words)
    return capitalized / len(significant_words) >= 0.6


def _clean_section_heading(line: str) -> str:
    text = re.sub(r"^#{1,6}\s+", "", str(line or "").strip())
    return text.rstrip(":").strip()


def _append_continuation(item: dict[str, Any], line: str) -> None:
    clean_line = str(line or "").strip()
    if clean_line:
        item["text"] = f"{item['text']}\n{clean_line}".strip()


def _line_indent(match: re.Match[str]) -> int:
    return len(match.group("indent").expandtabs(4))


def _looks_answerable(text: str) -> bool:
    clean = _clean_text(text)
    return bool(clean.endswith("?") or _QUESTION_START_RE.match(clean))


def _questionnaire_validation_error(message: str) -> PlannerValidationError:
    return PlannerValidationError(
        f"{message} Use explicit labels such as '1.', '1a.', and 'a)' and "
        "write each subquestion as a complete question."
    )


def _questionnaire_task_instruction(
    *,
    section: str,
    parent_label: str,
    parent_text: str,
    item_label: str,
    item_text: str,
    answer_choices: list[dict[str, str]] | None = None,
) -> str:
    parts = []
    if section:
        parts.append(f"Section: {section}")
    if parent_text and item_label != parent_label:
        parts.append(f"Parent question {parent_label}: {parent_text}")
        parts.append(f"Subquestion {item_label}: {item_text}")
        parts.append(
            f"Answer only subquestion {item_label}. Use the parent question as "
            "context; do not answer sibling subquestions."
        )
    else:
        parts.append(f"Question {item_label}: {item_text}")
        parts.append(f"Answer only question {item_label}.")
    if answer_choices:
        choices = "\n".join(
            f"{choice['label']}) {choice['text']}" for choice in answer_choices
        )
        parts.append(f"Preserve and use these answer choices:\n{choices}")
    return "\n\n".join(parts)


def split_questionnaire_tasks(
    request: str,
    *,
    max_tasks: int = MAX_PLANNER_TASKS,
) -> list[PlannerTask] | None:
    """Deterministically expand an explicitly labelled questionnaire.

    ``None`` means the request is ordinary unstructured prose and should be
    sent to the LLM planner. Ambiguous explicit questionnaire formatting raises
    :class:`PlannerValidationError` instead of silently grouping questions.
    """
    text = str(request or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise PlannerValidationError("The user request cannot be empty.")
    lines = text.split("\n")
    groups: list[dict[str, Any]] = []
    current_group: dict[str, Any] | None = None
    current_section = ""
    explicit_marker_count = 0

    for index, raw_line in enumerate(lines):
        if not raw_line.strip():
            continue
        if _looks_like_section_heading(lines, index):
            current_section = _clean_section_heading(raw_line)
            current_group = None
            continue

        combined_match = _COMBINED_SUBQUESTION_RE.match(raw_line)
        if combined_match:
            explicit_marker_count += 1
            number = combined_match.group("number")
            if (
                current_group is None
                or current_group["number"] != number
                or current_group["section"] != current_section
            ):
                current_group = {
                    "section": current_section,
                    "number": number,
                    "parent": None,
                    "combined": [],
                    "nested": [],
                }
                groups.append(current_group)
            current_group["combined"].append({
                "label": f"{number}{combined_match.group('letter').lower()}",
                "text": combined_match.group("text").strip(),
                "indent": _line_indent(combined_match),
                "choices": [],
            })
            continue

        numbered_match = _NUMBERED_QUESTION_RE.match(raw_line)
        if numbered_match:
            explicit_marker_count += 1
            current_group = {
                "section": current_section,
                "number": numbered_match.group("number"),
                "parent": {
                    "label": numbered_match.group("number"),
                    "text": numbered_match.group("text").strip(),
                    "indent": _line_indent(numbered_match),
                },
                "combined": [],
                "nested": [],
            }
            groups.append(current_group)
            continue

        lettered_match = _LETTERED_ITEM_RE.match(raw_line)
        if lettered_match:
            if current_group is None:
                if explicit_marker_count:
                    raise _questionnaire_validation_error(
                        "A lettered item appears without a numbered parent."
                    )
                continue
            lettered_item = {
                "label": lettered_match.group("letter").lower(),
                "text": lettered_match.group("text").strip(),
                "indent": _line_indent(lettered_match),
                "choices": [],
            }
            if current_group["combined"]:
                combined_item = current_group["combined"][-1]
                if lettered_item["indent"] > combined_item["indent"]:
                    combined_item["choices"].append(lettered_item)
                else:
                    current_group["nested"].append(lettered_item)
            elif current_group["nested"]:
                nested_item = current_group["nested"][-1]
                if lettered_item["indent"] > nested_item["indent"]:
                    nested_item["choices"].append(lettered_item)
                else:
                    current_group["nested"].append(lettered_item)
            else:
                current_group["nested"].append(lettered_item)
            continue

        if current_group is None:
            continue
        if current_group["nested"]:
            nested_item = current_group["nested"][-1]
            if nested_item["choices"]:
                _append_continuation(nested_item["choices"][-1], raw_line)
            else:
                _append_continuation(nested_item, raw_line)
        elif current_group["combined"]:
            combined_item = current_group["combined"][-1]
            if combined_item["choices"]:
                _append_continuation(combined_item["choices"][-1], raw_line)
            else:
                _append_continuation(combined_item, raw_line)
        elif current_group["parent"]:
            _append_continuation(current_group["parent"], raw_line)

    if not explicit_marker_count:
        return None

    task_specs: list[dict[str, Any]] = []
    for group in groups:
        parent = group["parent"]
        combined = list(group["combined"])
        nested = list(group["nested"])
        if combined and nested:
            raise _questionnaire_validation_error(
                f"Question {group['number']} mixes combined and nested labels."
            )
        if combined:
            for child in combined:
                task_specs.append({
                    "section": group["section"],
                    "parent_label": group["number"],
                    "parent_text": parent["text"] if parent else "",
                    "item_label": child["label"],
                    "item_text": child["text"],
                    "answer_choices": child["choices"],
                })
            continue
        if nested:
            if parent is None:
                raise _questionnaire_validation_error(
                    f"Question {group['number']} has subquestions but no parent."
                )
            answerable_flags = [_looks_answerable(item["text"]) for item in nested]
            if all(answerable_flags):
                for child in nested:
                    task_specs.append({
                        "section": group["section"],
                        "parent_label": parent["label"],
                        "parent_text": parent["text"],
                        "item_label": f"{parent['label']}{child['label']}",
                        "item_text": child["text"],
                        "answer_choices": child["choices"],
                    })
                continue
            if any(answerable_flags):
                raise _questionnaire_validation_error(
                    f"Question {group['number']} mixes answer choices and subquestions."
                )
            if not (
                _CHOICE_CUE_RE.search(parent["text"])
                or parent["text"].rstrip().endswith("?")
            ):
                raise _questionnaire_validation_error(
                    f"The lettered items under question {group['number']} are ambiguous."
                )
            task_specs.append({
                "section": group["section"],
                "parent_label": parent["label"],
                "parent_text": parent["text"],
                "item_label": parent["label"],
                "item_text": parent["text"],
                "answer_choices": nested,
            })
            continue
        if parent is not None:
            task_specs.append({
                "section": group["section"],
                "parent_label": parent["label"],
                "parent_text": parent["text"],
                "item_label": parent["label"],
                "item_text": parent["text"],
                "answer_choices": [],
            })

    if not task_specs:
        raise _questionnaire_validation_error(
            "No answerable questions could be identified."
        )
    limit = min(MAX_PLANNER_TASKS, max(1, int(max_tasks or MAX_PLANNER_TASKS)))
    if len(task_specs) > limit:
        raise PlannerValidationError(
            f"The questionnaire expands to {len(task_specs)} tasks; the maximum "
            f"is {limit}. Nothing was truncated."
        )

    tasks = []
    for index, spec in enumerate(task_specs, start=1):
        label = spec["item_label"]
        section_prefix = f"{spec['section']}: " if spec["section"] else ""
        tasks.append(PlannerTask(
            task_id=f"T{index}",
            kind="question",
            title=f"{section_prefix}Question {label}"[:120],
            instruction=_questionnaire_task_instruction(**spec),
            depends_on=(),
        ))
    return tasks


def _json_object_request_kwargs(client: Any, request_kwargs: dict | None) -> dict:
    """Enable JSON-object mode only for clients that advertise support."""
    options = dict(request_kwargs or {})
    mode = str(
        getattr(client, "structured_output_mode", "prompt_json") or ""
    ).strip()
    if mode == "json_object":
        options.pop("tools", None)
        options.pop("tool_choice", None)
        options.pop("parallel_tool_calls", None)
        if options.get("final_answer_boundary"):
            # Boundary mode keeps the task schema in the prompt and validates
            # the extracted final answer locally.
            return options
        options["response_format"] = {"type": "json_object"}
    return options


def build_planner_prompt(
    request: str,
    *,
    conversation_context: str = "",
    memory_enabled: bool = False,
) -> str:
    """Build the Planner prompt without profile evidence or retrieval data."""
    clean_request = str(request or "").strip()
    if not clean_request:
        raise PlannerValidationError("The user request cannot be empty.")
    context = str(conversation_context or "").strip() if memory_enabled else ""
    if not context:
        context = "(none)"
    dependency_rule = (
        "Dependencies on earlier tasks are allowed when genuinely needed."
        if memory_enabled
        else (
            "Every task must be independently answerable and depends_on must "
            "be empty because plan memory is disabled."
        )
    )
    return (
        "Create an ordered runtime plan for the new user request.\n"
        f"Plan memory enabled: {str(bool(memory_enabled)).lower()}\n"
        f"{dependency_rule}\n"
        "Bounded prior conversation (not evidence):\n"
        f"{context}\n\n"
        "New user request:\n"
        f"{clean_request}\n\n"
        "Return only this JSON shape:\n"
        "{\n"
        '  "plan_title": "Short descriptive title",\n'
        '  "tasks": [\n'
        "    {\n"
        '      "task_id": "T1",\n'
        '      "kind": "question | task",\n'
        '      "title": "Short task title",\n'
        '      "instruction": "Self-contained downstream instruction",\n'
        '      "depends_on": []\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def parse_planner_result(
    raw_response: Any,
    *,
    memory_enabled: bool,
    max_tasks: int = MAX_PLANNER_TASKS,
) -> PlannerResult:
    """Repair and strictly validate a Planner JSON response."""
    payload = repair_json_object(raw_response)
    if not isinstance(payload, dict):
        raise PlannerValidationError("Planner output must be a JSON object.")

    plan_title = _clean_text(payload.get("plan_title"))
    if not plan_title:
        raise PlannerValidationError("plan_title must be non-empty.")

    raw_tasks = payload.get("tasks")
    limit = min(MAX_PLANNER_TASKS, max(1, int(max_tasks or MAX_PLANNER_TASKS)))
    if not isinstance(raw_tasks, list) or not 1 <= len(raw_tasks) <= limit:
        raise PlannerValidationError(
            f"Planner output must contain between 1 and {limit} tasks."
        )

    tasks: list[PlannerTask] = []
    seen_instructions: set[str] = set()
    for index, raw_task in enumerate(raw_tasks, start=1):
        if not isinstance(raw_task, dict):
            raise PlannerValidationError(f"Task {index} must be a JSON object.")
        expected_id = f"T{index}"
        task_id = _clean_text(raw_task.get("task_id"))
        if task_id != expected_id:
            raise PlannerValidationError(
                f"Task IDs must be exactly T1..TN; expected {expected_id}."
            )
        kind = _clean_text(raw_task.get("kind")).lower()
        if kind not in PLANNER_TASK_KINDS:
            raise PlannerValidationError(
                f"{task_id}.kind must be 'question' or 'task'."
            )
        title = _clean_text(raw_task.get("title"))
        instruction = _clean_text(raw_task.get("instruction"))
        if not title or not instruction:
            raise PlannerValidationError(
                f"{task_id} title and instruction must be non-empty."
            )
        instruction_key = instruction.casefold()
        if instruction_key in seen_instructions:
            raise PlannerValidationError("Task instructions must be unique.")
        seen_instructions.add(instruction_key)

        raw_dependencies = raw_task.get("depends_on", [])
        if not isinstance(raw_dependencies, list) or any(
            not isinstance(item, str) for item in raw_dependencies
        ):
            raise PlannerValidationError(f"{task_id}.depends_on must be a list.")
        dependencies = tuple(_clean_text(item) for item in raw_dependencies)
        if any(not item for item in dependencies):
            raise PlannerValidationError(
                f"{task_id}.depends_on cannot contain empty IDs."
            )
        if len(dependencies) != len(set(dependencies)):
            raise PlannerValidationError(
                f"{task_id}.depends_on cannot contain duplicates."
            )
        earlier_ids = {f"T{earlier}" for earlier in range(1, index)}
        unknown = [item for item in dependencies if item not in earlier_ids]
        if unknown:
            raise PlannerValidationError(
                f"{task_id} dependencies must reference only earlier tasks."
            )
        if not memory_enabled and dependencies:
            raise PlannerValidationError(
                "Dependencies are not allowed when plan memory is disabled."
            )
        tasks.append(
            PlannerTask(
                task_id=task_id,
                kind=kind,
                title=title,
                instruction=instruction,
                depends_on=dependencies,
            )
        )

    return PlannerResult(
        plan_title=plan_title,
        tasks=tasks,
        raw_response=str(raw_response or ""),
        attempts=1,
    )


def _planner_correction_prompt(base_prompt: str, error: Exception | str) -> str:
    return (
        f"{base_prompt}\n\n"
        "Your previous output was invalid. Correct it without answering the "
        f"request. Validation error: {_clean_text(error)}"
    )


class PlannerAgent:
    """Create a validated task plan with one malformed-output retry."""

    def __init__(self, client: Any, request_kwargs: dict | None = None):
        self.client = client
        self.request_kwargs = dict(request_kwargs or {})

    def plan(
        self,
        request: str,
        *,
        conversation_context: str = "",
        memory_enabled: bool = False,
    ) -> PlannerResult:
        deterministic_tasks = split_questionnaire_tasks(request)
        if deterministic_tasks is not None:
            sections = []
            for task in deterministic_tasks:
                section = task.instruction.partition("\n")[0]
                if section.startswith("Section: ") and section not in sections:
                    sections.append(section)
            title = (
                sections[0].removeprefix("Section: ")
                if len(sections) == 1
                else "Questionnaire"
            )
            return PlannerResult(
                plan_title=f"{title} — {len(deterministic_tasks)} questions",
                tasks=deterministic_tasks,
                raw_response="",
                attempts=0,
            )

        base_prompt = build_planner_prompt(
            request,
            conversation_context=conversation_context,
            memory_enabled=memory_enabled,
        )
        last_error: Exception | None = None
        for attempt_index in range(2):
            prompt = (
                base_prompt
                if attempt_index == 0
                else _planner_correction_prompt(
                    base_prompt,
                    last_error or "invalid JSON",
                )
            )
            try:
                raw_response = self.client.generate(
                    prompt,
                    system_message=PLANNER_SYSTEM_MESSAGE,
                    request_kwargs=_json_object_request_kwargs(
                        self.client,
                        self.request_kwargs,
                    ),
                )
            except Exception as exc:
                raise PlannerError(f"Planner LLM request failed: {exc}") from exc
            try:
                result = parse_planner_result(
                    raw_response,
                    memory_enabled=memory_enabled,
                )
                result.attempts = attempt_index + 1
                return result
            except PlannerValidationError as exc:
                last_error = exc
        raise PlannerValidationError(
            "Planner output remained invalid after one correction retry: "
            f"{last_error}"
        )


def create_runtime_master_plan(
    planner_result: PlannerResult,
    *,
    original_request: str,
    memory_enabled: bool,
    runtime_context: dict | None = None,
) -> dict[str, Any]:
    """Expand validated planner output into a JSON-compatible runtime plan."""
    clean_request = str(original_request or "").strip()
    if not clean_request:
        raise PlannerValidationError("The original request cannot be empty.")
    now = _utc_now()
    plan = {
        "schema_version": CHAT_MASTER_PLAN_SCHEMA_VERSION,
        "plan_id": f"plan_{uuid4().hex}",
        "original_request": clean_request,
        "plan_title": planner_result.plan_title,
        "status": "running",
        "memory_enabled": bool(memory_enabled),
        "current_task_index": 0,
        "created_at": now,
        "updated_at": now,
        "planner_attempts": int(planner_result.attempts),
        "tasks": [
            {
                **task.as_dict(),
                "status": "pending",
                "interaction_id": None,
                "result": None,
                "error": None,
            }
            for task in planner_result.tasks
        ],
        "last_error": None,
        "runtime_context": _json_copy(runtime_context or {}),
    }
    return _json_copy(plan)


def validate_runtime_master_plan(plan: Any) -> dict[str, Any]:
    """Validate the structural fields needed by runtime transition helpers."""
    if not isinstance(plan, dict):
        raise PlannerValidationError("Runtime master plan must be an object.")
    if plan.get("schema_version") != CHAT_MASTER_PLAN_SCHEMA_VERSION:
        raise PlannerValidationError("Unsupported runtime master-plan schema.")
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_PLANNER_TASKS:
        raise PlannerValidationError("Runtime master plan has invalid tasks.")
    cursor = plan.get("current_task_index")
    if not isinstance(cursor, int) or not 0 <= cursor <= len(tasks):
        raise PlannerValidationError("Runtime master-plan cursor is invalid.")
    for index, task in enumerate(tasks, start=1):
        if not isinstance(task, dict) or task.get("task_id") != f"T{index}":
            raise PlannerValidationError("Runtime master-plan task order is invalid.")
    return plan


def current_runtime_task(plan: dict[str, Any]) -> dict[str, Any] | None:
    validate_runtime_master_plan(plan)
    cursor = int(plan["current_task_index"])
    return plan["tasks"][cursor] if cursor < len(plan["tasks"]) else None


def mark_runtime_task_running(plan: dict[str, Any]) -> dict[str, Any]:
    task = current_runtime_task(plan)
    if task is None or plan.get("status") not in {"running", "failed"}:
        raise PlannerValidationError("No runnable task is available.")
    if task.get("status") not in {"pending", "failed"}:
        raise PlannerValidationError("The current task is not ready to run.")
    task["status"] = "running"
    task["error"] = None
    plan["status"] = "running"
    plan["last_error"] = None
    plan["updated_at"] = _utc_now()
    return plan


def complete_runtime_task(
    plan: dict[str, Any],
    *,
    task_id: str,
    result: dict[str, Any],
    interaction_id: str,
) -> dict[str, Any]:
    task = current_runtime_task(plan)
    if task is None or task.get("task_id") != task_id:
        raise PlannerValidationError("Only the current task can be completed.")
    if task.get("status") != "running":
        raise PlannerValidationError("The current task is not running.")
    task["result"] = _json_copy(result)
    task["interaction_id"] = _clean_text(interaction_id)
    task["status"] = "completed"
    task["error"] = None
    plan["current_task_index"] = int(plan["current_task_index"]) + 1
    plan["status"] = (
        "completed"
        if int(plan["current_task_index"]) >= len(plan["tasks"])
        else "running"
    )
    plan["last_error"] = None
    plan["updated_at"] = _utc_now()
    return plan


def fail_runtime_task(
    plan: dict[str, Any],
    error: Exception | str,
) -> dict[str, Any]:
    task = current_runtime_task(plan)
    if task is None:
        raise PlannerValidationError("No current task can be failed.")
    message = _clean_text(error) or "Task execution failed."
    task["status"] = "failed"
    task["error"] = message
    plan["status"] = "failed"
    plan["last_error"] = message
    plan["updated_at"] = _utc_now()
    return plan


def retry_runtime_task(plan: dict[str, Any]) -> dict[str, Any]:
    task = current_runtime_task(plan)
    if plan.get("status") != "failed" or task is None:
        raise PlannerValidationError("Only a failed current task can be retried.")
    task["status"] = "pending"
    task["error"] = None
    plan["status"] = "running"
    plan["last_error"] = None
    plan["updated_at"] = _utc_now()
    return plan


def cancel_runtime_plan(plan: dict[str, Any]) -> dict[str, Any]:
    validate_runtime_master_plan(plan)
    if plan.get("status") == "completed":
        raise PlannerValidationError("A completed plan cannot be cancelled.")
    current = current_runtime_task(plan)
    if current is not None and current.get("status") in {
        "pending",
        "running",
        "failed",
    }:
        current["status"] = "cancelled"
    plan["status"] = "cancelled"
    plan["updated_at"] = _utc_now()
    return plan


def completed_runtime_tasks(plan: dict[str, Any]) -> list[dict[str, Any]]:
    validate_runtime_master_plan(plan)
    return [
        task for task in plan["tasks"] if task.get("status") == "completed"
    ]


def render_completed_tasks_markdown(
    tasks: list[dict[str, Any]],
    *,
    include_reasoning: bool = False,
    include_cancellation: bool = False,
) -> str:
    """Deterministically render completed task records in their given order."""
    stage_labels = {
        "framing": "Framing",
        "narrowing": "Narrowing",
        "decision": "Reaching the solution",
    }
    sections: list[str] = []
    for index, task in enumerate(tasks or [], start=1):
        if not isinstance(task, dict):
            continue
        status = str(task.get("status") or "completed").strip().lower()
        if status != "completed":
            continue
        label = "Question" if task.get("kind") == "question" else "Task"
        title = _clean_text(task.get("title"))
        result = task.get("result") if isinstance(task.get("result"), dict) else {}
        response = str(result.get("response") or "").strip()
        lines = [f"### {label} {index} — {title}"]

        if include_reasoning:
            reasoning_lines: list[str] = []
            raw_steps = result.get("reasoning_steps")
            if isinstance(raw_steps, list):
                for step in raw_steps:
                    if not isinstance(step, dict):
                        continue
                    stage = str(step.get("stage") or "").strip().lower()
                    contribution = str(step.get("contribution") or "").strip()
                    stage_label = stage_labels.get(stage)
                    if not stage_label or not contribution:
                        continue
                    reasoning_lines.append(
                        f"{len(reasoning_lines) + 1}. **{stage_label}** — "
                        f"{contribution}"
                    )
            if reasoning_lines:
                lines.extend(["**Reasoning path**", *reasoning_lines])

            conclusion = str(result.get("conclusion") or "").strip()
            if conclusion:
                lines.append(f"**Solution** — {conclusion}")
            if response:
                lines.extend(["**Answer**", response])
        elif response:
            lines.append(response)

        sections.append("\n\n".join(lines))
    if include_cancellation:
        sections.append(
            "> Plan cancelled. Completed task results are shown above; "
            "remaining tasks were not run."
        )
    return "\n\n".join(sections).strip()


def render_runtime_plan_markdown(
    plan: dict[str, Any],
    *,
    include_cancellation: bool = False,
) -> str:
    """Deterministically render completed task answers in plan order."""
    validate_runtime_master_plan(plan)
    return render_completed_tasks_markdown(
        plan["tasks"],
        include_reasoning=False,
        include_cancellation=include_cancellation,
    )


def build_completed_task_context(
    plan: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return synthetic history/interactions for earlier completed plan tasks."""
    validate_runtime_master_plan(plan)
    if not bool(plan.get("memory_enabled")):
        return [], []
    history: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    for task in completed_runtime_tasks(plan):
        result = task.get("result") if isinstance(task.get("result"), dict) else {}
        instruction = str(task.get("instruction") or "").strip()
        response = str(result.get("response") or "").strip()
        if instruction:
            history.append({"role": "user", "content": instruction})
        if response:
            history.append({"role": "assistant", "content": response})
        interaction_id = str(task.get("interaction_id") or "").strip()
        if interaction_id:
            interactions.append(
                {
                    "interaction_id": interaction_id,
                    "question_text": instruction,
                    "response_text": response,
                    "interaction_points": list(
                        result.get("interaction_points") or []
                    ),
                }
            )
    return deepcopy(history), deepcopy(interactions)


__all__ = [
    "CHAT_MASTER_PLAN_SCHEMA_VERSION",
    "MAX_PLANNER_TASKS",
    "PLANNER_SYSTEM_MESSAGE",
    "PlannerAgent",
    "PlannerError",
    "PlannerResult",
    "PlannerTask",
    "PlannerValidationError",
    "build_completed_task_context",
    "build_planner_prompt",
    "cancel_runtime_plan",
    "complete_runtime_task",
    "completed_runtime_tasks",
    "create_runtime_master_plan",
    "current_runtime_task",
    "fail_runtime_task",
    "mark_runtime_task_running",
    "parse_planner_result",
    "render_completed_tasks_markdown",
    "render_runtime_plan_markdown",
    "retry_runtime_task",
    "split_questionnaire_tasks",
    "validate_runtime_master_plan",
]
