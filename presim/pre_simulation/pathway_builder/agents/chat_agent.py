"""Chat agent for pathway-grounded profile conversations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

import tiktoken

from pre_simulation.shared.json_repair import (
    REPAIR_TIERS as SHARED_REPAIR_TIERS,
    repair_json_object,
    repair_tier_direct_json as _repair_tier_direct_json,
    repair_tier_escape_control_chars as _repair_tier_escape_control_chars,
    repair_tier_extract_balanced_object as _repair_tier_extract_balanced_object,
    repair_tier_extract_fence as _repair_tier_extract_fence,
    repair_tier_extract_then_escape as _repair_tier_extract_then_escape,
)
from pre_simulation.shared.contracts.profile_variable_contract import (
    is_reserved_profile_metadata_field,
)


CHAT_MEMORY_TOKEN_LIMIT = 40_000
CHAT_MEMORY_RECENT_TAIL_TOKENS = 12_000
CHAT_MEMORY_SUMMARY_MAX_TOKENS = 6_000
CHAT_MEMORY_ENCODING_FALLBACK = "o200k_base"
CHAT_MEMORY_SUMMARY_FIELDS = (
    "conversation_purpose_and_current_situation",
    "important_facts_and_preferences",
    "key_events_and_chronology",
    "decisions_actions_and_commitments",
    "constraints_and_requirements",
    "open_questions_unresolved_tasks_and_next_steps",
    "important_entities_names_and_terminology",
    "uncertainties_conflicts_and_corrections",
)

CHAT_VALIDATION_ERROR_RESPONSE = (
    "I couldn't construct a usable structured answer for that question. "
    "Please try again."
)

CHAT_MEMORY_COMPACTION_SYSTEM_MESSAGE = (
    "You compact a long conversation into durable operational memory for a "
    "continuing chat agent. Preserve concrete facts, preferences, important "
    "events, chronology, decisions, commitments, constraints, terminology, "
    "open loops, corrections, and unresolved tensions. Remove repetition and "
    "small talk. Do not invent details. Return only valid JSON."
)


CHAT_SYSTEM_MESSAGE = (
    "Roleplay one simulated person using only the supplied PROFILE FACTS and "
    "PATHWAYS. A fact is a concrete profile value. A pathway is a durable "
    "behavioural orientation—how this person reasons, prioritises, and reacts. "
    "Speak in character and in first person where natural.\n\n"
    "For each message, explore, compare, then converge:\n"
    "1. Interpret the question, then choose only supplied V fact IDs and P "
    "pathway IDs that make a real contribution. A direct_candidate fact may "
    "answer the question by itself only when its field and value semantically "
    "contain the requested answer. A context fact may shape an inference but "
    "must not be presented as a stored direct preference.\n"
    "2. Order the chosen IDs into evidence_chain from a broad frame through "
    "genuine narrowing, context, or counterweight steps to a decision. Facts "
    "and pathways may appear in any defensible order. Topical similarity alone "
    "is insufficient. Do not repeat evidence IDs.\n"
    "3. Return one reasoning_steps item per evidence ID, in the same order. One "
    "step uses decision; multiple steps use framing, then narrowing, then "
    "decision. Each later step must say how it narrows the preceding reasoning.\n"
    "4. conclusion directly resolves the final step. interaction_points are "
    "short reusable claims actually stated in response. context_interactions "
    "may cite only materially reused prior content, using exact supplied ids and "
    "reused_points; otherwise return []. Prior interactions are context, not "
    "pathways.\n"
    "5. Compose chosen evidence into response tone, priorities, and tradeoffs. "
    "You may state selected profile values naturally, but never expose raw V/P "
    "IDs or implementation-style field assignments.\n\n"
    "Never invent evidence IDs, interaction IDs, or reused points. If no "
    "supplied evidence fits, return empty evidence_chain and reasoning_steps, "
    "plus a brief honest conclusion and response. Submit "
    "exactly one structured result and no separate prose."
)


CHAT_TOOL_SCHEMA = (
    "{\n"
    '  "evidence_chain": ["V1 | P1"],\n'
    '  "reasoning_steps": [{"evidence_id": "V1 | P1", "stage": "framing | narrowing | decision", "contribution": "string"}],\n'
    '  "conclusion": "string",\n'
    '  "context_interactions": [{"interaction_id": "string", "reused_points": ["exact string"]}],\n'
    '  "interaction_points": ["string"],\n'
    '  "response": "string"\n'
    "}"
)

CHAT_OUTPUT_TOOL_NAME = "submit_pathway_chat"
MEMORY_OUTPUT_TOOL_NAME = "submit_operational_memory"

CHAT_OUTPUT_TOOL = {
    "type": "function",
    "function": {
        "name": CHAT_OUTPUT_TOOL_NAME,
        "description": (
            "Submit the complete evidence-grounded chat result for this turn."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "evidence_chain": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "pattern": "^[VP][1-9][0-9]*$",
                    },
                },
                "reasoning_steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "evidence_id": {
                                "type": "string",
                                "pattern": "^[VP][1-9][0-9]*$",
                            },
                            "stage": {
                                "type": "string",
                                "enum": ["framing", "narrowing", "decision"],
                            },
                            "contribution": {"type": "string", "minLength": 1},
                        },
                        "required": ["evidence_id", "stage", "contribution"],
                        "additionalProperties": False,
                    },
                },
                "conclusion": {"type": "string", "minLength": 1},
                "context_interactions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "interaction_id": {"type": "string", "minLength": 1},
                            "reused_points": {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                            },
                        },
                        "required": ["interaction_id", "reused_points"],
                        "additionalProperties": False,
                    },
                },
                "interaction_points": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "response": {"type": "string", "minLength": 1},
            },
            "required": [
                "evidence_chain",
                "reasoning_steps",
                "conclusion",
                "context_interactions",
                "interaction_points",
                "response",
            ],
            "additionalProperties": False,
        },
    },
}

MEMORY_OUTPUT_TOOL = {
    "type": "function",
    "function": {
        "name": MEMORY_OUTPUT_TOOL_NAME,
        "description": (
            "Submit the replacement operational memory for an ongoing chat."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operational_summary": {
                    "type": "object",
                    "properties": {
                        field: {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                        }
                        for field in CHAT_MEMORY_SUMMARY_FIELDS
                    },
                    "required": list(CHAT_MEMORY_SUMMARY_FIELDS),
                    "additionalProperties": False,
                },
                "retained_interactions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "interaction_id": {"type": "string", "minLength": 1},
                            "reused_points": {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                            },
                        },
                        "required": ["interaction_id", "reused_points"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["operational_summary", "retained_interactions"],
            "additionalProperties": False,
        },
    },
}


def _structured_output_mode(client):
    mode = str(
        getattr(client, "structured_output_mode", "prompt_json") or ""
    ).strip()
    if mode in {"prompt_json", "json_object", "forced_tool"}:
        return mode
    return "prompt_json"


def _uses_forced_tool_output(client):
    return _structured_output_mode(client) == "forced_tool"


def _structured_request_kwargs(client, request_kwargs, output_tool):
    request_options = dict(request_kwargs or {})
    output_mode = _structured_output_mode(client)
    if output_mode == "prompt_json":
        return request_options
    if request_options.get("final_answer_boundary"):
        # Boundary mode cannot reintroduce JSON-object or forced-tool output;
        # the task schema stays in the prompt and the extracted final answer
        # is validated locally.
        request_options.pop("tools", None)
        request_options.pop("tool_choice", None)
        request_options.pop("parallel_tool_calls", None)
        request_options.pop("response_format", None)
        return request_options
    if output_mode == "json_object":
        request_options.pop("tools", None)
        request_options.pop("tool_choice", None)
        request_options.pop("parallel_tool_calls", None)
        request_options["response_format"] = {"type": "json_object"}
        return request_options
    tool_name = output_tool["function"]["name"]
    request_options.pop("response_format", None)
    request_options.update({
        "tools": [output_tool],
        "tool_choice": {
            "type": "function",
            "function": {"name": tool_name},
        },
        "parallel_tool_calls": False,
    })
    return request_options

REPAIR_TIERS = SHARED_REPAIR_TIERS


def enumerate_pathways(pathways):
    """Assign a stable 1..N pid to every distinct pathway mechanism."""
    enumerated = []
    for source_item_index, p in enumerate(pathways or []):
        kind = p.get("kind")
        if kind == "edge":
            src = str(p.get("source_var", "")).strip()
            tgt = str(p.get("target_var", "")).strip()
            mechanism = str(
                p.get("mechanism", p.get("reasoning", ""))
            ).strip()
            if not mechanism:
                continue
            enumerated.append({
                "pid": len(enumerated) + 1,
                "kind": "edge",
                "label": f"{src} <-> {tgt}",
                "reasoning": mechanism,
                "variables": [src, tgt],
                "group_size": int(p.get("group_size", 2) or 2),
                "source_item_index": source_item_index,
                "mechanism_index": 0,
            })
        elif kind == "pathway":
            variables = [str(v).strip() for v in p.get("variables", [])]
            entries = p.get("entries", [])
            if isinstance(entries, list) and entries:
                reasonings = [
                    str(entry.get("mechanism", entry.get("reasoning", ""))).strip()
                    for entry in entries
                    if isinstance(entry, dict)
                ]
            else:
                reasonings = [str(r).strip() for r in p.get("reasonings", [])]
            seen_reasonings = set()
            for mechanism_index, reasoning in enumerate(reasonings):
                normalized_reasoning = reasoning.casefold()
                if not reasoning or normalized_reasoning in seen_reasonings:
                    continue
                seen_reasonings.add(normalized_reasoning)
                enumerated.append({
                    "pid": len(enumerated) + 1,
                    "kind": "pathway",
                    "label": ", ".join(variables),
                    "reasoning": reasoning,
                    "variables": variables,
                    "group_size": int(
                        p.get("group_size", len(variables) or 3) or 3
                    ),
                    "source_item_index": source_item_index,
                    "mechanism_index": mechanism_index,
                })
    return enumerated


def format_enumerated_pathway_for_prompt(entry):
    """Return the exact pathway line supplied to the Chat LLM."""
    return (
        f"[P{int(entry['pid'])}] "
        f"({entry['kind']}, depth={int(entry['group_size'])}) "
        f"{entry['label']} :: {entry['reasoning']}"
    )


PROFILE_FACT_ROLES = {"direct_candidate", "context"}


def _json_compatible_profile_value(value):
    """Return a deterministic JSON-compatible copy of one profile value."""
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            default=str,
        )
    except (TypeError, ValueError):
        encoded = json.dumps(str(value), ensure_ascii=False)
    return json.loads(encoded)


def enumerate_profile_facts(profile):
    """Assign stable V1..VN identifiers to public profile fields."""
    facts = []
    for domain, value in dict(profile or {}).items():
        clean_domain = str(domain).strip()
        if not clean_domain or is_reserved_profile_metadata_field(clean_domain):
            continue
        facts.append({
            "fact_id": f"V{len(facts) + 1}",
            "domain": clean_domain,
            "value": _json_compatible_profile_value(value),
        })
    return facts


def format_profile_fact_for_prompt(fact):
    """Return the exact selected-profile line supplied to the Chat LLM."""
    value_text = json.dumps(
        fact.get("value"),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    return (
        f"[{fact['fact_id']}] {fact['domain']} :: {value_text} "
        f"({fact['role']})"
    )


def resolve_selected_profile_facts(profile, selected_fields):
    """Resolve selected field names locally without exposing other values."""
    selection_by_domain = {}
    for selection in selected_fields or []:
        if not isinstance(selection, dict):
            raise ChatValidationError("Selected profile fields must be objects.")
        domain = str(selection.get("domain", "")).strip()
        role = str(selection.get("role", "")).strip().casefold()
        if not domain or role not in PROFILE_FACT_ROLES:
            raise ChatValidationError("Selected profile field role is invalid.")
        if domain in selection_by_domain:
            raise ChatValidationError(f"Duplicate selected profile field: {domain}.")
        selection_by_domain[domain] = role

    resolved = []
    for fact in enumerate_profile_facts(profile):
        role = selection_by_domain.pop(fact["domain"], None)
        if role is None:
            continue
        prepared = {**fact, "role": role}
        prepared["llm_input"] = format_profile_fact_for_prompt(prepared)
        resolved.append(prepared)
    if selection_by_domain:
        unknown = sorted(selection_by_domain)[0]
        raise ChatValidationError(f"Unknown selected profile field: {unknown}.")
    return resolved


def memory(history, memory_on, max_turns=None):
    """Return model-visible chat history, with an optional legacy turn limit."""
    if not memory_on:
        return []
    if not history:
        return []
    visible_history = [
        turn
        for turn in history
        if isinstance(turn, dict) and not turn.get("ui_only", False)
    ]
    if max_turns is None:
        return visible_history
    turn_limit = max(0, int(max_turns))
    if turn_limit == 0:
        return []
    return visible_history[-turn_limit:]


def _clean_string_list(values):
    """Return a de-duplicated list of non-empty stripped strings."""
    cleaned = []
    for value in values or []:
        clean_value = str(value).strip()
        if not clean_value or clean_value in cleaned:
            continue
        cleaned.append(clean_value)
    return cleaned


def memory_interactions(interactions, memory_on, max_interactions=None):
    """Return prior temporary interaction content for the LLM."""
    if not memory_on:
        return []
    if not interactions:
        return []

    filtered = []
    for interaction in interactions or []:
        interaction_id = str(interaction.get("interaction_id", "")).strip()
        interaction_points = _clean_string_list(
            interaction.get("interaction_points", [])
        )
        if not interaction_id or not interaction_points:
            continue
        filtered.append({
            "interaction_id": interaction_id,
            "question_text": str(interaction.get("question_text", "")).strip(),
            "response_text": str(interaction.get("response_text", "")).strip(),
            "interaction_points": interaction_points,
        })
    if max_interactions is None:
        return filtered
    interaction_limit = max(0, int(max_interactions))
    if interaction_limit == 0:
        return []
    return filtered[-interaction_limit:]


def empty_chat_memory_state():
    """Return a fresh per-chat operational-memory state."""
    return {
        "summary": {},
        "compacted_interaction_count": 0,
        "compaction_count": 0,
        "estimated_tokens": 0,
        "last_compacted_at": None,
    }


def _normalise_chat_memory_state(memory_state, interaction_count):
    """Return a compatible copy of persisted operational-memory state."""
    state = empty_chat_memory_state()
    if isinstance(memory_state, dict):
        state.update(memory_state)
    state["summary"] = (
        dict(state.get("summary") or {})
        if isinstance(state.get("summary"), dict)
        else {}
    )
    state["compacted_interaction_count"] = min(
        max(0, int(state.get("compacted_interaction_count", 0) or 0)),
        max(0, int(interaction_count or 0)),
    )
    state["compaction_count"] = max(
        0,
        int(state.get("compaction_count", 0) or 0),
    )
    state["estimated_tokens"] = max(
        0,
        int(state.get("estimated_tokens", 0) or 0),
    )
    return state


@lru_cache(maxsize=32)
def _chat_memory_encoding(model_name=""):
    """Return a locally available tiktoken encoding, or None when uncached."""
    try:
        return tiktoken.encoding_for_model(str(model_name or "").strip())
    except Exception:
        try:
            return tiktoken.get_encoding(CHAT_MEMORY_ENCODING_FALLBACK)
        except Exception:
            return None


def count_chat_memory_tokens(value, model_name=""):
    """Return a stable local token estimate for text or JSON-shaped memory."""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    encoding = _chat_memory_encoding(model_name)
    if encoding is not None:
        return len(encoding.encode(text or ""))
    utf8_length = len((text or "").encode("utf-8"))
    return (utf8_length + 3) // 4


def _clean_summary_field(value):
    """Return one summary field as a de-duplicated list of strings."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return _clean_string_list(value)


def _interaction_point_map(interactions):
    """Return exact reusable points keyed by real interaction id."""
    point_map = {}
    for interaction in interactions or []:
        if not isinstance(interaction, dict):
            continue
        interaction_id = str(interaction.get("interaction_id", "")).strip()
        if not interaction_id:
            continue
        point_map[interaction_id] = set(
            _clean_string_list(interaction.get("interaction_points", []))
        )
    return point_map


def parse_operational_memory_summary(raw_response, valid_interactions):
    """Parse and validate one structured compaction response."""
    payload = repair_json_object(raw_response, tiers=REPAIR_TIERS)
    if not isinstance(payload, dict):
        raise ValueError("Compaction response was not a JSON object.")
    summary_payload = payload.get("operational_summary", payload.get("summary", {}))
    if not isinstance(summary_payload, dict):
        raise ValueError("Compaction response is missing `operational_summary`.")

    summary = {
        field: _clean_summary_field(summary_payload.get(field, []))
        for field in CHAT_MEMORY_SUMMARY_FIELDS
    }
    if not any(summary.values()):
        raise ValueError("Compaction response contains no operational memory.")

    valid_point_map = _interaction_point_map(valid_interactions)
    retained_interactions = []
    seen_interaction_ids = set()
    for raw_item in payload.get("retained_interactions", []) or []:
        if not isinstance(raw_item, dict):
            continue
        interaction_id = str(raw_item.get("interaction_id", "")).strip()
        if not interaction_id or interaction_id in seen_interaction_ids:
            continue
        valid_points = valid_point_map.get(interaction_id, set())
        retained_points = [
            point
            for point in _clean_string_list(raw_item.get("reused_points", []))
            if point in valid_points
        ]
        if not retained_points:
            continue
        retained_interactions.append({
            "interaction_id": interaction_id,
            "reused_points": retained_points,
        })
        seen_interaction_ids.add(interaction_id)
    summary["retained_interactions"] = retained_interactions
    return summary


def format_operational_memory_summary(summary):
    """Render structured operational memory for the answer prompt."""
    if not isinstance(summary, dict) or not summary:
        return "(none)"
    heading_by_field = {
        "conversation_purpose_and_current_situation": "Purpose and current situation",
        "important_facts_and_preferences": "Important facts and preferences",
        "key_events_and_chronology": "Key events and chronology",
        "decisions_actions_and_commitments": "Decisions, actions, and commitments",
        "constraints_and_requirements": "Constraints and requirements",
        "open_questions_unresolved_tasks_and_next_steps": "Open loops and next steps",
        "important_entities_names_and_terminology": "Entities and terminology",
        "uncertainties_conflicts_and_corrections": "Uncertainties and corrections",
    }
    sections = []
    for field in CHAT_MEMORY_SUMMARY_FIELDS:
        values = _clean_summary_field(summary.get(field, []))
        if values:
            sections.append(
                f"### {heading_by_field[field]}\n"
                + "\n".join(f"- {value}" for value in values)
            )
    return "\n\n".join(sections) if sections else "(none)"


def _retained_summary_interactions(summary):
    """Project retained summary references into prior-interaction records."""
    records = []
    if not isinstance(summary, dict):
        return records
    for item in summary.get("retained_interactions", []) or []:
        if not isinstance(item, dict):
            continue
        interaction_id = str(item.get("interaction_id", "")).strip()
        points = _clean_string_list(item.get("reused_points", []))
        if interaction_id and points:
            records.append({
                "interaction_id": interaction_id,
                "question_text": "",
                "response_text": "",
                "interaction_points": points,
                "from_compacted_memory": True,
            })
    return records


def _history_from_interactions(interactions):
    """Return exact user/assistant turns represented by interaction records."""
    turns = []
    for interaction in interactions or []:
        if not isinstance(interaction, dict):
            continue
        interaction_id = str(interaction.get("interaction_id", "")).strip()
        question_text = str(interaction.get("question_text", "") or "").strip()
        response_text = str(interaction.get("response_text", "") or "").strip()
        if question_text:
            turns.append({
                "role": "user",
                "content": question_text,
                "interaction_id": interaction_id,
            })
        if response_text:
            turns.append({
                "role": "assistant",
                "content": response_text,
                "interaction_id": interaction_id,
            })
    return turns


def _render_history_text(history):
    lines = []
    for turn in memory(history, True):
        role = str(turn.get("role", "user")).strip() or "user"
        content = str(turn.get("content", "") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(none)"


def _render_prior_interactions_text(prior_interactions):
    blocks = []
    for item in prior_interactions or []:
        interaction_id = str(item.get("interaction_id", "")).strip()
        points = _clean_string_list(item.get("interaction_points", []))
        if not interaction_id or not points:
            continue
        points_text = "\n".join(f"- {point}" for point in points)
        if item.get("from_compacted_memory"):
            blocks.append(
                f"{interaction_id} (retained from compacted memory)\n"
                f"Reusable interaction points:\n{points_text}"
            )
            continue
        blocks.append(
            f"{interaction_id}\n"
            f"Question: {str(item.get('question_text', '')).strip() or '(none)'}\n"
            f"Response: {str(item.get('response_text', '')).strip() or '(none)'}\n"
            f"Reusable interaction points:\n{points_text}"
        )
    return "\n".join(blocks) if blocks else "(none)"


def _conversation_memory_text(summary, history, prior_interactions):
    """Return exactly the conversation-memory sections used for accounting."""
    return (
        "## Compacted operational memory\n"
        f"{format_operational_memory_summary(summary)}\n\n"
        "## Prior temporary interaction content\n"
        f"{_render_prior_interactions_text(prior_interactions)}\n\n"
        "## Prior conversation\n"
        f"{_render_history_text(history)}"
    )


def _memory_context_for_records(summary, records, model_name):
    history = _history_from_interactions(records)
    prior_interactions = (
        _retained_summary_interactions(summary)
        + memory_interactions(records, True)
    )
    token_count = count_chat_memory_tokens(
        _conversation_memory_text(summary, history, prior_interactions),
        model_name,
    )
    return history, prior_interactions, token_count


def _select_recent_records(records, summary, model_name, token_target):
    """Return the newest raw records fitting a target conversation budget."""
    selected = []
    for record in reversed(list(records or [])):
        candidate = [record] + selected
        _, _, candidate_tokens = _memory_context_for_records(
            summary,
            candidate,
            model_name,
        )
        if candidate_tokens > int(token_target):
            break
        selected = candidate
    return selected


def _truncate_text_to_tokens(text, max_tokens, model_name):
    """Return head-and-tail text clipped to an estimated token allowance."""
    text = str(text or "")
    max_tokens = max(0, int(max_tokens or 0))
    encoding = _chat_memory_encoding(model_name)
    if encoding is None:
        max_characters = max_tokens * 4
        if len(text) <= max_characters:
            return text
        if max_characters <= 0:
            return ""
        marker = "\n[… earlier content clipped for memory budget …]\n"
        content_allowance = max(0, max_characters - len(marker))
        head_count = (content_allowance + 1) // 2
        tail_count = content_allowance // 2
        return text[:head_count] + marker + (text[-tail_count:] if tail_count else "")
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text
    if max_tokens <= 0:
        return ""
    marker = "\n[… earlier content clipped for memory budget …]\n"
    marker_tokens = encoding.encode(marker)
    content_allowance = max(0, max_tokens - len(marker_tokens))
    head_count = (content_allowance + 1) // 2
    tail_count = content_allowance // 2
    clipped_tokens = tokens[:head_count] + marker_tokens
    if tail_count:
        clipped_tokens += tokens[-tail_count:]
    return encoding.decode(clipped_tokens)


def _clip_latest_record_to_budget(record, summary, model_name, token_limit):
    """Return a prompt-only clipped copy of one oversized recent interaction."""
    if not isinstance(record, dict):
        return None
    allowance = max(16, int(token_limit) // 6)
    while allowance >= 16:
        clipped = dict(record)
        clipped["question_text"] = _truncate_text_to_tokens(
            record.get("question_text", ""),
            allowance,
            model_name,
        )
        clipped["response_text"] = _truncate_text_to_tokens(
            record.get("response_text", ""),
            allowance * 2,
            model_name,
        )
        clipped["interaction_points"] = [
            _truncate_text_to_tokens(point, min(64, allowance), model_name)
            for point in _clean_string_list(record.get("interaction_points", []))[:4]
        ]
        _, _, clipped_tokens = _memory_context_for_records(
            summary,
            [clipped],
            model_name,
        )
        if clipped_tokens <= int(token_limit):
            return clipped
        allowance //= 2
    return None


def _build_chat_memory_compaction_prompt(
    previous_summary,
    compacted_records,
    *,
    use_tool_output=False,
):
    """Build the recursive operational-memory compaction prompt."""
    output_shape = {
        "operational_summary": {
            field: ["concise durable item"]
            for field in CHAT_MEMORY_SUMMARY_FIELDS
        },
        "retained_interactions": [
            {
                "interaction_id": "exact q id",
                "reused_points": ["exact interaction point worth retaining"],
            }
        ],
    }
    output_instructions = (
        "Submit the complete replacement memory through the required "
        f"{MEMORY_OUTPUT_TOOL_NAME} tool."
        if use_tool_output
        else (
            "## Required JSON shape\n"
            f"{json.dumps(output_shape, ensure_ascii=False, indent=2)}\n\n"
            "Return only the JSON object. Include every operational_summary "
            "field; use an empty list when a category has no durable content."
        )
    )
    return (
        "Compact the prior operational memory and the newly archived chat "
        "interactions into one replacement operational memory. Preserve event "
        "order where it matters. Retain interaction references only when their "
        "exact reusable points are likely to materially shape future answers. "
        "Never invent an interaction id or rewrite a reusable point.\n\n"
        "## Previous operational memory\n"
        f"{json.dumps(previous_summary or {}, ensure_ascii=False, indent=2)}\n\n"
        "## Newly archived interactions\n"
        f"{json.dumps(list(compacted_records or []), ensure_ascii=False, indent=2)}\n\n"
        f"{output_instructions}"
    )


def _run_chat_memory_compaction(
    client,
    previous_summary,
    compacted_records,
    all_interactions,
    request_kwargs,
    survey_context=None,
):
    """Call the configured chat model and return validated operational memory."""
    compaction_kwargs = dict(request_kwargs or {})
    compaction_kwargs["temperature"] = 0.1
    compaction_kwargs["max_tokens"] = CHAT_MEMORY_SUMMARY_MAX_TOKENS
    compaction_kwargs.pop("stop", None)
    from pre_simulation.pathway_builder.survey.prompts import is_current
    if is_current(survey_context):
        from pre_simulation.pathway_builder.survey.prompts import SUMMARY_SYSTEM, summary_prompt
        from pre_simulation.pathway_builder.survey.contracts import validate_schema
        from pre_simulation.pathway_builder.survey.json_io import call_json
        from pre_simulation.pathway_builder.llm.preview_context import preview_role
        def validate_summary(data):
            validate_schema(data, MEMORY_OUTPUT_TOOL["function"]["parameters"], "memory summary")
            point_map = _interaction_point_map(all_interactions)
            seen = set()
            for item in data["retained_interactions"]:
                iid, points = item["interaction_id"], item["reused_points"]
                if iid in seen or iid not in point_map or not points or len(points) != len(set(points)) or any(p not in point_map[iid] for p in points):
                    raise ValueError("Memory summary references must be distinct, supplied interactions and exact points.")
                seen.add(iid)
            return parse_operational_memory_summary(data, all_interactions)
        with preview_role("memory_summary"):
            return call_json(client, summary_prompt(previous_summary, compacted_records, survey_context, MEMORY_OUTPUT_TOOL, False),
                             system_message=SUMMARY_SYSTEM, request_kwargs=compaction_kwargs,
                             validate=validate_summary, stage="memory_summary")
    compaction_kwargs = _structured_request_kwargs(
        client,
        compaction_kwargs,
        MEMORY_OUTPUT_TOOL,
    )
    if survey_context is None:
        prompt = _build_chat_memory_compaction_prompt(
            previous_summary, compacted_records, use_tool_output=_uses_forced_tool_output(client))
        system_message = CHAT_MEMORY_COMPACTION_SYSTEM_MESSAGE
    else:
        from pre_simulation.pathway_builder.survey.prompts import SUMMARY_SYSTEM, summary_prompt
        prompt = summary_prompt(previous_summary, compacted_records, survey_context,
                                MEMORY_OUTPUT_TOOL, _uses_forced_tool_output(client))
        system_message = SUMMARY_SYSTEM
    from pre_simulation.pathway_builder.llm.preview_context import preview_role
    with preview_role("memory_summary"):
        raw_summary = client.generate(prompt, system_message=system_message,
                                      request_kwargs=compaction_kwargs)
    return parse_operational_memory_summary(raw_summary, all_interactions)


def prepare_chat_memory(
    history,
    interactions,
    memory_state,
    memory_on,
    client,
    model_name,
    request_kwargs=None,
    token_limit=CHAT_MEMORY_TOKEN_LIMIT,
    recent_tail_tokens=CHAT_MEMORY_RECENT_TAIL_TOKENS,
    survey_context=None,
):
    """Return token-bounded answer context and updated recursive memory state."""
    all_interactions = [
        item for item in interactions or [] if isinstance(item, dict)
    ]
    state = _normalise_chat_memory_state(memory_state, len(all_interactions))
    result = {
        "history": [],
        "prior_interactions": [],
        "operational_summary": {},
        "memory_state": state,
        "token_count": 0,
        "compacted": False,
        "compaction_failed": False,
    }
    if not memory_on:
        return result

    compacted_count = state["compacted_interaction_count"]
    raw_records = all_interactions[compacted_count:]
    summary = state.get("summary", {})
    forwarded_history, prior_interactions, token_count = _memory_context_for_records(
        summary,
        raw_records,
        model_name,
    )

    if token_count > int(token_limit):
        recent_records = _select_recent_records(
            raw_records,
            summary,
            model_name,
            recent_tail_tokens,
        )
        compact_record_count = len(raw_records) - len(recent_records)
        if compact_record_count == 0 and raw_records:
            compact_record_count = 1
            recent_records = raw_records[1:]
        compacted_records = raw_records[:compact_record_count]
        try:
            replacement_summary = _run_chat_memory_compaction(
                client,
                summary,
                compacted_records,
                all_interactions,
                request_kwargs,
                **({"survey_context": survey_context} if survey_context is not None else {}),
            )
        except Exception:
            result["compaction_failed"] = True
            recent_records = _select_recent_records(
                raw_records,
                summary,
                model_name,
                token_limit,
            )
            if not recent_records and raw_records:
                clipped_record = _clip_latest_record_to_budget(
                    raw_records[-1],
                    summary,
                    model_name,
                    token_limit,
                )
                if clipped_record is not None:
                    recent_records = [clipped_record]
        else:
            summary = replacement_summary
            state["summary"] = replacement_summary
            state["compacted_interaction_count"] += compact_record_count
            state["compaction_count"] += 1
            state["last_compacted_at"] = datetime.now().isoformat(
                timespec="seconds"
            )
            result["compacted"] = True
            recent_records = all_interactions[
                state["compacted_interaction_count"]:
            ]

        forwarded_history, prior_interactions, token_count = (
            _memory_context_for_records(
                summary,
                recent_records,
                model_name,
            )
        )

    state["estimated_tokens"] = token_count
    result.update({
        "history": forwarded_history,
        "prior_interactions": prior_interactions,
        "operational_summary": summary,
        "memory_state": state,
        "token_count": token_count,
    })
    return result


def repair(raw_text):
    """Return the first successfully repaired JSON object, or None."""
    return repair_json_object(raw_text, tiers=REPAIR_TIERS)


class ChatValidationError(ValueError):
    """Raised when a detailed chat response violates the pathway contract."""


@dataclass
class ChatResult:
    """Normalized detailed result for one pathway-grounded chat turn."""

    activated_pathway_ids: list[int] = field(default_factory=list)
    pathway_chain: list[int] = field(default_factory=list)
    used_profile_fact_ids: list[str] = field(default_factory=list)
    evidence_chain: list[str] = field(default_factory=list)
    candidate_pathways: list[dict] = field(default_factory=list)
    context_interactions: list[dict] = field(default_factory=list)
    interaction_points: list[str] = field(default_factory=list)
    response: str = ""
    reasoning_steps: list[dict] = field(default_factory=list)
    conclusion: str = ""
    valid: bool = True
    validation_error: str = ""

    def as_legacy_tuple(self):
        """Return the historical five-value chat result shape."""
        return (
            self.activated_pathway_ids,
            self.pathway_chain,
            self.context_interactions,
            self.interaction_points,
            self.response,
        )


def _chat_payload_value(data, parameters, key, default):
    """Read one tool field from the top level or nested parameters."""
    return data.get(key, parameters.get(key, default))


def _normalised_pid_list(value, *, valid_pids):
    """Return valid unique pathway IDs, silently discarding bad metadata."""
    if not isinstance(value, list):
        return []
    cleaned = []
    for raw_pid in value:
        if isinstance(raw_pid, bool):
            continue
        try:
            pid = int(raw_pid)
        except (TypeError, ValueError):
            continue
        if pid in valid_pids and pid not in cleaned:
            cleaned.append(pid)
    return cleaned


def _normalise_evidence_id(value):
    """Return canonical V/P evidence syntax or an empty string."""
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return f"P{value}" if value > 0 else ""
    clean_value = str(value or "").strip().upper()
    if re.fullmatch(r"[VP][1-9][0-9]*", clean_value):
        return clean_value
    return ""


def _normalised_evidence_chain(value, *, valid_evidence_ids):
    """Return known unique V/P evidence IDs in their first-seen order."""
    if not isinstance(value, list):
        return []
    cleaned = []
    for raw_evidence_id in value:
        evidence_id = _normalise_evidence_id(raw_evidence_id)
        if evidence_id in valid_evidence_ids and evidence_id not in cleaned:
            cleaned.append(evidence_id)
    return cleaned


def _normalised_legacy_evidence_chain(data, parameters, valid_pids):
    """Choose the ordered legacy pathway list and translate it to P IDs."""
    pathway_chain = _normalised_pid_list(
        _chat_payload_value(data, parameters, "pathway_chain", None),
        valid_pids=valid_pids,
    )
    if not pathway_chain:
        pathway_chain = _normalised_pid_list(
            _chat_payload_value(
                data,
                parameters,
                "activated_pathway_ids",
                None,
            ),
            valid_pids=valid_pids,
        )
    return [f"P{pid}" for pid in pathway_chain]


def _reasoning_stages(step_count):
    """Return canonical presentation stages for a normalized trace."""
    if step_count <= 0:
        return []
    if step_count == 1:
        return ["decision"]
    return ["framing"] + (["narrowing"] * (step_count - 2)) + ["decision"]


def _normalised_reasoning_steps(raw_steps, evidence_chain, *, legacy=False):
    """Return usable reasoning contributions ordered by the evidence chain."""
    if not isinstance(raw_steps, list) or not evidence_chain:
        return []

    evidence_set = set(evidence_chain)
    contribution_by_id = {}
    for raw_step in raw_steps:
        if not isinstance(raw_step, dict):
            continue
        raw_evidence_id = (
            raw_step.get("pid")
            if legacy
            else raw_step.get("evidence_id", raw_step.get("pid"))
        )
        evidence_id = _normalise_evidence_id(raw_evidence_id)
        contribution = raw_step.get("contribution")
        if (
            evidence_id not in evidence_set
            or evidence_id in contribution_by_id
            or not isinstance(contribution, str)
            or not contribution.strip()
        ):
            continue
        contribution_by_id[evidence_id] = contribution.strip()

    ordered = [
        (evidence_id, contribution_by_id[evidence_id])
        for evidence_id in evidence_chain
        if evidence_id in contribution_by_id
    ]
    reasoning_steps = []
    for (evidence_id, contribution), stage in zip(
        ordered,
        _reasoning_stages(len(ordered)),
    ):
        step_payload = {
            "stage": stage,
            "contribution": contribution,
        }
        if legacy:
            step_payload["pid"] = int(evidence_id[1:])
        else:
            step_payload["evidence_id"] = evidence_id
            if evidence_id.startswith("P"):
                step_payload["pid"] = int(evidence_id[1:])
        reasoning_steps.append(step_payload)
    return reasoning_steps


def _synthesized_candidate_pathways(reasoning_steps):
    """Return selected-only compatibility metadata for direct-chain responses."""
    candidates = []
    for step in reasoning_steps:
        if "pid" not in step:
            continue
        stage = step.get("stage")
        if stage == "framing":
            role = "framing"
        elif stage == "decision":
            role = "decision"
        else:
            role = "context"
        candidates.append({
            "pid": step["pid"],
            "role": role,
            "disposition": "selected",
            "assessment": step["contribution"],
        })
    return candidates


def _validated_context_interactions(raw_items, valid_interactions):
    """Return context citations limited to exact known interaction points."""
    valid_interaction_map = {}
    if isinstance(valid_interactions, dict):
        source_items = valid_interactions.items()
    else:
        source_items = ((item, []) for item in (valid_interactions or set()))
    for interaction_id, interaction_points in source_items:
        clean_id = str(interaction_id).strip()
        if clean_id:
            valid_interaction_map[clean_id] = set(
                _clean_string_list(interaction_points)
            )

    if not isinstance(raw_items, list):
        return []
    context_by_id = {}
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        interaction_id = str(raw_item.get("interaction_id", "")).strip()
        valid_points = valid_interaction_map.get(interaction_id)
        if valid_points is None:
            continue
        reused_points = [
            point
            for point in _clean_string_list(raw_item.get("reused_points", []))
            if point in valid_points
        ]
        if not reused_points:
            continue
        bucket = context_by_id.setdefault(
            interaction_id,
            {"interaction_id": interaction_id, "reused_points": []},
        )
        for point in reused_points:
            if point not in bucket["reused_points"]:
                bucket["reused_points"].append(point)
    return list(context_by_id.values())


def _parse_chat_result(
    raw_response,
    valid_pids,
    valid_interactions=None,
    valid_profile_fact_ids=None,
):
    """Parse a response and normalize optional evidence presentation metadata."""
    data = repair((raw_response or "").strip())
    if not isinstance(data, dict):
        raise ChatValidationError("Response was not a valid JSON object.")
    parameters = (
        data.get("parameters", {})
        if isinstance(data.get("parameters"), dict)
        else {}
    )

    valid_profile_fact_ids = set(valid_profile_fact_ids or [])
    valid_evidence_ids = {
        *(f"P{pid}" for pid in valid_pids),
        *valid_profile_fact_ids,
    }
    has_evidence_chain = (
        "evidence_chain" in data or "evidence_chain" in parameters
    )
    if has_evidence_chain:
        raw_evidence_chain = _chat_payload_value(
            data,
            parameters,
            "evidence_chain",
            None,
        )
        evidence_chain = _normalised_evidence_chain(
            raw_evidence_chain,
            valid_evidence_ids=valid_evidence_ids,
        )
        if not isinstance(raw_evidence_chain, list):
            evidence_chain = _normalised_legacy_evidence_chain(
                data,
                parameters,
                valid_pids,
            )
    else:
        evidence_chain = _normalised_legacy_evidence_chain(
            data,
            parameters,
            valid_pids,
        )

    pathway_chain = [
        int(evidence_id[1:])
        for evidence_id in evidence_chain
        if evidence_id.startswith("P")
    ]
    activated_ids = list(pathway_chain)
    used_profile_fact_ids = [
        evidence_id
        for evidence_id in evidence_chain
        if evidence_id.startswith("V")
    ]
    raw_steps = _chat_payload_value(data, parameters, "reasoning_steps", None)
    reasoning_steps = _normalised_reasoning_steps(
        raw_steps,
        evidence_chain,
        legacy=not has_evidence_chain,
    )
    candidate_pathways = _synthesized_candidate_pathways(reasoning_steps)

    raw_conclusion = _chat_payload_value(data, parameters, "conclusion", "")
    raw_response_text = _chat_payload_value(data, parameters, "response", "")
    conclusion = raw_conclusion.strip() if isinstance(raw_conclusion, str) else ""
    response = (
        raw_response_text.strip()
        if isinstance(raw_response_text, str)
        else ""
    )
    if not response and not conclusion:
        raise ChatValidationError(
            "Structured response must contain a usable response or conclusion."
        )
    response = response or conclusion
    conclusion = conclusion or response

    context_interactions = _validated_context_interactions(
        _chat_payload_value(data, parameters, "context_interactions", []),
        valid_interactions,
    )
    interaction_points_raw = _chat_payload_value(
        data, parameters, "interaction_points", []
    )
    interaction_points = _clean_string_list(
        interaction_points_raw if isinstance(interaction_points_raw, list) else []
    )
    return ChatResult(
        activated_pathway_ids=activated_ids,
        pathway_chain=pathway_chain,
        used_profile_fact_ids=used_profile_fact_ids,
        evidence_chain=evidence_chain,
        candidate_pathways=candidate_pathways,
        context_interactions=context_interactions,
        interaction_points=interaction_points,
        response=response,
        reasoning_steps=reasoning_steps,
        conclusion=conclusion,
    )


def _failed_chat_result(validation_error):
    """Return a controlled result after repeated validation failure."""
    return ChatResult(
        response=CHAT_VALIDATION_ERROR_RESPONSE,
        valid=False,
        validation_error=str(validation_error or "Invalid chat response."),
    )


def _parse_chat_tool(
    raw_response,
    valid_pids,
    valid_interactions=None,
    valid_profile_fact_ids=None,
):
    """Return the legacy tuple through the shared result normalizer."""
    text = (raw_response or "").strip()
    if not text:
        return [], [], [], [], ""

    try:
        return _parse_chat_result(
            text,
            valid_pids,
            valid_interactions,
            valid_profile_fact_ids=valid_profile_fact_ids,
        ).as_legacy_tuple()
    except ChatValidationError:
        # Preserve the historical compatibility behavior for callers of the
        # five-value API. Planned-task execution uses ``answer_detailed`` and
        # still requires a recoverable structured object.
        data = repair(text)
        if not isinstance(data, dict):
            return [], [], [], [], text
        parameters = (
            data.get("parameters", {})
            if isinstance(data.get("parameters"), dict)
            else {}
        )
        response = _chat_payload_value(data, parameters, "response", "")
        return (
            [],
            [],
            [],
            [],
            response.strip() if isinstance(response, str) else "",
        )


def _prepared_enumerated_pathways(pathways, enumerated_pathways=None):
    """Return validated stable entries or enumerate the legacy raw pathspace."""
    if enumerated_pathways is None:
        return enumerate_pathways(pathways)
    if not isinstance(enumerated_pathways, (list, tuple)):
        raise ChatValidationError("enumerated_pathways must be a list.")
    prepared = []
    seen_pids = set()
    for raw_entry in enumerated_pathways:
        if not isinstance(raw_entry, dict):
            raise ChatValidationError(
                "Every prepared pathway must be an object."
            )
        raw_pid = raw_entry.get("pid")
        if isinstance(raw_pid, bool) or not isinstance(raw_pid, int):
            raise ChatValidationError(
                "Every prepared pathway requires an integer pid."
            )
        pid = raw_pid
        if pid <= 0 or pid in seen_pids:
            raise ChatValidationError(
                "Prepared pathway pids must be unique positive integers."
            )
        reasoning = str(raw_entry.get("reasoning", "")).strip()
        if not reasoning:
            raise ChatValidationError(
                f"Prepared pathway {pid} has no mechanism text."
            )
        variables = [
            str(variable).strip()
            for variable in raw_entry.get("variables", []) or []
            if str(variable).strip()
        ]
        prepared.append({
            "pid": pid,
            "kind": str(raw_entry.get("kind", "pathway") or "pathway"),
            "label": str(raw_entry.get("label", "")).strip(),
            "reasoning": reasoning,
            "variables": variables,
            "group_size": int(raw_entry.get("group_size", len(variables)) or 0),
            "source_item_index": int(raw_entry.get("source_item_index", -1) or 0),
            "mechanism_index": int(raw_entry.get("mechanism_index", 0) or 0),
        })
        seen_pids.add(pid)
    return prepared


def _prepared_profile_facts(profile_facts):
    """Validate selected V facts before including them in a chat prompt."""
    prepared = []
    seen_ids = set()
    seen_domains = set()
    for raw_fact in profile_facts or []:
        if not isinstance(raw_fact, dict):
            raise ChatValidationError("Every selected profile fact must be an object.")
        fact_id = _normalise_evidence_id(raw_fact.get("fact_id"))
        if not fact_id.startswith("V") or fact_id in seen_ids:
            raise ChatValidationError(
                "Profile fact IDs must be unique V-prefixed identifiers."
            )
        domain = str(raw_fact.get("domain", "")).strip()
        role = str(raw_fact.get("role", "")).strip().casefold()
        if not domain or domain in seen_domains:
            raise ChatValidationError(
                "Profile fact domains must be unique and non-empty."
            )
        if role not in PROFILE_FACT_ROLES:
            raise ChatValidationError(f"Profile fact {fact_id} has an invalid role.")
        fact = {
            "fact_id": fact_id,
            "domain": domain,
            "value": _json_compatible_profile_value(raw_fact.get("value")),
            "role": role,
        }
        fact["llm_input"] = format_profile_fact_for_prompt(fact)
        prepared.append(fact)
        seen_ids.add(fact_id)
        seen_domains.add(domain)
    return prepared


class ChatAgent:
    """Answer chat turns from durable pathway items."""

    def __init__(self, client, request_kwargs=None):
        self.client = client
        self.request_kwargs = dict(request_kwargs or {})

    def answer(
        self,
        pathways,
        user_message,
        history,
        prior_interactions,
        operational_summary=None,
        *,
        enumerated_pathways=None,
        profile_facts=None,
    ):
        """Answer one user message and return chat metadata plus response text."""
        enumerated = _prepared_enumerated_pathways(
            pathways,
            enumerated_pathways,
        )
        prepared_facts = _prepared_profile_facts(profile_facts)
        valid_pids = {e["pid"] for e in enumerated}
        valid_interactions = {}
        for item in prior_interactions or []:
            interaction_id = str(item.get("interaction_id", "")).strip()
            interaction_points = _clean_string_list(item.get("interaction_points", []))
            if not interaction_id or not interaction_points:
                continue
            valid_interactions[interaction_id] = interaction_points

        prompt = _build_chat_prompt(
            enumerated,
            user_message,
            history,
            prior_interactions,
            operational_summary=operational_summary,
            use_tool_output=_uses_forced_tool_output(self.client),
            profile_facts=prepared_facts,
        )
        raw_response = self.client.generate(
            prompt,
            system_message=CHAT_SYSTEM_MESSAGE,
            request_kwargs=_structured_request_kwargs(
                self.client,
                self.request_kwargs,
                CHAT_OUTPUT_TOOL,
            ),
        )
        return _parse_chat_tool(
            raw_response,
            valid_pids,
            valid_interactions,
            valid_profile_fact_ids={
                fact["fact_id"] for fact in prepared_facts
            },
        )

    def answer_detailed(
        self,
        pathways,
        user_message,
        history,
        prior_interactions,
        operational_summary=None,
        *,
        enumerated_pathways=None,
        profile_facts=None,
        survey_question=None,
        survey_context=None,
    ):
        """Return a normalized result, retrying one unusable response."""
        enumerated = _prepared_enumerated_pathways(
            pathways,
            enumerated_pathways,
        )
        prepared_facts = _prepared_profile_facts(profile_facts)
        valid_pids = {entry["pid"] for entry in enumerated}
        valid_interactions = {}
        for item in prior_interactions or []:
            interaction_id = str(item.get("interaction_id", "")).strip()
            interaction_points = _clean_string_list(
                item.get("interaction_points", [])
            )
            if interaction_id and interaction_points:
                valid_interactions[interaction_id] = interaction_points

        if survey_context is None:
            base_prompt = _build_chat_prompt(
                enumerated,
                user_message,
                history,
                prior_interactions,
                operational_summary=operational_summary,
                use_tool_output=_uses_forced_tool_output(self.client),
                profile_facts=prepared_facts,
            )
            output_tool = CHAT_OUTPUT_TOOL
            system_message = CHAT_SYSTEM_MESSAGE
            if survey_question is not None:
                from pre_simulation.pathway_builder.survey.answers import survey_output_tool
                output_tool = survey_output_tool(survey_question)
                system_message += (
                    "\nThis is a survey. Return the exact survey schema, including question_id, "
                    "answer_status, selected_option_ids, and answer_text. For choice questions "
                    "select valid option IDs and leave answer_text empty. For free text use "
                    "answer_text and no option IDs. If you cannot answer, use unable_to_answer, "
                    "empty answer fields, and explain in response. Do not guess missing evidence. "
                    "The survey schema below supersedes the generic chat schema in the prompt.\n"
                    + json.dumps(output_tool["function"]["parameters"], ensure_ascii=False)
                )
                base_prompt += "\nSurvey question contract:\n" + json.dumps(survey_question, ensure_ascii=False)
                base_prompt = base_prompt.replace(CHAT_OUTPUT_TOOL_NAME, output_tool["function"]["name"])
        else:
            from pre_simulation.pathway_builder.survey.answers import survey_output_tool
            from pre_simulation.pathway_builder.survey.prompts import (
                RESPONDER_SYSTEM, memory_payload, responder_prompt,
            )
            if survey_question is None:
                raise ChatValidationError("Survey prompt context requires a current question")
            output_tool = survey_output_tool(survey_question)
            system_message = RESPONDER_SYSTEM
            base_prompt = responder_prompt(
                survey_question, survey_context,
                memory_payload(history, prior_interactions, operational_summary),
                prepared_facts, enumerated, output_tool, _uses_forced_tool_output(self.client),
            )
        from pre_simulation.pathway_builder.survey.prompts import is_current
        if is_current(survey_context):
            from pre_simulation.pathway_builder.survey.json_io import call_json
            from pre_simulation.pathway_builder.survey.answers import parse_survey_result
            try:
                return call_json(self.client, base_prompt, system_message=system_message,
                    request_kwargs=self.request_kwargs, stage="responder",
                    validate=lambda data: parse_survey_result(data, survey_question, valid_pids,
                        valid_interactions, {fact["fact_id"] for fact in prepared_facts}))
            except ValueError as exc:
                return _failed_chat_result(exc)
        structured_request_kwargs = _structured_request_kwargs(
            self.client,
            self.request_kwargs,
            output_tool,
        )
        last_error = None
        for attempt_index in range(2):
            prompt = base_prompt
            if attempt_index:
                prompt = _build_chat_correction_prompt(
                    base_prompt,
                    last_error,
                    use_tool_output=_uses_forced_tool_output(self.client),
                )
                if survey_question is not None:
                    prompt = prompt.replace(CHAT_OUTPUT_TOOL_NAME, output_tool["function"]["name"])
            raw_response = self.client.generate(
                prompt,
                system_message=system_message,
                request_kwargs=structured_request_kwargs,
            )
            try:
                if survey_question is not None:
                    from pre_simulation.pathway_builder.survey.answers import parse_survey_result
                    return parse_survey_result(raw_response, survey_question, valid_pids,
                                               valid_interactions, {fact["fact_id"] for fact in prepared_facts})
                return _parse_chat_result(
                    raw_response,
                    valid_pids,
                    valid_interactions,
                    valid_profile_fact_ids={
                        fact["fact_id"] for fact in prepared_facts
                    },
                )
            except ChatValidationError as exc:
                last_error = exc
        return _failed_chat_result(last_error)


def _build_chat_correction_prompt(
    base_prompt,
    validation_error,
    *,
    use_tool_output=False,
):
    """Append a compact contract correction for the single retry."""
    retry_instruction = (
        f"Submit a completely new {CHAT_OUTPUT_TOOL_NAME} tool call."
        if use_tool_output
        else "Return a completely new JSON object."
    )
    return (
        f"{base_prompt}\n\n"
        "## Required correction\n"
        f"Previous result: {str(validation_error or 'invalid structured response')}\n"
        f"{retry_instruction} Correct that validation error while preserving the "
        "contract above."
    )


def _build_chat_prompt(
    enumerated,
    user_message,
    history,
    prior_interactions,
    operational_summary=None,
    use_tool_output=False,
    profile_facts=None,
):
    """Build the pathway-grounded chat prompt."""
    if enumerated:
        pathways_text = "\n".join(
            format_enumerated_pathway_for_prompt(entry)
            for entry in enumerated
        )
    else:
        pathways_text = "(no pathways available for this agent)"
    if profile_facts:
        profile_facts_text = "\n".join(
            format_profile_fact_for_prompt(fact)
            for fact in profile_facts
        )
    else:
        profile_facts_text = "(no profile facts selected for this question)"

    history_text = _render_history_text(history)
    prior_interactions_text = _render_prior_interactions_text(prior_interactions)
    operational_summary_text = format_operational_memory_summary(
        operational_summary
    )

    output_instructions = (
        "Submit exactly one call to the required "
        f"{CHAT_OUTPUT_TOOL_NAME} tool. Put the complete structured result in "
        "its arguments; do not emit a separate prose response."
        if use_tool_output
        else (
            "Return exactly one JSON object. If the response needs paragraph "
            "breaks, keep them inside valid JSON string content.\n\n"
            "## Tool calling schema\n"
            f"{CHAT_TOOL_SCHEMA}\n\n"
            "Return ONLY valid JSON matching the schema above."
        )
    )
    return (
        "## Selected profile facts\n"
        "[Vn] field :: exact value (direct_candidate | context). A direct "
        "candidate is decisive only if it semantically contains the requested "
        "answer; context may shape an inference but is not a stored answer.\n"
        f"{profile_facts_text}\n\n"
        "## Pathways\n"
        "[Pn] (kind, depth) variable labels :: latent driver. Labels identify "
        "pathways, not persona facts; depth does not determine chain order.\n"
        f"{pathways_text}\n\n"
        "## Operational memory (older context)\n"
        f"{operational_summary_text}\n\n"
        "## Reusable prior interactions\n"
        f"{prior_interactions_text}\n\n"
        "## Prior conversation (oldest first)\n"
        f"{history_text}\n\n"
        "## Micro-example (method only)\n"
        "Question: Evacuate after an official warning?\n"
        "Chain: P1 broad safety frame -> V2 available transport narrows "
        "feasibility -> P3 confirmed immediacy decides action.\n"
        "Steps: framing -> narrowing -> decision, with one step per evidence ID.\n\n"
        "## User message\n"
        f"{user_message}\n\n"
        f"{output_instructions}"
    )


def chat_agent(
    pathways,
    user_message,
    history,
    prior_interactions,
    client,
    request_kwargs=None,
    operational_summary=None,
    *,
    enumerated_pathways=None,
    profile_facts=None,
):
    """Compatibility wrapper around ``ChatAgent``."""
    return ChatAgent(client, request_kwargs=request_kwargs).answer(
        pathways,
        user_message,
        history,
        prior_interactions,
        operational_summary=operational_summary,
        enumerated_pathways=enumerated_pathways,
        profile_facts=profile_facts,
    )


def chat_agent_detailed(
    pathways,
    user_message,
    history,
    prior_interactions,
    client,
    request_kwargs=None,
    operational_summary=None,
    *,
    enumerated_pathways=None,
    profile_facts=None,
    survey_question=None,
    survey_context=None,
):
    """Return a validated ``ChatResult`` for the primary chat UI."""
    return ChatAgent(client, request_kwargs=request_kwargs).answer_detailed(
        pathways,
        user_message,
        history,
        prior_interactions,
        operational_summary=operational_summary,
        enumerated_pathways=enumerated_pathways,
        profile_facts=profile_facts,
        survey_question=survey_question,
        **({"survey_context": survey_context} if survey_context is not None else {}),
    )


__all__ = [
    "CHAT_MEMORY_COMPACTION_SYSTEM_MESSAGE",
    "CHAT_MEMORY_ENCODING_FALLBACK",
    "CHAT_MEMORY_RECENT_TAIL_TOKENS",
    "CHAT_MEMORY_SUMMARY_FIELDS",
    "CHAT_MEMORY_SUMMARY_MAX_TOKENS",
    "CHAT_MEMORY_TOKEN_LIMIT",
    "CHAT_OUTPUT_TOOL",
    "CHAT_OUTPUT_TOOL_NAME",
    "CHAT_SYSTEM_MESSAGE",
    "CHAT_TOOL_SCHEMA",
    "CHAT_VALIDATION_ERROR_RESPONSE",
    "ChatAgent",
    "ChatResult",
    "ChatValidationError",
    "MEMORY_OUTPUT_TOOL",
    "MEMORY_OUTPUT_TOOL_NAME",
    "PROFILE_FACT_ROLES",
    "REPAIR_TIERS",
    "_clean_string_list",
    "_parse_chat_tool",
    "_parse_chat_result",
    "_repair_tier_direct_json",
    "_repair_tier_escape_control_chars",
    "_repair_tier_extract_balanced_object",
    "_repair_tier_extract_fence",
    "_repair_tier_extract_then_escape",
    "chat_agent",
    "chat_agent_detailed",
    "count_chat_memory_tokens",
    "empty_chat_memory_state",
    "enumerate_pathways",
    "enumerate_profile_facts",
    "format_enumerated_pathway_for_prompt",
    "format_profile_fact_for_prompt",
    "format_operational_memory_summary",
    "memory",
    "memory_interactions",
    "parse_operational_memory_summary",
    "prepare_chat_memory",
    "repair",
    "resolve_selected_profile_facts",
]
