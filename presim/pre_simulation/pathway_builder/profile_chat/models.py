"""Validated, profile-chat-owned durable conversation documents."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from typing import Any, Mapping
from uuid import uuid4

from pre_simulation.pathway_builder.agents.chat_agent import empty_chat_memory_state
from pre_simulation.pathway_builder.agents.planner_agent import (
    validate_runtime_master_plan,
)
from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint


PROFILE_CHAT_CONVERSATION_SCHEMA = "pathway_profile_chat_conversation.v1"


class ProfileChatConversationError(ValueError):
    """Raised when a durable conversation violates its identity or shape."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_copy(value: Any, label: str) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ProfileChatConversationError(
            f"{label} must be finite JSON data"
        ) from exc


def _required(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ProfileChatConversationError(f"{label} must be non-empty")
    return text


def _safe_id(value: Any, label: str) -> str:
    text = _required(value, label)
    if not all(character.isalnum() or character in {"-", "_"} for character in text):
        raise ProfileChatConversationError(f"{label} is invalid")
    return text


def profile_chat_scope_identity(
    project_id: Any,
    completed_run_id: Any,
    agent_id: Any,
) -> dict[str, str]:
    return {
        "project_id": _required(project_id, "project_id"),
        "completed_run_id": _safe_id(completed_run_id, "completed_run_id"),
        "agent_id": _required(agent_id, "agent_id"),
    }


def profile_chat_scope_hash(
    project_id: Any,
    completed_run_id: Any,
    agent_id: Any,
) -> str:
    return json_fingerprint(
        profile_chat_scope_identity(project_id, completed_run_id, agent_id)
    )


def new_profile_chat_conversation(
    *,
    project_id: Any,
    completed_run_id: Any,
    agent_id: Any,
    source_profile_fingerprint: str,
    conversation_id: str | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    identity = profile_chat_scope_identity(project_id, completed_run_id, agent_id)
    timestamp = str(now or utc_now_iso())
    return {
        "schema_version": PROFILE_CHAT_CONVERSATION_SCHEMA,
        "conversation_id": _safe_id(
            conversation_id or f"conversation_{uuid4().hex}",
            "conversation_id",
        ),
        **identity,
        "scope_hash": profile_chat_scope_hash(**identity),
        "source_profile_fingerprint": _required(
            source_profile_fingerprint, "source_profile_fingerprint"
        ),
        "revision": 0,
        "created_at": timestamp,
        "updated_at": timestamp,
        "next_interaction_seq": 1,
        "messages": [],
        "interaction_nodes": [],
        "memory_state": empty_chat_memory_state(),
        "active_plan": None,
        "last_operation_id": None,
        "last_attempt_id": None,
    }


def validate_profile_chat_conversation(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ProfileChatConversationError("Conversation must be an object")
    if value.get("schema_version") != PROFILE_CHAT_CONVERSATION_SCHEMA:
        raise ProfileChatConversationError("Unsupported profile-chat schema")
    identity = profile_chat_scope_identity(
        value.get("project_id"),
        value.get("completed_run_id"),
        value.get("agent_id"),
    )
    expected_scope = profile_chat_scope_hash(**identity)
    if value.get("scope_hash") != expected_scope:
        raise ProfileChatConversationError("Conversation scope hash mismatch")
    revision = value.get("revision")
    next_sequence = value.get("next_interaction_seq")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ProfileChatConversationError("revision must be non-negative")
    if (
        isinstance(next_sequence, bool)
        or not isinstance(next_sequence, int)
        or next_sequence < 1
    ):
        raise ProfileChatConversationError("next_interaction_seq must be positive")
    messages = value.get("messages")
    interactions = value.get("interaction_nodes")
    memory_state = value.get("memory_state")
    if not isinstance(messages, list):
        raise ProfileChatConversationError("messages must be an array")
    if not isinstance(interactions, list):
        raise ProfileChatConversationError("interaction_nodes must be an array")
    if not isinstance(memory_state, Mapping):
        raise ProfileChatConversationError("memory_state must be an object")
    active_plan = value.get("active_plan")
    if active_plan is not None:
        try:
            validate_runtime_master_plan(active_plan)
        except Exception as exc:
            raise ProfileChatConversationError(
                f"active_plan is invalid: {exc}"
            ) from exc
    detached = _json_copy(dict(value), "conversation")
    detached.update(
        {
            "conversation_id": _safe_id(
                value.get("conversation_id"), "conversation_id"
            ),
            **identity,
            "scope_hash": expected_scope,
            "source_profile_fingerprint": _required(
                value.get("source_profile_fingerprint"),
                "source_profile_fingerprint",
            ),
            "revision": revision,
            "created_at": _required(value.get("created_at"), "created_at"),
            "updated_at": _required(value.get("updated_at"), "updated_at"),
            "next_interaction_seq": next_sequence,
            "messages": copy.deepcopy(messages),
            "interaction_nodes": copy.deepcopy(interactions),
            "memory_state": copy.deepcopy(dict(memory_state)),
            "active_plan": copy.deepcopy(active_plan),
            "last_operation_id": (
                str(value["last_operation_id"])
                if value.get("last_operation_id")
                else None
            ),
            "last_attempt_id": (
                str(value["last_attempt_id"])
                if value.get("last_attempt_id")
                else None
            ),
        }
    )
    seen_ids: set[str] = set()
    for interaction in detached["interaction_nodes"]:
        if not isinstance(interaction, dict):
            raise ProfileChatConversationError(
                "Every interaction node must be an object"
            )
        interaction_id = _required(
            interaction.get("interaction_id"), "interaction_id"
        )
        if interaction_id in seen_ids:
            raise ProfileChatConversationError(
                f"Duplicate interaction id: {interaction_id}"
            )
        seen_ids.add(interaction_id)
    return detached


def conversations_equivalent(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> bool:
    first = validate_profile_chat_conversation(left)
    second = validate_profile_chat_conversation(right)
    for payload in (first, second):
        payload["revision"] = -1
        payload["updated_at"] = "<publication>"
    return first == second


__all__ = [
    "PROFILE_CHAT_CONVERSATION_SCHEMA",
    "ProfileChatConversationError",
    "conversations_equivalent",
    "new_profile_chat_conversation",
    "profile_chat_scope_hash",
    "profile_chat_scope_identity",
    "utc_now_iso",
    "validate_profile_chat_conversation",
]
