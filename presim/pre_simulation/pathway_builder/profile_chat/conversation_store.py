"""Atomic conversation history, scope pointers, and CAS publication."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from filelock import FileLock

from pre_simulation.shared.worker_runtime.atomic_io import (
    atomic_write_json,
    json_fingerprint,
    read_json_object,
)

from .models import (
    ProfileChatConversationError,
    new_profile_chat_conversation,
    profile_chat_scope_hash,
    profile_chat_scope_identity,
    utc_now_iso,
    validate_profile_chat_conversation,
)


class ConversationStoreError(RuntimeError):
    """Raised when durable chat state cannot be read or written safely."""


class ConversationConflictError(ConversationStoreError):
    """Raised when a stale publisher would replace newer conversation state."""


@dataclass(frozen=True, slots=True)
class ConversationSnapshot:
    conversation: dict[str, Any]
    source_fingerprint: str


class ProfileChatConversationStore:
    """Store conversations beneath one project's Pathway Builder directory."""

    def __init__(self, pathway_builder_dir: str | Path) -> None:
        self.pathway_builder_dir = Path(pathway_builder_dir).resolve()
        self.root = self.pathway_builder_dir / "chatbot"
        self.conversations_dir = self.root / "conversations"
        self.scopes_dir = self.root / "scopes"
        self.locks_dir = self.root / "locks"

    @staticmethod
    def _safe_id(value: Any, label: str) -> str:
        text = str(value or "").strip()
        if not text or not all(
            character.isalnum() or character in {"-", "_"}
            for character in text
        ):
            raise ConversationStoreError(f"{label} is invalid")
        return text

    def _ensure(self) -> None:
        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        self.scopes_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir.mkdir(parents=True, exist_ok=True)

    def conversation_path(self, conversation_id: Any) -> Path:
        return self.conversations_dir / (
            f"{self._safe_id(conversation_id, 'conversation_id')}.json"
        )

    def conversation_lock_path(self, conversation_id: Any) -> Path:
        return self.locks_dir / "conversations" / (
            f"{self._safe_id(conversation_id, 'conversation_id')}.lock"
        )

    def scope_dir(self, project_id: Any, completed_run_id: Any, agent_id: Any) -> Path:
        scope_hash = profile_chat_scope_hash(project_id, completed_run_id, agent_id)
        return self.scopes_dir / scope_hash

    def scope_pointer_path(
        self, project_id: Any, completed_run_id: Any, agent_id: Any
    ) -> Path:
        return self.scope_dir(project_id, completed_run_id, agent_id) / (
            "active_conversation.json"
        )

    def scope_lock_path(
        self, project_id: Any, completed_run_id: Any, agent_id: Any
    ) -> Path:
        scope_hash = profile_chat_scope_hash(project_id, completed_run_id, agent_id)
        return self.locks_dir / "scopes" / f"{scope_hash}.lock"

    @contextmanager
    def conversation_lock(
        self, conversation_id: Any, *, timeout: float = 30
    ) -> Iterator[None]:
        self._ensure()
        path = self.conversation_lock_path(conversation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path), timeout=timeout):
            yield

    @contextmanager
    def scope_lock(
        self,
        project_id: Any,
        completed_run_id: Any,
        agent_id: Any,
        *,
        timeout: float = 30,
    ) -> Iterator[None]:
        self._ensure()
        path = self.scope_lock_path(project_id, completed_run_id, agent_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path), timeout=timeout):
            yield

    def load_snapshot(self, conversation_id: Any) -> ConversationSnapshot:
        path = self.conversation_path(conversation_id)
        with self.conversation_lock(conversation_id):
            try:
                raw = read_json_object(path)
            except FileNotFoundError as exc:
                raise ConversationStoreError(
                    f"Conversation {path.stem!r} was not found"
                ) from exc
            fingerprint = json_fingerprint(raw)
        try:
            conversation = validate_profile_chat_conversation(raw)
        except ProfileChatConversationError as exc:
            raise ConversationStoreError(
                f"Conversation {path.name} is invalid: {exc}"
            ) from exc
        return ConversationSnapshot(conversation, fingerprint)

    def publish(
        self,
        conversation: Mapping[str, Any],
        *,
        expected_source_fingerprint: str,
    ) -> ConversationSnapshot:
        candidate = validate_profile_chat_conversation(conversation)
        conversation_id = candidate["conversation_id"]
        path = self.conversation_path(conversation_id)
        with self.conversation_lock(conversation_id):
            try:
                current_raw = read_json_object(path)
            except FileNotFoundError as exc:
                raise ConversationConflictError(
                    "Conversation was removed while the worker was running"
                ) from exc
            if json_fingerprint(current_raw) != str(expected_source_fingerprint):
                raise ConversationConflictError(
                    "Conversation changed while the worker was running"
                )
            current = validate_profile_chat_conversation(current_raw)
            for identity_key in (
                "conversation_id",
                "project_id",
                "completed_run_id",
                "agent_id",
                "scope_hash",
                "source_profile_fingerprint",
            ):
                if candidate[identity_key] != current[identity_key]:
                    raise ConversationConflictError(
                        f"Conversation identity changed: {identity_key}"
                    )
            candidate["revision"] = current["revision"] + 1
            candidate["created_at"] = current["created_at"]
            candidate["updated_at"] = utc_now_iso()
            candidate = validate_profile_chat_conversation(candidate)
            atomic_write_json(path, candidate)
        return ConversationSnapshot(candidate, json_fingerprint(candidate))

    def create_conversation(
        self,
        *,
        project_id: Any,
        completed_run_id: Any,
        agent_id: Any,
        source_profile_fingerprint: str,
        select: bool = True,
    ) -> ConversationSnapshot:
        identity = profile_chat_scope_identity(
            project_id, completed_run_id, agent_id
        )
        with self.scope_lock(**identity):
            conversation = new_profile_chat_conversation(
                **identity,
                source_profile_fingerprint=source_profile_fingerprint,
            )
            path = self.conversation_path(conversation["conversation_id"])
            if path.exists():
                raise ConversationStoreError("Generated conversation ID already exists")
            self._ensure()
            atomic_write_json(path, conversation)
            if select:
                self._write_scope_pointer(conversation)
        return ConversationSnapshot(conversation, json_fingerprint(conversation))

    def _write_scope_pointer(self, conversation: Mapping[str, Any]) -> None:
        validated = validate_profile_chat_conversation(conversation)
        pointer = {
            "schema_version": "pathway_profile_chat_scope_pointer.v1",
            "scope_hash": validated["scope_hash"],
            "project_id": validated["project_id"],
            "completed_run_id": validated["completed_run_id"],
            "agent_id": validated["agent_id"],
            "conversation_id": validated["conversation_id"],
            "updated_at": utc_now_iso(),
        }
        atomic_write_json(
            self.scope_pointer_path(
                validated["project_id"],
                validated["completed_run_id"],
                validated["agent_id"],
            ),
            pointer,
        )

    def select_conversation(
        self,
        conversation_id: Any,
        *,
        project_id: Any,
        completed_run_id: Any,
        agent_id: Any,
    ) -> ConversationSnapshot:
        identity = profile_chat_scope_identity(
            project_id, completed_run_id, agent_id
        )
        snapshot = self.load_snapshot(conversation_id)
        if any(snapshot.conversation[key] != value for key, value in identity.items()):
            raise ConversationStoreError(
                "Conversation does not belong to the selected project/run/agent scope"
            )
        with self.scope_lock(**identity):
            self._write_scope_pointer(snapshot.conversation)
        return snapshot

    def active_conversation_id(
        self, project_id: Any, completed_run_id: Any, agent_id: Any
    ) -> str | None:
        identity = profile_chat_scope_identity(
            project_id, completed_run_id, agent_id
        )
        path = self.scope_pointer_path(**identity)
        try:
            pointer = read_json_object(path)
            if pointer.get("schema_version") != "pathway_profile_chat_scope_pointer.v1":
                return None
            if pointer.get("scope_hash") != profile_chat_scope_hash(**identity):
                return None
            if any(pointer.get(key) != value for key, value in identity.items()):
                return None
            conversation_id = self._safe_id(
                pointer.get("conversation_id"), "conversation_id"
            )
            snapshot = self.load_snapshot(conversation_id)
        except (FileNotFoundError, OSError, ValueError, ConversationStoreError):
            return None
        if any(snapshot.conversation[key] != value for key, value in identity.items()):
            return None
        return conversation_id

    def get_or_create_active(
        self,
        *,
        project_id: Any,
        completed_run_id: Any,
        agent_id: Any,
        source_profile_fingerprint: str,
    ) -> ConversationSnapshot:
        active_id = self.active_conversation_id(
            project_id, completed_run_id, agent_id
        )
        if active_id:
            snapshot = self.load_snapshot(active_id)
            if (
                snapshot.conversation["source_profile_fingerprint"]
                != str(source_profile_fingerprint)
            ):
                raise ConversationStoreError(
                    "Completed profile fingerprint changed for this conversation scope"
                )
            return snapshot
        return self.create_conversation(
            project_id=project_id,
            completed_run_id=completed_run_id,
            agent_id=agent_id,
            source_profile_fingerprint=source_profile_fingerprint,
        )

    def list_conversations(
        self,
        *,
        project_id: Any,
        completed_run_id: Any,
        agent_id: Any,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        identity = profile_chat_scope_identity(
            project_id, completed_run_id, agent_id
        )
        self._ensure()
        summaries: list[dict[str, Any]] = []
        errors: list[str] = []
        for path in sorted(self.conversations_dir.glob("*.json")):
            try:
                conversation = validate_profile_chat_conversation(
                    read_json_object(path)
                )
            except (OSError, ValueError, ProfileChatConversationError) as exc:
                errors.append(f"{path.name}: {exc}")
                continue
            if any(conversation[key] != value for key, value in identity.items()):
                continue
            user_messages = [
                item
                for item in conversation["messages"]
                if isinstance(item, dict) and item.get("role") == "user"
            ]
            label = "New conversation"
            if user_messages:
                label = " ".join(
                    str(user_messages[0].get("content") or "").split()
                )[:72] or label
            summaries.append(
                {
                    "conversation_id": conversation["conversation_id"],
                    "label": label,
                    "updated_at": conversation["updated_at"],
                    "revision": conversation["revision"],
                    "message_count": len(conversation["messages"]),
                    "has_active_plan": conversation["active_plan"] is not None,
                }
            )
        summaries.sort(key=lambda item: str(item["updated_at"]), reverse=True)
        return summaries, errors


__all__ = [
    "ConversationConflictError",
    "ConversationSnapshot",
    "ConversationStoreError",
    "ProfileChatConversationStore",
]
