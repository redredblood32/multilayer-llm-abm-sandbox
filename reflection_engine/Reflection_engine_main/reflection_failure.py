"""Structured internal failures for resumable Reflection execution.

The descriptor deliberately contains only card-safe identifiers and concise
technical metadata. Protected provider evidence remains in its existing
attempt artifacts and is never copied into this object.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ReflectionFailure:
    code: str
    phase: str
    recoverable: bool
    user_message: str
    technical_detail: str
    agent_type_id: str = ""
    bundle_id: str = ""
    actual_provider_calls: int = 0

    def __post_init__(self) -> None:
        if not self.code or not self.phase:
            raise ValueError("Reflection failure code and phase are required")
        if self.actual_provider_calls < 0:
            raise ValueError("actual_provider_calls cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ReflectionFailure":
        return cls(
            code=str(value.get("code") or "consolidation_response_invalid"),
            phase=str(value.get("phase") or "consolidation"),
            recoverable=bool(value.get("recoverable")),
            user_message=str(value.get("user_message") or "Reflection paused."),
            technical_detail=str(value.get("technical_detail") or ""),
            agent_type_id=str(value.get("agent_type_id") or ""),
            bundle_id=str(value.get("bundle_id") or ""),
            actual_provider_calls=max(
                0, int(value.get("actual_provider_calls") or 0)
            ),
        )


class ReflectionFailureError(RuntimeError):
    """Exception carrier used between measurement and the durable runner."""

    def __init__(self, failure: ReflectionFailure) -> None:
        super().__init__(failure.user_message)
        self.failure = failure


def failure_ui_copy(code: str) -> tuple[str, str]:
    """Return safe shared-card text for a structured failure code."""

    messages = {
        "embedding_budget": ("Theme grouping paused", "Continue to allow up to 31 more requests. Charges may apply."),
        "embedding_uncertain": ("Theme grouping paused", "A request may already have been billed. Continue to resend it."),
        "embedding_minimum": ("Theme grouping paused", "Check provider settings before retrying the remaining themes."),
        "atomic_response_invalid": ("Response analysis paused", "Some response evidence could not be validated. Accepted analyses are saved. Continue reflection to retry the unfinished evidence."),
        "provider_credit_limit": ("Analysis paused", "A provider credit or spending limit prevented the request. Resolve the limit, then Continue from saved progress."),
        "provider_access_denied": ("Analysis paused", "The provider denied access. Check your credentials or access, then Continue from saved progress."),
        "provider_unavailable": ("Analysis paused", "The provider request could not finish after bounded retries. Continue from saved progress when the provider is available."),
        "provider_request_invalid": ("Request configuration needs attention", "The provider rejected the request configuration. Saved work has been retained."),
        "execution_error": ("Analysis stopped", "Analysis stopped. Saved work has been retained."),
        "progress_event_invalid": ("Analysis stopped", "An internal progress error stopped analysis. Saved work has been retained; this is not a checkpoint corruption diagnosis."),
        "launch_failed": ("Launch paused", "The worker could not start. Continue from saved progress to retry."),
        "worker_process_exited": ("Analysis paused", "The worker stopped. Continue from saved progress."),
        "worker_runtime_io_failed": ("Analysis paused", "Worker progress could not be saved. Continue from saved progress once storage is available."),
        "cancelled_by_user": ("Analysis paused", "Analysis was cancelled. Continue from saved progress when ready."),
    }
    if code in messages:
        return messages[code]
    if code in {
        "consolidation_response_invalid",
        "consolidation_provider_unavailable",
        "consolidation_context_replan",
        "semantic_embedding_provider_unavailable",
        "semantic_embedding_response_invalid",
    }:
        return (
            "Theme grouping paused",
            "All response analyses are safely saved. Continue to retry the "
            "unfinished theme grouping request.",
        )
    if code in {"semantic_workspace_capacity", "semantic_workspace_storage"}:
        return ("Theme grouping paused", "Free up disk space and check write access, then continue.")
    if code == "publication_failed":
        return (
            "Saving analysis paused",
            "The completed analysis is safely saved. Continue to retry publishing it.",
        )
    if code in {
        "checkpoint_corrupt",
        "checkpoint_incompatible",
        "semantic_embedding_checkpoint_corrupt",
    }:
        return (
            "Analysis stopped",
            "Stopped: the saved progress can't be used. Start a new analysis.",
        )
    if code == "consolidation_nonconvergent":
        return (
            "Theme grouping stopped",
            "The selected model could not produce a complete theme grouping.",
        )
    return (
        "Analysis stopped",
        "The analysis could not finish. Review the uploaded results and try again.",
    )


__all__ = [
    "ReflectionFailure",
    "ReflectionFailureError",
    "failure_ui_copy",
]
