"""One advisory/authoritative eligibility rule; never mutates saved executions."""
import json
from dataclasses import dataclass
from typing import Any
from .reflection_failure import failure_ui_copy


@dataclass(frozen=True)
class ContinuationAssessment:
    allowed: bool
    action: str
    message: str


def saved_failure_code(payload):
    code = payload.get("failure_code") or ""
    # Older consolidators recorded the specific scratch error in the detail.
    if code == "consolidation_nonconvergent":
        reason = str(payload.get("failure_detail") or "").partition(";")[0]
        if reason in {"semantic_workspace_capacity", "semantic_workspace_storage"}:
            return reason
    return code


def can_retry_failure(payload):
    return bool(payload.get("failure_recoverable")) or saved_failure_code(payload) in {
        "semantic_workspace_capacity", "semantic_workspace_storage",
    }


def assess_continuation(record: Any, *, active_run_id: str | None = None) -> ContinuationAssessment:
    if active_run_id:
        if active_run_id == record.run_id:
            return ContinuationAssessment(False, 'reconnect', 'Response analysis running. Live progress is shown above.')
        return ContinuationAssessment(False, 'busy', 'Another analysis is active, or worker ownership cannot be verified.')
    if record.status == 'completed':
        return ContinuationAssessment(False, 'open', 'Analysis complete. Open the saved result.')
    if record.status == 'running':
        return ContinuationAssessment(False, 'reconnect', 'Response analysis running. Live progress is shown above.')
    payload = getattr(record, 'payload', {})
    code = saved_failure_code(payload)
    if code in {'checkpoint_corrupt', 'checkpoint_incompatible', 'semantic_embedding_checkpoint_corrupt'}:
        return ContinuationAssessment(False, 'blocked', 'Restore the saved analysis files before continuing.')
    if record.status == "failed" and code == "provider_request_invalid":
        context = payload.get("progress_context", {})
        if (payload.get("phase") == "consolidation" and context.get("provider") == "openrouter"
                and "embedding_sha256" not in context
                and str(payload.get("failure_detail", "")).startswith("provider_status=400")
                and getattr(record, "run_dir", None) is not None
                and any((record.run_dir / "dataset_measurement/hierarchy").glob("**/_semantic_embedding/*/*/batch-*.npy"))):
            return ContinuationAssessment(True, "rebuild", "Rebuild themes with OpenAI via OpenRouter. Charges may apply.")
        return ContinuationAssessment(True, "correct", "Check your provider settings before continuing.")
    recoverable = record.status in {'queued', 'interrupted'} or (
        record.status == 'failed' and can_retry_failure(payload)
    )
    if recoverable:
        message = failure_ui_copy(code)[1] if code else 'Response analysis paused.'
        return ContinuationAssessment(True, 'continue', message)
    return ContinuationAssessment(False, 'blocked', failure_ui_copy(code)[1] if code else 'This analysis cannot be continued from its saved state. Start a new analysis.')

def atomic_pause_counts(record):
    payload = getattr(record, "payload", {})
    if payload.get("failure_code") != "atomic_response_invalid":
        return None
    try:
        counts = json.loads(payload["failure_detail"].split(";provider_calls=", 1)[0])["counts"]
        return int(counts["accepted_step_count"]), int(counts["processed_step_count"])
    except (ValueError, KeyError, TypeError):
        return None
