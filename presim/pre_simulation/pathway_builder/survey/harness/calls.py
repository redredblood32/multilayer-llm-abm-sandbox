"""Bounded role calls; transport retries are separate from content corrections."""
import time
from collections.abc import Mapping

from shared_json_io.response_repair import POLICY_VERSION, repair_after_validation_failure

from pre_simulation.pathway_builder.llm.final_answer_boundary import FinalAnswerBoundaryError

from ..json_io import parse_json, prompt_only_kwargs, report, _transient
from .contracts import ContractError


class Cancelled(Exception):
    pass


class QuestionFailed(RuntimeError):
    pass


def check_cancel(deps):
    if deps.should_cancel():
        raise Cancelled("Survey cancelled.")


def _boundary_correction(exc):
    return (
        "The previous response misused the final-answer markers "
        f"({exc.code}). Restate the complete JSON answer object between the "
        "newly issued marker lines exactly as instructed by the output "
        "boundary, with no text after the closing marker."
    )


def _publish_validated(client, raw):
    publish = getattr(client, "publish_validated", None)
    if callable(publish):
        publish(raw)


def _discard_unvalidated(client):
    discard = getattr(client, "discard_unvalidated", None)
    if callable(discard):
        discard()


class _Rejected(ValueError):
    """One exception type for the repair pass, whatever the validator raised."""


def _local_repair(parsed, error, policy, validate, stage, content_attempt):
    """Shared 0.90 name repair after a failed check; the validator still decides."""
    if policy is None or not isinstance(parsed, Mapping):
        return None

    def checked(candidate):
        try:
            return validate(candidate)
        except ValueError as exc:
            raise _Rejected(str(exc)) from exc

    outcome = repair_after_validation_failure(
        parsed, initial_error=_Rejected(str(error)), policy=policy, validate=checked)
    if not outcome.corrections:
        return None
    report(event="local_repair", stage=stage, content_attempt=content_attempt,
           category="accepted" if outcome.valid else "rejected", policy=policy.name,
           policy_version=POLICY_VERSION, corrections=list(outcome.corrections),
           detail=None if outcome.valid else str(outcome.error)[:6000])
    return outcome if outcome.valid else None


def call(client, payload_prompt, system, options, validate, stage, deps, repair=None):
    """``repair`` is an optional RepairPolicy tried once before a model correction."""
    correction = ""
    transport_retries = 0
    for content_attempt in range(1, 4):
        current = payload_prompt + ("\nCorrection required:\n" + correction + "\nReturn a complete corrected JSON object." if correction else "")
        boundary_retry = False
        while True:
            check_cancel(deps)
            try:
                raw = client.generate(current, system_message=system, request_kwargs=prompt_only_kwargs(options))
                break
            except FinalAnswerBoundaryError as exc:
                # Content failure: retry through the bounded correction budget
                # with fresh markers; never the transport-retry budget.
                check_cancel(deps)
                report(event="provider_call", stage=stage, category="boundary_failure", content_attempt=content_attempt,
                       boundary_code=exc.code)
                if content_attempt == 3:
                    raise QuestionFailed(f"{stage}: final-answer boundary failed ({exc.code}).") from exc
                correction = _boundary_correction(exc)
                boundary_retry = True
                break
            except Exception as exc:
                check_cancel(deps)
                report(event="provider_call", stage=stage, category="provider_failure", content_attempt=content_attempt,
                       exception_type=type(exc).__name__)
                if not _transient(exc) or transport_retries >= 2:
                    raise QuestionFailed(f"{stage}: provider call failed ({type(exc).__name__}).") from exc
                transport_retries += 1
                time.sleep(0.25 * 2 ** (transport_retries - 1))
        if boundary_retry:
            continue
        check_cancel(deps)
        package = getattr(client, "last_response_package", {}) or {}
        report(event="provider_call", stage=stage, category="received", content_attempt=content_attempt,
               finish_reason=package.get("finish_reason"))
        if package.get("finish_reason") in {"length", "max_tokens"}:
            raise QuestionFailed(f"{stage}: incomplete response; provider output limit reached.")
        parsed = None
        try:
            parsed = parse_json(raw, label=stage)
            value = validate(parsed)
        except ValueError as exc:
            repaired = _local_repair(parsed, exc, repair, validate, stage, content_attempt)
            if repaired is not None:
                _publish_validated(client, raw)
                report(event="stage_validated", stage=stage, category="validated_after_repair",
                       content_attempt=content_attempt)
                return repaired.normalized
            _discard_unvalidated(client)
            correction = str(exc)
            report(event="stage_validation_failed", stage=stage, category="contract_violation",
                   content_attempt=content_attempt, detail=correction[:6000])
            if content_attempt == 3:
                raise QuestionFailed(f"{stage}: validation exhausted. {correction}") from exc
        else:
            _publish_validated(client, raw)
            report(event="stage_validated", stage=stage, category="validated", content_attempt=content_attempt)
            return value
    raise ContractError("Unreachable content-call state")
