"""Durable LLM invocation ledger for resumable Simulation runs.

Every provider call in a continuation-mode run flows through :class:`InvocationLedger`:

1. The invocation gets a stable identity from its execution scope (lineage,
   DP, tick, step, typed actor, role, per-role call ordinal, ancestry) —
   never from the prompt text.
2. A settled stage replays its accepted return value with zero provider calls.
3. An unresolved stage reuses its journaled exact request bytes; the prepared
   bytes are re-derived locally and compared, so any context divergence fails
   closed as ``state_integrity_error`` instead of silently changing the input.
4. Transport attempts follow the frozen retry policy with persisted budgets;
   backoff never consumes scientific RNG. Allowance exhaustion raises
   ``ProviderSuspension('waiting_provider')``.
5. Complete raw responses (including invalid ones) are journaled before
   parsing; a kill between response and parse replays the stored bytes
   through the original boundary markers with no extra provider call.

Suspension and needs-attention outcomes derive from ``BaseException`` so the
engine's broad ``except Exception`` catches (and the budget-consuming
lifecycle finalizers) never see them as scientific failures.
"""

from __future__ import annotations

import hashlib
import json
import random
import queue
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping

from simulation_engine.llm.final_answer_boundary import (
    Boundary,
    FinalAnswerBoundaryError,
    extract_final_answer,
)
from simulation_engine.llm.llm_router_sim_engine import (
    _enforce_forced_tool,
    _extract_response_package,
)
from simulation_engine.llm.prepared_transport import (
    PreparedRequest,
    ProviderTransportError,
)
from simulation_engine.llm.response_preview_context import emit_input_preview, text_delta_callback

from .provider import (
    CONTENT_REPAIR_MAX_REVISIONS,
    NeedsAttentionError,
    ProviderSuspension,
    StateIntegrityError,
    TransportFailure,
    TransportRetryPolicy,
    UnsupportedRestoreContractError,
    classify_transport_failure,
)
from .store import ContinuationStore, invocation_id_for, parse_utc, utc_now_iso

_invocation_scope: ContextVar[tuple[dict[str, Any], ...] | None] = ContextVar(
    "simulation_continuation_scope", default=None
)


@dataclass(frozen=True, slots=True)
class InvocationScope:
    """Execution context of one logical invocation, set by the runtime."""

    dp: int
    tick: int
    step_index: int
    step_id: str
    element_type: str
    element_id: Any
    ancestry: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dp": self.dp,
            "tick": self.tick,
            "step_index": self.step_index,
            "step_id": self.step_id,
            "element_type": self.element_type,
            "element_id_encoded": _encode(self.element_id),
            "ancestry": list(self.ancestry),
        }


def _encode(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    return str(value)


@contextmanager
def invocation_scope(scope: InvocationScope) -> Iterator[None]:
    """Push one invocation scope; nested scopes stack (conditional children)."""
    stack = _invocation_scope.get() or ()
    token = _invocation_scope.set(stack + (scope,))
    try:
        yield
    finally:
        _invocation_scope.set(stack)


def _structure_lane() -> Any:
    """The live structure execution context of this thread, if any."""
    try:
        from simulation_engine.runtime.structures import current_execution_context
    except ImportError:  # pragma: no cover - runtime package always present
        return None
    return current_execution_context()


def current_scope() -> InvocationScope | None:
    stack = _invocation_scope.get()
    return stack[-1] if stack else None


@dataclass
class _RoleState:
    call_counter: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class InvocationLedger:
    """Wraps role callables so every provider call is durable and resumable."""

    def __init__(
        self,
        store: ContinuationStore,
        *,
        lineage_id: str,
        transport_policy: TransportRetryPolicy | None = None,
        pause_probe: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.time,
        jitter_rng: random.Random | None = None,
    ) -> None:
        self.store = store
        self.lineage_id = lineage_id
        self.policy = transport_policy or TransportRetryPolicy()
        self.pause_probe = pause_probe
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        # Backoff jitter uses a dedicated RNG seeded from the store lineage so
        # retry timing never consumes scientific RNG streams.
        self._jitter = jitter_rng or random.Random(f"retry-jitter::{lineage_id}")
        self._roles: dict[str, _RoleState] = {}
        self._role_lock = threading.Lock()
        # Structure lanes resolving the same invocation at once (two Agents
        # asking for one content-addressed embedding) share one dispatch.
        self._in_flight: dict[str, threading.Event] = {}
        self._in_flight_lock = threading.Lock()
        # Run-wide provider admission (parallel structures). ``None`` keeps
        # the legacy unbounded single-lane behaviour.
        self.structure_capacity: Any = None

    # ------------------------------------------------------------- wrapping

    def wrap(self, role: str, base_callable: Callable[..., Any], transport: Any) -> Callable[..., Any]:
        """Return a durable replacement for one role callable."""
        if getattr(transport, 'result_kind', 'text') != 'text':
            raise StateIntegrityError('Text role wrappers require a text result transport')

        def durable_callable(prompt: Any, *args: Any, **kwargs: Any) -> str:
            if getattr(transport, 'result_kind', 'text') != 'text':
                raise StateIntegrityError('Text role transport result kind changed')
            content_ordinal = kwargs.pop("_content_call_ordinal", None)
            resolved_prompt, request_kwargs, system_message = _resolve_prompt(
                prompt, base_callable, kwargs
            )
            return self._execute(
                role=role,
                transport=transport,
                prompt=resolved_prompt,
                system_message=system_message,
                request_kwargs=request_kwargs,
                on_text_delta=kwargs.get("on_text_delta"),
                fixed_ordinal=content_ordinal,
            )

        setattr(durable_callable, "provider_client", getattr(base_callable, "provider_client", None))
        setattr(durable_callable, "continuation_wrapped", True)
        setattr(durable_callable, "base_callable", base_callable)
        setattr(durable_callable, "content_ledger", self)
        setattr(durable_callable, "content_role", role)
        return durable_callable

    def _next_call_ordinal(self, role: str, scope: InvocationScope) -> int:
        with self._role_lock:
            key = json.dumps([scope.to_dict(), role], sort_keys=True)
            state = self._roles.setdefault(key, _RoleState())
            state.call_counter += 1
            return state.call_counter

    # ------------------------------------------------------------ execution

    def _execute(
        self,
        *,
        role: str,
        transport: Any,
        prompt: str,
        system_message: str,
        request_kwargs: dict[str, Any],
        on_text_delta: Callable[[str], None] | None,
        fixed_ordinal: int | None = None,
    ) -> Any:
        result_kind = getattr(transport, 'result_kind', 'text')
        binary_embedding = role == 'embedding' and self.store.checkpoint_format == 'chunked_v2'
        expected_kind = 'embedding_matrix_ref.v1' if binary_embedding else 'text'
        if result_kind != expected_kind:
            raise StateIntegrityError('Transport result kind does not match role/store contract')
        scope = current_scope()
        if scope is None:
            raise StateIntegrityError(
                "Continuation-mode LLM call ran outside an invocation scope",
                {"role": role},
            )
        call_ordinal = fixed_ordinal if fixed_ordinal is not None else self._next_call_ordinal(role, scope)
        invocation_id = invocation_id_for(
            lineage_id=self.lineage_id,
            dp=scope.dp,
            tick=scope.tick,
            step_index=scope.step_index,
            step_id=scope.step_id,
            element_type=scope.element_type,
            element_id=scope.element_id,
            role=role,
            call_ordinal=call_ordinal,
            ancestry=scope.ancestry,
        )
        self.store.record_invocation(
            invocation_id,
            scope={**scope.to_dict(), "role": role, "call_ordinal": call_ordinal},
            expected_world_revision=self.store.world_revision(),
            frozen_request_context={"logical_input_sha256": hashlib.sha256(
                json.dumps([prompt, system_message, request_kwargs], ensure_ascii=False,
                           sort_keys=True, allow_nan=False).encode("utf-8")
            ).hexdigest()},
        )

        stage = self.store.stage_row(invocation_id)
        lane = _structure_lane()
        if lane is not None:
            # Parallel structures: every invocation gives the engine turn
            # back exactly once (also on replay, so recorded turn orders
            # reproduce), and takes it back before the reply is returned to
            # the element code that requested it.
            if stage is not None and stage["status"] == "accepted":
                lane.provider_wait(lambda: None, label=f"{role}:replay", request_id=invocation_id)
                return self._accepted_return(stage, transport)
            owner = self._claim_in_flight(invocation_id)
            while owner is not None:
                # Another lane is resolving this invocation: wait for it
                # outside the engine turn, then read its accepted result in
                # this lane's own turn. If it ended without one, take over.
                pending = owner
                lane.provider_wait(lambda: self._await_in_flight(pending, lane),
                                   label=f"{role}:shared", request_id=invocation_id)
                stage = self.store.stage_row(invocation_id)
                if stage is not None and stage["status"] == "accepted":
                    return self._accepted_return(stage, transport)
                owner = self._claim_in_flight(invocation_id)
            try:
                request = self._prepare_and_journal(
                    invocation_id=invocation_id,
                    role=role,
                    transport=transport,
                    prompt=prompt,
                    system_message=system_message,
                    request_kwargs=request_kwargs,
                    revision=0,
                )
                emit_input_preview(request.get("system_message", system_message), prompt)
                return lane.provider_wait(
                    lambda: self._resolve_request(
                        invocation_id=invocation_id, request=request, transport=transport,
                    ),
                    label=role,
                    request_id=request["request_id"],
                )
            finally:
                self._release_in_flight(invocation_id)
        if stage is not None and stage["status"] == "accepted":
            # Settled stage: replay with zero provider calls.
            if getattr(transport, 'result_kind', 'text') == 'embedding_matrix_ref.v1':
                if (stage.get('result_kind') != 'embedding_matrix_ref.v1' or
                        stage['validation'].get('embedding_contract') != transport.embedding_contract):
                    raise StateIntegrityError('Accepted embedding result/provenance mismatch')
                return self.store.embeddings.resolve(stage['accepted_return'])
            if stage.get('result_kind', 'text') != 'text':
                raise StateIntegrityError('Accepted text result kind mismatch')
            return stage["accepted_return"]

        request = self._prepare_and_journal(
            invocation_id=invocation_id,
            role=role,
            transport=transport,
            prompt=prompt,
            system_message=system_message,
            request_kwargs=request_kwargs,
            revision=0,
        )
        # Display-only: the system text actually journaled for dispatch.
        emit_input_preview(request.get("system_message", system_message), prompt)
        return self._resolve_request(
            invocation_id=invocation_id, request=request, transport=transport,
        )

    def _claim_in_flight(self, invocation_id: str) -> threading.Event | None:
        """``None`` when this caller now owns the invocation, else the owner's done event."""
        with self._in_flight_lock:
            event = self._in_flight.get(invocation_id)
            if event is None:
                self._in_flight[invocation_id] = threading.Event()
            return event

    def _release_in_flight(self, invocation_id: str) -> None:
        with self._in_flight_lock:
            event = self._in_flight.pop(invocation_id, None)
        if event is not None:
            event.set()

    @staticmethod
    def _await_in_flight(event: threading.Event, lane: Any) -> None:
        from simulation_engine.runtime.structures import _SectionAbort

        while not event.wait(0.05):
            if lane.aborting():
                raise _SectionAbort()

    def _accepted_return(self, stage: Mapping[str, Any], transport: Any) -> Any:
        if getattr(transport, 'result_kind', 'text') == 'embedding_matrix_ref.v1':
            if (stage.get('result_kind') != 'embedding_matrix_ref.v1' or
                    stage['validation'].get('embedding_contract') != transport.embedding_contract):
                raise StateIntegrityError('Accepted embedding result/provenance mismatch')
            return self.store.embeddings.resolve(stage['accepted_return'])
        if stage.get('result_kind', 'text') != 'text':
            raise StateIntegrityError('Accepted text result kind mismatch')
        return stage["accepted_return"]

    def _resolve_request(
        self,
        *,
        invocation_id: str,
        request: dict[str, Any],
        transport: Any,
    ) -> Any:
        """Durable response resolution: saved response, then bounded attempts."""
        # A prior process may have journaled the request (or even the raw
        # response) before dying. Resolve those durable artifacts first.
        response_row = self.store.response_row(request["request_id"])
        if response_row is not None and response_row["complete"]:
            return self._accept_response(
                invocation_id=invocation_id,
                request=request,
                raw_bytes=response_row["raw_bytes"],
                transport=transport,
            )

        attempts = self.store.transport_attempts(request["request_id"])
        attempts_used = len(attempts)
        while True:
            self._check_pause()
            allowance_deadline = self._wait_for_budget(invocation_id, request["request_id"])
            attempt_index = attempts_used + 1
            transport_error: ProviderTransportError | None = None
            # Reserve the attempt only once admitted: a call queued behind the
            # run-wide capacity limit has not been sent, so it must not count
            # as an attempt (or start its allowance clock) if the run dies.
            # Admission re-checks pause and section cancellation, so a call
            # paused or cancelled while queued neither reserves nor sends.
            admission = self._admission(transport, request, invocation_id, attempt_index, allowance_deadline)
            with admission as (slot, started_at):
                try:
                    result = self._dispatch_bounded(transport, request_as_prepared(request), slot)
                except ProviderTransportError as exc:
                    transport_error = exc
                    if slot is not None:
                        slot.failed = True
            if transport_error is not None:
                exc = transport_error
                if getattr(exc, "origin", "transport") != "transport":
                    # Deterministic non-transport failure (e.g. a recorded
                    # transport contract error): never a retryable outage.
                    raise NeedsAttentionError(
                        "provider_error",
                        str(exc),
                        {"invocation_id": invocation_id, "origin": exc.origin},
                    ) from exc
                failure = classify_transport_failure(
                    exc,
                    status_code=exc.status_code,
                    retry_after_seconds=exc.retry_after_seconds,
                    openrouter_in_flight_402=exc.openrouter_in_flight_402,
                    body_text=exc.body_text,
                )
                self.store.record_transport_attempt(
                    request_id=request["request_id"],
                    attempt_index=attempt_index,
                    outcome="error",
                    category=failure.category,
                    status_code=failure.status_code,
                    ambiguous_outcome=failure.status_code is None,
                    retry_after_seconds=failure.retry_after_seconds,
                    message=failure.message,
                    started_at=started_at,
                )
                self._record_retry_accounting(
                    invocation_id, request["request_id"], attempt_index, failure
                )
                if not failure.is_retriable:
                    raise self._needs_attention(failure, invocation_id) from exc
                if not self._retry_budget_allows(invocation_id, failure):
                    raise ProviderSuspension(
                        "waiting_provider",
                        {
                            "invocation_id": invocation_id,
                            "request_id": request["request_id"],
                            "category": failure.category,
                            "status_code": failure.status_code,
                            "retry_after_seconds": failure.retry_after_seconds,
                            "message": failure.message,
                        },
                    ) from exc
                attempts_used += 1
                continue

            raw_bytes = _response_raw_bytes(result)
            self.store.record_response(
                request_id=request["request_id"],
                raw_bytes=raw_bytes,
                complete=True,
                response_id=_package_field(result.data, "response_id"),
                response_model=_package_field(result.data, "response_model"),
                usage=_package_field(result.data, "usage"),
            )
            self.store.record_transport_attempt(
                request_id=request["request_id"],
                attempt_index=attempt_index,
                outcome="completed",
                category="completed",
                status_code=result.status_code,
                response_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                started_at=started_at,
            )
            return self._accept_response(
                invocation_id=invocation_id,
                request=request,
                raw_bytes=raw_bytes,
                transport=transport,
            )

    # --------------------------------------------------------------- stages

    @contextmanager
    def _admission(self, transport: Any, request: Mapping[str, Any], invocation_id: str,
                   attempt_index: int, allowance_deadline: float | None) -> Iterator[tuple[Any, str]]:
        request_id = request["request_id"]
        exhausted = {"invocation_id": invocation_id, "request_id": request_id, "reason": "allowance_exhausted"}
        started_at = ""

        def check() -> None:
            self._check_pause()
            if allowance_deadline is not None and self.clock_fn() >= allowance_deadline:
                raise ProviderSuspension("waiting_provider", exhausted)

        def reserve(evidence: Mapping[str, Any] | None) -> None:
            nonlocal started_at
            started_at = utc_now_iso()
            if not self.store.reserve_transport_attempt(
                self._budget_scope(invocation_id), request_id, attempt_index, started_at=started_at,
                deadline_at=_iso_plus_seconds(started_at, self._allowance_seconds(request)),
                max_attempts=self.policy.max_attempts, capacity_evidence=evidence,
            ):
                raise ProviderSuspension("waiting_provider", exhausted)

        capacity = self.structure_capacity
        if capacity is None:
            reserve(None)
            yield None, started_at
            return
        provider = (request.get("transport_context") or {}).get("provider") or getattr(
            transport, "provider_name", None)
        lane = _structure_lane()
        with capacity.slot(provider, abort=lane.aborting if lane else None, check=check, reserve=reserve) as slot:
            yield slot, started_at

    def _dispatch_bounded(self, transport: Any, prepared: PreparedRequest, slot: Any = None) -> Any:
        """Only the owner thread commits. A timed-out/draining HTTP thread has
        no store handle or callback and its eventual result is discarded.

        ``slot`` (a run-wide capacity ticket) is handed to the dispatch thread
        and released when the transport really returns: a transport that
        outlives its deadline still occupies provider capacity, so the next
        queued request or retry cannot be sent alongside it.
        """
        outcome: queue.Queue = queue.Queue(maxsize=1)
        def dispatch() -> None:
            succeeded = False
            try:
                outcome.put((True, transport.dispatch(prepared)))
                succeeded = True
            except BaseException as exc:
                outcome.put((False, exc))
            finally:
                if slot is not None:
                    slot.release(failed=not succeeded)
        lane = _structure_lane()
        if lane is not None:
            transport_future = lane.start_transport(dispatch)
        else:
            threading.Thread(target=dispatch, name="simulation-provider-dispatch", daemon=True).start()
        if slot is not None:
            slot.handed_off = True
        deadline = time.monotonic() + max(1, prepared.timeout)
        pause_deadline = None
        while True:
            if self.pause_probe is not None and self.pause_probe() and pause_deadline is None:
                pause_deadline = time.monotonic() + getattr(self, "pause_drain_seconds", 30.0)
            now = time.monotonic()
            if pause_deadline is not None and now >= pause_deadline:
                if slot is not None:
                    slot.failed = True
                raise ProviderSuspension("paused", {"reason": "dispatch_unknown_after_pause_drain"})
            if now >= deadline:
                if slot is not None:
                    slot.failed = True
                raise ProviderTransportError("Provider dispatch exceeded its absolute deadline")
            wait_seconds = min(0.1, deadline - now)
            if lane is not None and not lane.wait_for_transport(transport_future, wait_seconds):
                continue
            try:
                success, value = outcome.get(timeout=wait_seconds)
            except queue.Empty:
                continue
            if success:
                return value
            raise value

    def _prepare_and_journal(
        self,
        *,
        invocation_id: str,
        role: str,
        transport: Any,
        prompt: str,
        system_message: str,
        request_kwargs: dict[str, Any],
        revision: int,
    ) -> dict[str, Any]:
        request_id = f"{invocation_id}#r{int(revision)}"
        journaled = self.store.request_row(request_id)
        if journaled is not None:
            # Logical input was verified above. Never regenerate adapter nonces.
            if hashlib.sha256(journaled["prepared_bytes"]).hexdigest() != journaled["prepared_sha256"]:
                raise StateIntegrityError("Journaled request checksum mismatch")
            return journaled
        prepared: PreparedRequest = transport.prepare(
            prompt, system_message=system_message, request_kwargs=request_kwargs,
        )
        self.store.journal_request(
            invocation_id=invocation_id,
            revision=revision,
            prepared_bytes=prepared.payload_bytes,
            model=prepared.model,
            system_message=prepared.system_message,
            request_kwargs=prepared.request_kwargs,
            boundary_context=prepared.boundary_context,
            forced_tool=prepared.forced_tool,
            transport_context={"provider": prepared.provider, "url": prepared.url,
                               "timeout": prepared.timeout},
        )
        row = self.store.request_row(request_id)
        assert row is not None
        return row

    def _record_invalid_response(self, invocation_id: str, request: Mapping[str, Any], error: str) -> None:
        """Register an invalid response once; replay leaves that evidence as it is."""
        stage = self.store.stage_row(invocation_id)
        if stage is not None and stage["status"] == "invalid_response":
            return
        self.store.record_stage(
            invocation_id=invocation_id,
            request_id=request["request_id"],
            status="invalid_response",
            accepted_return=None,
            validation={"error": error},
        )

    def _accept_response(
        self,
        *,
        invocation_id: str,
        request: dict[str, Any],
        raw_bytes: bytes,
        transport: Any,
    ) -> Any:
        """Parse stored raw bytes with the original parser context and commit
        the accepted stage artifact."""
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._record_invalid_response(invocation_id, request, f"non_json_body: {exc}")
            # Invalid complete responses remain evidence; the sub-agent's own
            # repair pipeline handles content repair as a new call.
            raise ValueError(
                f"Journaled provider response is not valid JSON for {invocation_id}"
            ) from exc
        boundary_context = request.get("boundary_context")
        if boundary_context:
            request = {
                **request,
                "boundary_context": boundary_context,
            }
        try:
            if boundary_context:
                package = _extract_response_package(data)
                _enforce_forced_tool(package, request.get("forced_tool") or "")
                package.update(
                    raw_content=str(package.get("content", "")),
                    boundary_policy=boundary_context.get("policy"),
                    boundary_status="invalid",
                    content="",
                )
                boundary = Boundary(
                    start=str(boundary_context["start"]),
                    end=str(boundary_context["end"]),
                )
                separated = extract_final_answer(
                    package.get("raw_content", ""),
                    boundary,
                    finish_reason=package.get("finish_reason"),
                )
                package.update(
                    content=separated.final_content,
                    final_content=separated.final_content,
                    pre_answer_content=separated.pre_answer_content,
                    boundary_status="valid",
                )
            else:
                package = transport.parse(request_as_prepared(request), data)
        except FinalAnswerBoundaryError as exc:
            self._record_invalid_response(invocation_id, request, f"final_answer_boundary: {exc.code}")
            raise ValueError(
                f"Journaled response failed boundary extraction for {invocation_id}: {exc.code}"
            ) from exc
        if getattr(transport, 'result_kind', 'text') == 'embedding_matrix_ref.v1':
            return self.store.record_embedding_stage(
                invocation_id=invocation_id, request_id=request['request_id'], matrix=package['matrix'],
                contract=transport.embedding_contract, repair_count=int(_revision_of(request['request_id'])))
        accepted = str(package.get("content", ""))
        self.store.record_stage(
            invocation_id=invocation_id,
            request_id=request["request_id"],
            status="accepted",
            accepted_return=accepted,
            validation={"boundary_status": package.get("boundary_status", "n/a")},
            repair_count=int(_revision_of(request["request_id"])),
        )
        _emit_preview(accepted)
        return accepted

    # --------------------------------------------------------------- budget

    def _budget_scope(self, invocation_id: str) -> str:
        return f"transport::{invocation_id}"

    def _allowance_seconds(self, request: Mapping[str, Any]) -> float:
        context = request.get("transport_context") or {}
        return self.policy.allowance_seconds_for(int(context.get("timeout", 120)))

    def _invocation_allowance_seconds(self, invocation_id: str) -> float:
        request_id = self.store.latest_request_id(invocation_id)
        request = self.store.request_row(request_id) if request_id else None
        return self._allowance_seconds(request or {})

    def _retry_budget_allows(self, invocation_id: str, failure: TransportFailure) -> bool:
        scope = self._budget_scope(invocation_id)
        now = utc_now_iso()
        budget = self.store.budget(scope)
        if budget is None:
            allowance_started = now
            deadline = _iso_plus_seconds(now, self.policy.allowance_deadline_seconds)
            attempts_in_allowance = 0
        else:
            allowance_started = budget["allowance_started_at"]
            deadline = budget["allowance_deadline_at"]
            attempts_in_allowance = int(budget["attempts_in_allowance"])
            cumulative = int(budget["cumulative_attempts"])
        if attempts_in_allowance >= self.policy.max_attempts:
            # Allowance exhausted; an explicit retry-unresolved grant starts a
            # new bounded allowance without changing invocation identity.
            self.store.save_budget(
                scope,
                {
                    "allowance_id": (budget or {}).get("allowance_id", f"allowance::{invocation_id}"),
                    "allowance_started_at": allowance_started,
                    "allowance_deadline_at": deadline,
                    "attempts_in_allowance": attempts_in_allowance,
                    "cumulative_attempts": cumulative,
                    "next_eligible_at": (
                        _iso_plus_seconds(
                            now,
                            failure.retry_after_seconds or 0.0,
                        )
                        if failure.retry_after_seconds
                        else None
                    ),
                },
            )
            return False
        if parse_utc(now) >= parse_utc(deadline):
            return False
        # A longer Retry-After is never shortened to fit the allowance.
        if failure.retry_after_seconds:
            eligible = parse_utc(now).timestamp() + failure.retry_after_seconds
            if eligible > parse_utc(deadline).timestamp():
                self.store.save_budget(
                    scope,
                    {
                        "allowance_id": (budget or {}).get("allowance_id", f"allowance::{invocation_id}"),
                        "allowance_started_at": allowance_started,
                        "allowance_deadline_at": deadline,
                        "attempts_in_allowance": attempts_in_allowance,
                        "cumulative_attempts": cumulative,
                        "next_eligible_at": _iso_from_timestamp(eligible),
                    },
                )
                return False
        return True

    def _record_retry_accounting(
        self,
        invocation_id: str,
        request_id: str,
        attempt_index: int,
        failure: TransportFailure,
    ) -> None:
        scope = self._budget_scope(invocation_id)
        budget = self.store.budget(scope) or {}
        self.store.save_budget(
            scope,
            {
                "allowance_id": budget.get("allowance_id", f"allowance::{invocation_id}"),
                "allowance_started_at": budget.get("allowance_started_at", utc_now_iso()),
                "allowance_deadline_at": budget.get(
                    "allowance_deadline_at",
                    _iso_plus_seconds(utc_now_iso(), self.policy.allowance_deadline_seconds),
                ),
                "attempts_in_allowance": int(budget.get("attempts_in_allowance", 0)),
                "cumulative_attempts": int(budget.get("cumulative_attempts", 0)),
                "next_eligible_at": _iso_plus_seconds(utc_now_iso(), max(
                    failure.retry_after_seconds or 0.0, self._backoff_delay(attempt_index - 1))),
            },
        )

    def _wait_for_budget(self, invocation_id: str, request_id: str) -> float | None:
        """Honor backoff and carry the absolute deadline through capacity admission."""
        budget = self.store.budget(self._budget_scope(invocation_id))
        if budget is None:
            return
        deadline = parse_utc(budget["allowance_deadline_at"]).timestamp()
        if int(budget["attempts_in_allowance"]) >= self.policy.max_attempts or self.clock_fn() >= deadline:
            raise ProviderSuspension("waiting_provider", {"invocation_id": invocation_id,
                "request_id": request_id, "reason": "allowance_exhausted"})
        if not budget.get("next_eligible_at"):
            return deadline
        remaining = (
            parse_utc(str(budget["next_eligible_at"])).timestamp() - self.clock_fn()
        )
        if parse_utc(str(budget["next_eligible_at"])) > parse_utc(budget["allowance_deadline_at"]):
            raise ProviderSuspension("waiting_provider", {"invocation_id": invocation_id,
                "request_id": request_id, "reason": "cooldown_exceeds_allowance"})
        if remaining > 0:
            self._sleep_interruptible(remaining)
        return deadline

    def _backoff_delay(self, retry_index: int) -> float:
        return self.policy.delay_for_retry(retry_index, self._jitter)

    def _sleep_interruptible(self, delay: float) -> None:
        """Backoff in bounded slices; pause interrupts backoff immediately."""
        remaining = delay
        while remaining > 0:
            self._check_pause()
            slice_seconds = min(0.25, remaining)
            self.sleep_fn(slice_seconds)
            remaining -= slice_seconds

    def _check_pause(self) -> None:
        lane = _structure_lane()
        if lane is not None and lane.aborting():
            from simulation_engine.runtime.structures import _SectionAbort
            raise _SectionAbort()
        if self.pause_probe is not None and self.pause_probe():
            raise ProviderSuspension("paused", {"reason": "pause_requested_before_dispatch"})

    def _needs_attention(self, failure: TransportFailure, invocation_id: str) -> NeedsAttentionError:
        category = {
            "auth": "auth_error",
            "credit": "credit_error",
            "provider": "provider_error",
        }[failure.category]
        return NeedsAttentionError(
            category,
            failure.message,
            {"invocation_id": invocation_id, **failure.provider_detail},
        )

    def grant_retry_allowance(self, invocation_id: str, *, actor: str) -> bool:
        """Explicit ``Retry unresolved operation``: one new bounded allowance.

        Idempotent per control-request id at the control layer; retains
        cumulative accounting; changes no scientific invocation identity.
        """
        scope = self._budget_scope(invocation_id)
        budget = self.store.budget(scope)
        if budget is None:
            return False
        if budget.get("allowance_id", "").startswith(f"renewal::{actor}::"):
            return False
        now = utc_now_iso()
        self.store.save_budget(
            scope,
            {
                "allowance_id": f"renewal::{actor}::{now}",
                "allowance_started_at": now,
                "allowance_deadline_at": _iso_plus_seconds(
                    now, self._invocation_allowance_seconds(invocation_id)
                ),
                "attempts_in_allowance": 0,
                "cumulative_attempts": int(budget.get("cumulative_attempts", 0)),
                "next_eligible_at": budget.get("next_eligible_at"),
            }, admin=True,
        )
        self.store.record_control(
            "retry_unresolved_granted",
            {"invocation_id": invocation_id, "actor": actor, "granted_at": now},
        )
        return True

    def renew_allowance_after_stop(self, *, actor: str) -> list[str]:
        """Operator Continue: restart the clock for calls left open by a stop.

        Time with no worker running says nothing about the provider, so open
        calls get a fresh deadline. Attempts stay counted, a call with none
        left is not renewed, and a pending Retry-After cooldown is kept.
        """
        renewed: list[str] = []
        for budget in self.store.open_transport_budgets():
            if int(budget["attempts_in_allowance"]) >= self.policy.max_attempts:
                continue
            invocation_id = str(budget["scope"]).removeprefix("transport::")
            now = utc_now_iso()
            deadline = _iso_plus_seconds(now, self._invocation_allowance_seconds(invocation_id))
            self.store.save_budget(
                budget["scope"],
                {"allowance_started_at": now, "allowance_deadline_at": deadline},
                admin=True,
            )
            self.store.record_control(
                "allowance_renewed_after_stop",
                {
                    "invocation_id": invocation_id,
                    "actor": actor,
                    "renewed_at": now,
                    "allowance_deadline_at": deadline,
                    "attempts_in_allowance": int(budget["attempts_in_allowance"]),
                },
            )
            renewed.append(invocation_id)
        return renewed


def _resolve_prompt(
    prompt: Any,
    base_callable: Callable[..., Any],
    kwargs: dict[str, Any],
) -> tuple[str, dict[str, Any], str]:
    request_kwargs = {**getattr(base_callable, "request_defaults", {}),
                      **dict(kwargs.get("request_kwargs") or {})}
    system_message = str(kwargs.get("system_message", getattr(base_callable, "system_default", "")) or "")
    if isinstance(prompt, dict):
        resolved = prompt.get("prompt", "")
        if "system_message" in prompt:
            system_message = str(prompt.get("system_message") or "")
        if not isinstance(resolved, str):
            resolved = json.dumps(resolved, ensure_ascii=False)
        return str(resolved), request_kwargs, system_message
    return str(prompt), request_kwargs, system_message


def request_as_prepared(request: Mapping[str, Any]) -> Any:
    """Adapt a stored request row to the minimal parse interface."""
    from simulation_engine.llm.prepared_transport import PreparedRequest

    context = request.get("transport_context") or {}
    return PreparedRequest(
        provider=context.get("provider", "stored"),
        url=context.get("url", ""),
        payload=json.loads(request["prepared_bytes"]),
        payload_bytes=request["prepared_bytes"],
        model=str(request["model"]),
        system_message=str(request.get("system_message") or ""),
        request_kwargs=dict(request.get("request_kwargs") or {}),
        timeout=int(context.get("timeout", 120)),
        forced_tool=str(request.get("forced_tool") or ""),
        boundary_context=request.get("boundary_context"),
    )


def _response_raw_bytes(result: Any) -> bytes:
    raw = getattr(result, "raw_bytes", None)
    if raw is not None:
        return bytes(raw)
    data = getattr(result, "data", result)
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def _package_field(result: Any, field_name: str) -> Any:
    data = getattr(result, "data", result) if not isinstance(result, Mapping) else result
    if isinstance(data, Mapping):
        if field_name == "response_id":
            return data.get("id")
        if field_name == "response_model":
            return data.get("model")
        if field_name == "usage":
            return data.get("usage")
    return None


def _revision_of(request_id: str) -> int:
    try:
        return int(request_id.rsplit("#r", 1)[1])
    except (IndexError, ValueError):
        return 0


def _emit_preview(text: str) -> None:
    callback = text_delta_callback.get()
    if callback is not None and text:
        try:
            callback(text)
        except Exception:
            pass


def _iso_plus_seconds(iso_now: str, seconds: float) -> str:
    return _iso_from_timestamp(parse_utc(iso_now).timestamp() + float(seconds))


def _iso_from_timestamp(timestamp: float) -> str:
    return (
        datetime_from_timestamp(timestamp).isoformat().replace("+00:00", "Z")
    )


def datetime_from_timestamp(timestamp: float):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(timestamp, tz=timezone.utc)


__all__ = [
    "InvocationLedger",
    "InvocationScope",
    "current_scope",
    "invocation_scope",
]
