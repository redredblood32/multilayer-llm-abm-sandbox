"""Reconcile agent tools, harness executions, dispatch results and docking receipts."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .contracts import (
    ActionKind,
    ActorKind,
    Coverage,
    CoverageStatus,
    DeliveryMode,
    IssueSeverity,
    MatchMethod,
    SourceBundle,
    canonical_json,
    encode_typed_id,
    make_key,
    payload_digest,
    sanitize_detail,
)
from .store import InteractionStore

_BROADCAST_REASONS = frozenset({"broadcast_all", "broadcast_has_no_receivers"})
_LIFECYCLE_KINDS = frozenset({"temporary_exit", "terminate_self", "lifecycle"})
_LIFECYCLE_RECEIVERS = frozenset({"temporary_exit", "terminate"})


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def _explicit_kind_from_value(raw: Any) -> ActorKind | None:
    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    if norm == "generator":
        return ActorKind.GENERATOR
    if norm == "agent":
        return ActorKind.AGENT
    return None


def _load_agent_tool_calls(
    sources: SourceBundle,
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> bool:
    """Load simulation_tool_call_table into agent tools and dispatch."""
    if "simulation_tool_call_table" not in sources.present_context_tables:
        store.put_coverage(
            Coverage(
                component="source_agent_tools",
                status=CoverageStatus.UNAVAILABLE,
                row_count=None,
                reason="simulation_tool_call_table is absent from the simulation source.",
            )
        )
        return False

    row_count = 0
    for idx, row in enumerate(sources.iter_context_table("simulation_tool_call_table"), start=1):
        if cancel_check is not None and idx % 256 == 0:
            cancel_check()
        source_ref = f"simulation_tool_call_table:{idx}"
        agent_raw = row.get("agent_id")
        if not store.is_in_scope(agent_raw):
            continue
        receiver_raw = row.get("receiver_id")
        if (
            sources.scoped_agent_pairs is not None
            and receiver_raw is not None
            and receiver_raw != "ALL"
            and not store.is_in_scope(receiver_raw)
        ):
            continue
        row_count += 1

        context_id = str(row.get("decision_context_id") or "").strip()
        if not context_id:
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="agent_tool_missing_context",
                component="dispatch",
                source_ref=source_ref,
                detail="Agent tool call row lacks decision_context_id; skipped.",
            )
            continue

        sender_key, _ = store.resolve_actor(
            agent_raw,
            source_context_owner_key=store.context_owner(context_id),
            source_ref=f"{source_ref}:sender",
            component="dispatch",
        )
        receiver_key: str | None = None
        if receiver_raw is not None and receiver_raw != "ALL":
            receiver_key, _ = store.resolve_actor(
                receiver_raw,
                explicit_kind=_explicit_kind_from_value(row.get("receiver_element_type")),
                source_ref=f"{source_ref}:receiver",
                component="dispatch",
            )

        dp = _opt_int(row.get("decision_point"))
        tick = _opt_int(row.get("tick"))
        active_step = _opt_int(row.get("active_step"))
        if active_step is None:
            active_step = tick if tick is not None else 1
        step_id = str(row["step_id"]) if row.get("step_id") is not None else None
        result_ordinal = _opt_int(row.get("result_ordinal"))
        if result_ordinal is None:
            result_ordinal = idx
        raw_tid = row.get("tool_id")
        if raw_tid is None:
            raw_tid = result_ordinal
        tid_typed = encode_typed_id(raw_tid)
        allowed = 1 if bool(row.get("allowed", False)) else 0
        reason = str(row["reason"]) if row.get("reason") is not None else None
        c_hash = payload_digest(row.get("content"))

        is_broadcast = (reason in _BROADCAST_REASONS) or (receiver_raw == "ALL")
        mode = DeliveryMode.BROADCAST if is_broadcast else DeliveryMode.DIRECT
        requested_target_json = canonical_json("ALL") if is_broadcast else (
            canonical_json(receiver_raw) if receiver_raw is not None else None
        )

        tool_key = make_key(
            "tool",
            sources.simulation_run_id,
            "agent",
            context_id,
            active_step,
            tid_typed.id_type,
            tid_typed.id_json,
        )
        existing_tool = store.db.execute(
            "SELECT actor_key, mode, payload_ref, requested_target_json FROM tools WHERE tool_key = ?",
            (tool_key,),
        ).fetchone()
        if existing_tool is None:
            store.db.execute(
                "INSERT INTO tools("
                "tool_key, actor_key, context_id, activation_key, active_step, local_tool_id, "
                "tool_task_id, source_task_id, plan_index, dp, tick, step_id, action_kind, mode, "
                "requested_target_json, payload_ref, execution_status, source_ref"
                ") VALUES (?, ?, ?, NULL, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    tool_key,
                    sender_key,
                    context_id,
                    active_step,
                    str(raw_tid),
                    dp,
                    tick,
                    step_id,
                    ActionKind.COMMUNICATION.value,
                    mode.value,
                    requested_target_json,
                    c_hash,
                    "dispatched",
                    source_ref,
                ),
            )
        else:
            # Broadcast tools produce multiple dispatch rows; verify consistent sender and content.
            if existing_tool["actor_key"] != sender_key or existing_tool["payload_ref"] != c_hash:
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="inconsistent_agent_tool_rows",
                    component="tools",
                    source_ref=source_ref,
                    detail="Multiple simulation_tool_call_table rows share a tool key with differing sender or payload.",
                )
            elif mode == DeliveryMode.BROADCAST and existing_tool["mode"] != DeliveryMode.BROADCAST.value:
                store.db.execute(
                    "UPDATE tools SET mode = ?, requested_target_json = ? WHERE tool_key = ?",
                    (DeliveryMode.BROADCAST.value, canonical_json("ALL"), tool_key),
                )

        native_id = str(row["tool_call_id"]).strip() if row.get("tool_call_id") else None
        if native_id:
            dispatch_key = make_key("disp", sources.simulation_run_id, "agent", native_id)
        else:
            dispatch_key = make_key(
                "disp",
                sources.simulation_run_id,
                "agent",
                context_id,
                active_step,
                tid_typed.id_type,
                tid_typed.id_json,
                result_ordinal,
                receiver_key or "",
            )

        dedup_payload = [
            tool_key,
            sender_key,
            receiver_key,
            native_id,
            result_ordinal,
            allowed,
            reason,
            dp,
            tick,
            step_id,
            c_hash,
        ]
        dedup_state = store.check_dedup("dispatch", dispatch_key, dedup_payload)
        if dedup_state == "duplicate":
            continue
        if dedup_state == "conflict":
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="conflicting_duplicate_agent_dispatch",
                component="dispatch",
                source_ref=source_ref,
                detail="Conflicting duplicate agent dispatch row for the same stable key; quarantined.",
            )
            continue

        store.db.execute(
            "INSERT INTO dispatch("
            "dispatch_key, tool_key, sender_key, receiver_key, producer_result_id, "
            "result_ordinal, allowed, reason, attempt_ref, source_ref"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
            (
                dispatch_key,
                tool_key,
                sender_key,
                receiver_key,
                native_id,
                result_ordinal,
                allowed,
                reason,
                source_ref,
            ),
        )
        store.db.execute(
            "INSERT INTO _agent_dispatch_match("
            "dispatch_key, tool_key, context_id, active_step, local_tool_id_type, local_tool_id_json, "
            "result_ordinal, sender_key, receiver_key, dp, tick, step_id, content_hash, expected_status, native_id"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                dispatch_key,
                tool_key,
                context_id,
                active_step,
                tid_typed.id_type,
                tid_typed.id_json,
                result_ordinal,
                sender_key,
                receiver_key,
                dp,
                tick,
                step_id,
                c_hash,
                "landed" if allowed == 1 else "rejected",
                native_id,
            ),
        )

    store.put_coverage(
        Coverage(
            component="source_agent_tools",
            status=CoverageStatus.COMPLETE if sources.scope.get("mode") == "full_run" else CoverageStatus.PARTIAL,
            row_count=row_count,
            reason="Agent dispatch results from simulation_tool_call_table.",
        )
    )
    return True


def _load_harness_tools(
    sources: SourceBundle,
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> bool:
    """Reconcile tool_execution.generated_tools from harness_trace_table (including lifecycle tools)."""
    if "harness_trace_table" not in sources.present_context_tables:
        store.put_coverage(
            Coverage(
                component="source_harness",
                status=CoverageStatus.UNAVAILABLE,
                row_count=None,
                reason="harness_trace_table is absent from the simulation source.",
            )
        )
        return False

    tool_exec_rows = 0
    for idx, row in enumerate(sources.iter_context_table("harness_trace_table"), start=1):
        if cancel_check is not None and idx % 256 == 0:
            cancel_check()
        if str(row.get("role") or "").strip() != "tool_execution":
            continue
        agent_raw = row.get("agent_id")
        if not store.is_in_scope(agent_raw):
            continue
        tool_exec_rows += 1
        trace_id = str(row.get("trace_id") or f"row:{idx}")
        source_ref = f"harness_trace_table:{trace_id}"
        context_id = str(row.get("decision_context_id") or "").strip()
        if not context_id:
            continue
        actor_key, _ = store.resolve_actor(
            agent_raw,
            source_context_owner_key=store.context_owner(context_id),
            source_ref=f"{source_ref}:actor",
            component="tools",
        )
        dp = _opt_int(row.get("decision_point"))
        tick = _opt_int(row.get("tick"))
        step_id = str(row["step_id"]) if row.get("step_id") is not None else None
        output = row.get("output")
        if not isinstance(output, Mapping):
            continue
        generated_tools = output.get("generated_tools")
        if not isinstance(generated_tools, list):
            continue

        # Determine active_step without hardcoding 1: prefer explicit active_step, then tick,
        # or unique recorded active_step for this context in tools.
        harness_active_step = _opt_int(row.get("active_step"))
        if harness_active_step is None:
            existing_steps = [
                r[0]
                for r in store.db.execute(
                    "SELECT DISTINCT active_step FROM tools WHERE context_id = ? AND active_step IS NOT NULL",
                    (context_id,),
                ).fetchall()
            ]
            if tick is not None and tick in existing_steps:
                harness_active_step = tick
            elif len(existing_steps) == 1:
                harness_active_step = existing_steps[0]
            else:
                harness_active_step = tick if tick is not None else 1

        for gen_ord, item in enumerate(generated_tools, start=1):
            if not isinstance(item, Mapping):
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="malformed_harness_generated_tool",
                    component="tools",
                    source_ref=f"{source_ref}:gen:{gen_ord}",
                    detail="Harness generated_tools entry is not a JSON object.",
                )
                continue
            item_step = _opt_int(item.get("active_step"))
            active_step = item_step if item_step is not None else harness_active_step
            raw_tid = item.get("tool_id") if item.get("tool_id") is not None else gen_ord
            tid_typed = encode_typed_id(raw_tid)
            raw_recv = item.get("receiver_id")
            recv_cf = raw_recv.strip().casefold() if isinstance(raw_recv, str) else None
            raw_kind = str(item.get("_tool_kind") or item.get("action_kind") or "").strip().lower()
            is_lifecycle = (raw_kind in _LIFECYCLE_KINDS) or (recv_cf in _LIFECYCLE_RECEIVERS)

            # Never blindly zip execution_history to generated_tools; only retain explicit tool task fields.
            explicit_tool_task = item.get("_tool_task_id") or item.get("tool_task_id")
            explicit_source_task = item.get("_source_task_id") or item.get("source_task_id")
            c_hash = payload_digest(item.get("content"))
            requested_target_json = canonical_json(raw_recv) if raw_recv is not None else None

            comm_tool_key = make_key(
                "tool",
                sources.simulation_run_id,
                "agent",
                context_id,
                active_step,
                tid_typed.id_type,
                tid_typed.id_json,
            )
            existing = store.db.execute(
                "SELECT tool_key, action_kind, mode, requested_target_json, payload_ref FROM tools WHERE tool_key = ?",
                (comm_tool_key,),
            ).fetchone()

            if is_lifecycle:
                if existing is not None:
                    store.record_issue(
                        severity=IssueSeverity.WARNING,
                        code="lifecycle_tool_id_collision",
                        component="tools",
                        source_ref=f"{source_ref}:gen:{gen_ord}",
                        detail="Lifecycle tool ordinal collided with a communication tool key; kept under a separate lifecycle key.",
                    )
                life_key = make_key(
                    "tool",
                    sources.simulation_run_id,
                    "agent_lifecycle",
                    context_id,
                    active_step,
                    gen_ord,
                )
                dedup_state = store.check_dedup(
                    "tools",
                    life_key,
                    [actor_key, context_id, active_step, str(raw_tid), requested_target_json, c_hash],
                )
                if dedup_state == "duplicate":
                    continue
                if dedup_state == "conflict":
                    store.record_issue(
                        severity=IssueSeverity.ERROR,
                        code="conflicting_duplicate_lifecycle_tool",
                        component="tools",
                        source_ref=f"{source_ref}:gen:{gen_ord}",
                        detail="Conflicting duplicate lifecycle tool for the same context and ordinal; quarantined.",
                    )
                    continue
                store.db.execute(
                    "INSERT INTO tools("
                    "tool_key, actor_key, context_id, activation_key, active_step, local_tool_id, "
                    "tool_task_id, source_task_id, plan_index, dp, tick, step_id, action_kind, mode, "
                    "requested_target_json, payload_ref, execution_status, source_ref"
                    ") VALUES (?, ?, ?, NULL, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        life_key,
                        actor_key,
                        context_id,
                        active_step,
                        str(raw_tid),
                        str(explicit_tool_task) if explicit_tool_task is not None else None,
                        str(explicit_source_task) if explicit_source_task is not None else None,
                        dp,
                        tick,
                        step_id,
                        ActionKind.LIFECYCLE.value,
                        DeliveryMode.NONE.value,
                        requested_target_json,
                        c_hash,
                        "completed",
                        f"{source_ref}:gen:{gen_ord}",
                    ),
                )
                continue

            # Communication tool from harness
            harness_mode = (
                DeliveryMode.BROADCAST
                if raw_recv == "ALL"
                else (DeliveryMode.DIRECT if raw_recv is not None else DeliveryMode.UNKNOWN)
            )
            if existing is not None:
                if existing["payload_ref"] != c_hash:
                    store.record_issue(
                        severity=IssueSeverity.WARNING,
                        code="harness_tool_payload_mismatch",
                        component="tools",
                        source_ref=f"{source_ref}:gen:{gen_ord}",
                        detail="Harness generated_tools content differs from simulation_tool_call_table payload.",
                    )
                # Preserve broadcast mode even for single-recipient broadcasts.
                new_mode = (
                    DeliveryMode.BROADCAST.value
                    if harness_mode == DeliveryMode.BROADCAST
                    else existing["mode"]
                )
                store.db.execute(
                    "UPDATE tools SET mode = ?, requested_target_json = COALESCE(?, requested_target_json), "
                    "tool_task_id = COALESCE(tool_task_id, ?), source_task_id = COALESCE(source_task_id, ?) "
                    "WHERE tool_key = ?",
                    (
                        new_mode,
                        requested_target_json,
                        str(explicit_tool_task) if explicit_tool_task is not None else None,
                        str(explicit_source_task) if explicit_source_task is not None else None,
                        comm_tool_key,
                    ),
                )
            else:
                store.db.execute(
                    "INSERT INTO tools("
                    "tool_key, actor_key, context_id, activation_key, active_step, local_tool_id, "
                    "tool_task_id, source_task_id, plan_index, dp, tick, step_id, action_kind, mode, "
                    "requested_target_json, payload_ref, execution_status, source_ref"
                    ") VALUES (?, ?, ?, NULL, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        comm_tool_key,
                        actor_key,
                        context_id,
                        active_step,
                        str(raw_tid),
                        str(explicit_tool_task) if explicit_tool_task is not None else None,
                        str(explicit_source_task) if explicit_source_task is not None else None,
                        dp,
                        tick,
                        step_id,
                        ActionKind.COMMUNICATION.value,
                        harness_mode.value,
                        requested_target_json,
                        c_hash,
                        "harness_only",
                        f"{source_ref}:gen:{gen_ord}",
                    ),
                )

    store.put_coverage(
        Coverage(
            component="source_harness",
            status=CoverageStatus.COMPLETE if sources.scope.get("mode") == "full_run" else CoverageStatus.PARTIAL,
            row_count=tool_exec_rows,
            reason="Tool execution rows from harness_trace_table.",
        )
    )
    return True


def _reconcile_agent_docking(
    store: InteractionStore,
    *,
    docking_id: str,
    source_context_id: str | None,
    result_ordinal: int | None,
    sender_key: str,
    receiver_key: str,
    dp: int | None,
    tick: int | None,
    step_id: str | None,
    content_hash: str,
    delivery_status: str,
    native_tool_call_id: str | None,
    has_agent_tools: bool,
) -> tuple[str | None, MatchMethod]:
    if not has_agent_tools:
        return None, MatchMethod.UNAVAILABLE

    candidates = []
    used_native = False
    if native_tool_call_id:
        candidates = store.db.execute(
            "SELECT * FROM _agent_dispatch_match WHERE native_id = ?",
            (native_tool_call_id,),
        ).fetchall()
        used_native = bool(candidates)

    if not candidates and source_context_id is not None and result_ordinal is not None:
        candidates = store.db.execute(
            "SELECT * FROM _agent_dispatch_match "
            "WHERE context_id = ? AND result_ordinal = ? AND sender_key = ? AND receiver_key = ?",
            (source_context_id, result_ordinal, sender_key, receiver_key),
        ).fetchall()

    if not candidates:
        store.record_issue(
            severity=IssueSeverity.WARNING,
            code="unmatched_agent_docking",
            component="docking",
            source_ref=docking_id,
            detail="Agent docking receipt has no matching simulation_tool_call_table dispatch row.",
        )
        return None, MatchMethod.UNMATCHED

    if len(candidates) > 1:
        store.record_issue(
            severity=IssueSeverity.WARNING,
            code="ambiguous_agent_docking",
            component="docking",
            source_ref=docking_id,
            detail="Multiple agent dispatch rows match the same docking receipt; link left unresolved.",
        )
        return None, MatchMethod.AMBIGUOUS

    cand = candidates[0]
    mismatches = []
    if dp is not None and cand["dp"] is not None and cand["dp"] != dp:
        mismatches.append("dp")
    if tick is not None and cand["tick"] is not None and cand["tick"] != tick:
        mismatches.append("tick")
    if step_id is not None and cand["step_id"] is not None and cand["step_id"] != step_id:
        mismatches.append("step_id")
    if cand["content_hash"] != content_hash:
        mismatches.append("content")
    if cand["expected_status"] != delivery_status:
        mismatches.append("delivery_status")
    if mismatches:
        store.record_issue(
            severity=IssueSeverity.WARNING,
            code="agent_docking_field_mismatch",
            component="docking",
            source_ref=docking_id,
            detail=f"Agent docking receipt disagreed with dispatch on {', '.join(mismatches)}; link left unresolved.",
        )
        return None, MatchMethod.AMBIGUOUS

    # Ensure 1-to-1 dispatch_key uniqueness in docking.
    already = store.db.execute(
        "SELECT docking_id FROM docking WHERE dispatch_key = ?", (cand["dispatch_key"],)
    ).fetchone()
    if already is not None:
        store.record_issue(
            severity=IssueSeverity.ERROR,
            code="duplicate_agent_dispatch_link",
            component="docking",
            source_ref=docking_id,
            detail="Agent dispatch row already linked to another docking receipt; left unresolved.",
        )
        return None, MatchMethod.AMBIGUOUS

    return cand["dispatch_key"], (MatchMethod.NATIVE_ID if used_native else MatchMethod.UNIQUE_COMPOSITE)


def _reconcile_generator_dockings(
    sources: SourceBundle,
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Bidirectionally reconcile generator dispatches against pending generator docking rows."""
    trace_available = sources.companion_status in {
        CoverageStatus.COMPLETE,
        CoverageStatus.UNVERIFIED,
        CoverageStatus.PARTIAL,
    }
    if not trace_available:
        # Leave generator-side docking rows as match_method='unavailable' (already set).
        return

    # Pass 1: native common result ID match (unique in both directions).
    native_pairs = store.db.execute(
        """
        WITH d_cnt AS (
          SELECT native_id, COUNT(*) AS n FROM _docking_pending_gen
          WHERE native_id IS NOT NULL GROUP BY native_id
        ),
        g_cnt AS (
          SELECT native_id, COUNT(*) AS n FROM _gen_dispatch_match
          WHERE native_id IS NOT NULL GROUP BY native_id
        )
        SELECT d.docking_id, g.dispatch_key, d.sender_key AS ds, g.sender_key AS gs,
               d.receiver_key AS dr, g.receiver_key AS gr, d.dp AS ddp, g.dp AS gdp,
               d.tick AS dt, g.tick AS gt, d.native_id, d_cnt.n AS dn, g_cnt.n AS gn
        FROM _docking_pending_gen d
        JOIN _gen_dispatch_match g ON g.native_id = d.native_id
        JOIN d_cnt ON d_cnt.native_id = d.native_id
        JOIN g_cnt ON g_cnt.native_id = g.native_id
        """
    ).fetchall()

    resolved_dockings: set[str] = set()
    resolved_dispatches: set[str] = set()
    for row in native_pairs:
        if row["dn"] == 1 and row["gn"] == 1 and (
            row["ds"] == row["gs"]
            and row["dr"] == row["gr"]
            and (row["ddp"] is None or row["gdp"] is None or row["ddp"] == row["gdp"])
            and (row["dt"] is None or row["gt"] is None or row["dt"] == row["gt"])
        ):
            store.db.execute(
                "UPDATE docking SET dispatch_key = ?, match_method = ? WHERE docking_id = ?",
                (row["dispatch_key"], MatchMethod.NATIVE_ID.value, row["docking_id"]),
            )
            resolved_dockings.add(row["docking_id"])
            resolved_dispatches.add(row["dispatch_key"])
        else:
            store.db.execute(
                "UPDATE docking SET match_method = ? WHERE docking_id = ?",
                (MatchMethod.AMBIGUOUS.value, row["docking_id"]),
            )
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="ambiguous_generator_native_id",
                component="docking",
                source_ref=row["docking_id"],
                detail="Native generator result ID was non-unique or disagreed on endpoints/coordinates.",
            )
            resolved_dockings.add(row["docking_id"])

    if resolved_dockings:
        store.db.executemany(
            "DELETE FROM _docking_pending_gen WHERE docking_id = ?",
            [(did,) for did in resolved_dockings],
        )
    if resolved_dispatches:
        store.db.executemany(
            "DELETE FROM _gen_dispatch_match WHERE dispatch_key = ?",
            [(dk,) for dk in resolved_dispatches],
        )

    # Pass 2: bidirectional unique composite match on
    # (sender_key, dp, tick, step_id, receiver_key, content_hash, delivery_status).
    if cancel_check is not None:
        cancel_check()

    comp_rows = store.db.execute(
        """
        WITH d_grp AS (
          SELECT sender_key, dp, tick, step_id, receiver_key, content_hash, delivery_status,
                 COUNT(*) AS dn, MIN(docking_id) AS single_docking
          FROM _docking_pending_gen
          GROUP BY sender_key, dp, tick, step_id, receiver_key, content_hash, delivery_status
        ),
        g_grp AS (
          SELECT sender_key, dp, tick, step_id, receiver_key, content_hash, expected_status,
                 COUNT(*) AS gn, MIN(dispatch_key) AS single_dispatch
          FROM _gen_dispatch_match
          WHERE receiver_key IS NOT NULL
          GROUP BY sender_key, dp, tick, step_id, receiver_key, content_hash, expected_status
        )
        SELECT d_grp.sender_key, d_grp.dp, d_grp.tick, d_grp.step_id, d_grp.receiver_key,
               d_grp.content_hash, d_grp.delivery_status, d_grp.dn, d_grp.single_docking,
               COALESCE(g_grp.gn, 0) AS gn, g_grp.single_dispatch
        FROM d_grp
        LEFT JOIN g_grp
          ON g_grp.sender_key = d_grp.sender_key
         AND g_grp.dp IS d_grp.dp
         AND g_grp.tick IS d_grp.tick
         AND g_grp.step_id IS d_grp.step_id
         AND g_grp.receiver_key = d_grp.receiver_key
         AND g_grp.content_hash = d_grp.content_hash
         AND g_grp.expected_status = d_grp.delivery_status
        """
    ).fetchall()

    matched_docking_ids: list[tuple[str]] = []
    matched_dispatch_keys: list[tuple[str]] = []
    for row in comp_rows:
        dn, gn = row["dn"], row["gn"]
        if dn == 1 and gn == 1:
            store.db.execute(
                "UPDATE docking SET dispatch_key = ?, match_method = ? WHERE docking_id = ?",
                (row["single_dispatch"], MatchMethod.UNIQUE_COMPOSITE.value, row["single_docking"]),
            )
            matched_docking_ids.append((row["single_docking"],))
            matched_dispatch_keys.append((row["single_dispatch"],))
        elif gn >= 1:
            # Ambiguous in at least one direction: preserve all rows separately with dispatch_key NULL.
            affected = store.db.execute(
                "SELECT docking_id FROM _docking_pending_gen "
                "WHERE sender_key = ? AND dp IS ? AND tick IS ? AND step_id IS ? "
                "AND receiver_key = ? AND content_hash = ? AND delivery_status = ?",
                (
                    row["sender_key"],
                    row["dp"],
                    row["tick"],
                    row["step_id"],
                    row["receiver_key"],
                    row["content_hash"],
                    row["delivery_status"],
                ),
            ).fetchall()
            for (did,) in affected:
                store.db.execute(
                    "UPDATE docking SET match_method = ? WHERE docking_id = ?",
                    (MatchMethod.AMBIGUOUS.value, did),
                )
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="ambiguous_generator_dispatch",
                component="docking",
                source_ref=f"dp={row['dp']}:tick={row['tick']}:{row['step_id'] or ''}",
                affected_count=len(affected),
                detail=(
                    f"Composite match between {gn} generator dispatch(es) and {dn} docking receipt(s) "
                    "is non-unique; dispatch_key left null."
                ),
            )
            matched_docking_ids.extend((did,) for (did,) in affected)
            # Mark all matching dispatches in this ambiguous group as consumed from unmatched reporting.
            amb_dispatches = store.db.execute(
                "SELECT dispatch_key FROM _gen_dispatch_match "
                "WHERE sender_key = ? AND dp IS ? AND tick IS ? AND step_id IS ? "
                "AND receiver_key = ? AND content_hash = ? AND expected_status = ?",
                (
                    row["sender_key"],
                    row["dp"],
                    row["tick"],
                    row["step_id"],
                    row["receiver_key"],
                    row["content_hash"],
                    row["delivery_status"],
                ),
            ).fetchall()
            matched_dispatch_keys.extend((dk,) for (dk,) in amb_dispatches)
        else:
            # gn == 0: docking receipt with no matching generator dispatch.
            affected = store.db.execute(
                "SELECT docking_id FROM _docking_pending_gen "
                "WHERE sender_key = ? AND dp IS ? AND tick IS ? AND step_id IS ? "
                "AND receiver_key = ? AND content_hash = ? AND delivery_status = ?",
                (
                    row["sender_key"],
                    row["dp"],
                    row["tick"],
                    row["step_id"],
                    row["receiver_key"],
                    row["content_hash"],
                    row["delivery_status"],
                ),
            ).fetchall()
            for (did,) in affected:
                store.db.execute(
                    "UPDATE docking SET match_method = ? WHERE docking_id = ?",
                    (MatchMethod.UNMATCHED.value, did),
                )
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="unmatched_generator_docking",
                    component="docking",
                    source_ref=did,
                    detail="Generator docking receipt has no matching generator_behaviour.csv dispatch row.",
                )
            matched_docking_ids.extend((did,) for (did,) in affected)

    if matched_docking_ids:
        store.db.executemany(
            "DELETE FROM _docking_pending_gen WHERE docking_id = ?", matched_docking_ids
        )
    if matched_dispatch_keys:
        store.db.executemany(
            "DELETE FROM _gen_dispatch_match WHERE dispatch_key = ?", matched_dispatch_keys
        )

    # Report any remaining allowed generator dispatches that never appeared in docking (when docking is available).
    if "docking_protocol_table" in sources.present_context_tables:
        unmatched_allowed = store.db.execute(
            "SELECT dispatch_key, dp, tick, step_id FROM _gen_dispatch_match WHERE expected_status = 'landed'"
        ).fetchall()
        for row in unmatched_allowed:
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="unmatched_generator_dispatch",
                component="dispatch",
                source_ref=row["dispatch_key"],
                detail=(
                    f"Allowed generator dispatch at dp={row['dp']}, tick={row['tick']} "
                    "had no matching docking receipt."
                ),
            )


def build_interactions(
    sources: SourceBundle,
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Populate agent tools/dispatch, producer docking receipts and reconcile all links."""
    has_agent_tools = _load_agent_tool_calls(sources, store, cancel_check=cancel_check)
    _load_harness_tools(sources, store, cancel_check=cancel_check)

    if "docking_protocol_table" not in sources.present_context_tables:
        store.put_coverage(
            Coverage(
                component="source_docking",
                status=CoverageStatus.UNAVAILABLE,
                row_count=None,
                reason="docking_protocol_table is absent from the simulation source.",
            )
        )
        return

    trace_available = sources.companion_status in {
        CoverageStatus.COMPLETE,
        CoverageStatus.UNVERIFIED,
        CoverageStatus.PARTIAL,
    }
    docking_count = 0
    for idx, row in enumerate(sources.iter_context_table("docking_protocol_table"), start=1):
        if cancel_check is not None and idx % 256 == 0:
            cancel_check()
        raw_did = row.get("docking_id")
        docking_id = str(raw_did).strip() if raw_did is not None and str(raw_did).strip() else f"docking_row:{idx}"
        payload = row.get("payload")
        if not isinstance(payload, Mapping):
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="malformed_docking_payload",
                component="docking",
                source_ref=docking_id,
                detail="Docking row payload is not a JSON object; row skipped.",
            )
            continue
        sender_raw = payload.get("sender_id")
        receiver_raw = payload.get("receiver_id")
        if sources.scoped_agent_pairs is not None:
            if not (store.is_in_scope(sender_raw) and store.is_in_scope(receiver_raw)):
                continue

        delivery_status = str(row.get("delivery_status") or "").strip().lower()
        if delivery_status not in {"landed", "rejected"}:
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="invalid_docking_status",
                component="docking",
                source_ref=docking_id,
                detail=f"Docking row has invalid delivery_status {delivery_status!r}; row skipped.",
            )
            continue

        dedup_state = store.check_dedup("docking", docking_id, row)
        if dedup_state == "duplicate":
            continue
        if dedup_state == "conflict":
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="conflicting_duplicate_docking",
                component="docking",
                source_ref=docking_id,
                detail="Conflicting duplicate docking_id with different content; quarantined.",
            )
            continue

        docking_count += 1
        source_context_id = (
            str(row["decision_context_id"]).strip()
            if row.get("decision_context_id") is not None and str(row.get("decision_context_id")).strip()
            else None
        )
        exec_scope = str(row["execution_scope"]) if row.get("execution_scope") is not None else None
        explicit_sender_kind = _explicit_kind_from_value(row.get("sender_element_type"))
        if explicit_sender_kind is None and exec_scope == "generator":
            explicit_sender_kind = ActorKind.GENERATOR
        explicit_receiver_kind = _explicit_kind_from_value(row.get("receiver_element_type"))

        sender_key, sender_kind = store.resolve_actor(
            sender_raw,
            explicit_kind=explicit_sender_kind,
            source_context_owner_key=store.context_owner(source_context_id),
            source_ref=f"{docking_id}:sender",
            component="docking",
        )
        receiver_key, _ = store.resolve_actor(
            receiver_raw,
            explicit_kind=explicit_receiver_kind,
            source_ref=f"{docking_id}:receiver",
            component="docking",
        )

        capture_seq = _opt_int(row.get("capture_sequence"))
        result_ordinal = _opt_int(row.get("result_ordinal"))
        dp = _opt_int(row.get("decision_point"))
        tick = _opt_int(row.get("tick"))
        step_id = str(row["step_id"]) if row.get("step_id") is not None else None
        sender_mem_id = (
            str(row["sender_memory_event_id"]).strip()
            if row.get("sender_memory_event_id") is not None and str(row.get("sender_memory_event_id")).strip()
            else None
        )
        receiver_mem_id = (
            str(row["receiver_memory_event_id"]).strip()
            if row.get("receiver_memory_event_id") is not None and str(row.get("receiver_memory_event_id")).strip()
            else None
        )
        c_hash = payload_digest(payload.get("content"))
        narrative = str(payload["narrative"]) if payload.get("narrative") is not None else None
        native_result_id = (
            row.get("dispatch_id")
            or row.get("tool_call_id")
            or row.get("producer_result_id")
            or row.get("result_id")
        )
        native_id_str = str(native_result_id).strip() if native_result_id is not None and str(native_result_id).strip() else None

        dispatch_key: str | None = None
        match_method = MatchMethod.UNAVAILABLE
        defer_to_generator = False

        if source_context_id is not None or sender_kind == ActorKind.AGENT:
            dispatch_key, match_method = _reconcile_agent_docking(
                store,
                docking_id=docking_id,
                source_context_id=source_context_id,
                result_ordinal=result_ordinal,
                sender_key=sender_key,
                receiver_key=receiver_key,
                dp=dp,
                tick=tick,
                step_id=step_id,
                content_hash=c_hash,
                delivery_status=delivery_status,
                native_tool_call_id=native_id_str,
                has_agent_tools=has_agent_tools,
            )
        elif sender_kind == ActorKind.GENERATOR:
            defer_to_generator = True
            match_method = MatchMethod.UNAVAILABLE
        else:
            # Unknown sender (e.g. generator trace absent, or unclassified non-agent sender).
            match_method = MatchMethod.UNMATCHED if trace_available else MatchMethod.UNAVAILABLE
            if trace_available:
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="unclassified_docking_sender",
                    component="docking",
                    source_ref=docking_id,
                    detail="Docking sender is absent from both agent inventory and generator trace; left unmatched.",
                )

        store.db.execute(
            "INSERT INTO docking("
            "docking_id, dispatch_key, sender_key, receiver_key, capture_sequence, result_ordinal, "
            "dp, tick, step_id, execution_scope, source_context_id, delivery_status, "
            "sender_memory_event_id, receiver_memory_event_id, match_method, payload_ref, narrative"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                docking_id,
                dispatch_key,
                sender_key,
                receiver_key,
                capture_seq,
                result_ordinal,
                dp,
                tick,
                step_id,
                exec_scope,
                source_context_id,
                delivery_status,
                sender_mem_id,
                receiver_mem_id,
                match_method.value,
                c_hash,
                narrative,
            ),
        )
        if defer_to_generator:
            store.db.execute(
                "INSERT INTO _docking_pending_gen("
                "docking_id, sender_key, dp, tick, step_id, receiver_key, content_hash, delivery_status, native_id"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    docking_id,
                    sender_key,
                    dp,
                    tick,
                    step_id,
                    receiver_key,
                    c_hash,
                    delivery_status,
                    native_id_str,
                ),
            )

    _reconcile_generator_dockings(sources, store, cancel_check=cancel_check)

    store.put_coverage(
        Coverage(
            component="source_docking",
            status=CoverageStatus.COMPLETE if sources.scope.get("mode") == "full_run" else CoverageStatus.PARTIAL,
            row_count=docking_count,
            reason="Producer docking receipts from docking_protocol_table.",
        )
    )
