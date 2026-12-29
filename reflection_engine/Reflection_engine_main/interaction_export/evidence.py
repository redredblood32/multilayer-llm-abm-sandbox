"""Resolve receiver memory inputs, explicit task citations and per-context counts."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from reflection_engine.Reflection_engine_main.v2_contract import (
    MEMORY_SUMMARY_TYPES,
    catalogue_alias,
)

from .contracts import (
    ActorKind,
    Coverage,
    CoverageStatus,
    DeliveryMode,
    IssueSeverity,
    MatchMethod,
    SourceBundle,
    encode_typed_id,
    make_key,
)
from .store import InteractionStore


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def _is_inbound_memory_item(item: Mapping[str, Any]) -> bool:
    event_type = str(item.get("event_type") or "").strip().lower()
    direction = str(item.get("direction") or "").strip().lower()
    return event_type == "inbound_message" or direction in {"inbound", "incoming", "received"}


def _is_summary_item(item: Mapping[str, Any]) -> bool:
    event_type = str(item.get("event_type") or "").strip().lower()
    return item.get("summary_id") is not None or event_type in MEMORY_SUMMARY_TYPES


def _load_measurement_evidence_index(
    sources: SourceBundle,
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> bool:
    """Index Reflection measurement evidence_catalog_table and chain_step_table on disk."""
    if not sources.has_evidence_tables:
        store.put_coverage(
            Coverage(
                component="source_evidence",
                status=CoverageStatus.UNAVAILABLE,
                row_count=None,
                reason="Reflection evidence_catalog_table/chain_step_table unavailable; task evidence_chain used directly.",
            )
        )
        return False

    store.db.executescript(
        """
        CREATE TABLE _meas_evidence (
          evidence_ref_id TEXT PRIMARY KEY,
          context_id TEXT NOT NULL,
          task_id TEXT NOT NULL,
          raw_alias TEXT NOT NULL,
          memory_event_id TEXT
        );
        CREATE TABLE _meas_chain_steps (
          context_id TEXT NOT NULL,
          task_id TEXT NOT NULL,
          chain_position INTEGER NOT NULL,
          evidence_ref_id TEXT,
          raw_alias TEXT,
          reasoning_stage TEXT,
          PRIMARY KEY(context_id, task_id, chain_position)
        );
        """
    )

    ev_count = 0
    for idx, row in enumerate(sources.iter_evidence_catalog(), start=1):
        if cancel_check is not None and idx % 512 == 0:
            cancel_check()
        if str(row.get("raw_family") or "").strip().upper() != "M":
            continue
        ev_id = str(row.get("evidence_ref_id") or "").strip()
        ctx_id = str(row.get("decision_context_id") or "").strip()
        task_id = str(row.get("task_id") or "").strip()
        raw_alias = str(row.get("raw_alias") or "").strip()
        if not (ev_id and ctx_id and task_id and raw_alias):
            continue
        mem_ev = row.get("memory_event_id")
        store.db.execute(
            "INSERT OR IGNORE INTO _meas_evidence VALUES (?, ?, ?, ?, ?)",
            (ev_id, ctx_id, task_id, raw_alias, str(mem_ev) if mem_ev is not None else None),
        )
        ev_count += 1

    ch_count = 0
    for idx, row in enumerate(sources.iter_chain_steps(), start=1):
        if cancel_check is not None and idx % 512 == 0:
            cancel_check()
        ctx_id = str(row.get("decision_context_id") or "").strip()
        task_id = str(row.get("task_id") or "").strip()
        pos = _opt_int(row.get("chain_position"))
        if not (ctx_id and task_id and pos is not None):
            continue
        store.db.execute(
            "INSERT OR IGNORE INTO _meas_chain_steps VALUES (?, ?, ?, ?, ?, ?)",
            (
                ctx_id,
                task_id,
                pos,
                str(row["evidence_ref_id"]) if row.get("evidence_ref_id") is not None else None,
                str(row["raw_alias"]) if row.get("raw_alias") is not None else None,
                str(row["reasoning_stage"]) if row.get("reasoning_stage") is not None else None,
            ),
        )
        ch_count += 1

    store.put_coverage(
        Coverage(
            component="source_evidence",
            status=CoverageStatus.COMPLETE,
            row_count=ev_count + ch_count,
            source_hash=sources.measurement_hash,
            source_version=sources.measurement_version,
            reason="Validated against Reflection evidence_catalog_table and chain_step_table.",
        )
    )
    return True


def _classify_inbound_event_bucket(
    store: InteractionStore,
    *,
    docking_id: str | None,
    source_agent_id: Any,
    source_element_type: Any,
) -> str:
    """Return 'peer', 'generator_directed', 'generator_broadcast', or 'unknown'."""
    if docking_id is not None:
        row = store.db.execute(
            """
            SELECT a.kind AS sender_kind, t.mode AS tool_mode
            FROM docking d
            JOIN actors a ON a.actor_key = d.sender_key
            LEFT JOIN dispatch x ON x.dispatch_key = d.dispatch_key
            LEFT JOIN tools t ON t.tool_key = x.tool_key
            WHERE d.docking_id = ?
            """,
            (docking_id,),
        ).fetchone()
        if row is not None:
            sender_kind = row["sender_kind"]
            tool_mode = row["tool_mode"]
            if sender_kind == ActorKind.AGENT.value:
                return "peer"
            if sender_kind == ActorKind.GENERATOR.value:
                if tool_mode == DeliveryMode.BROADCAST.value:
                    return "generator_broadcast"
                if tool_mode == DeliveryMode.DIRECT.value:
                    return "generator_directed"
                # Never classify every generator as a broadcaster when mode is unavailable.
                return "unknown"
            return "unknown"

    # Docking link unavailable: fall back strictly to authoritative agent inventory.
    if source_agent_id is not None and not isinstance(source_agent_id, (bool, dict, list, tuple)):
        try:
            typed = encode_typed_id(source_agent_id)
            auth = store._authoritative_by_typed.get(typed.pair, {})
            if len(auth) == 1 and ActorKind.AGENT.value in auth:
                return "peer"
        except Exception:
            pass
    return "unknown"


def link_evidence(
    sources: SourceBundle,
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Resolve receiver memory appearances, explicit task citations and context counts."""
    has_evidence_tables = _load_measurement_evidence_index(sources, store, cancel_check=cancel_check)
    has_docking = "docking_protocol_table" in sources.present_context_tables

    if not sources.has_memory_view:
        store.put_coverage(
            Coverage(
                component="source_memory",
                status=CoverageStatus.UNAVAILABLE,
                row_count=None,
                reason="Frozen decision memory_view is unavailable in the simulation source.",
            )
        )
        # Still register decision contexts with has_memory_view=0 so Context counts marks them unavailable.
        for agent_owner, agent in sources.iter_agents():
            receiver_key, _ = store.resolve_actor(agent["agent_id"], component="inputs")
            for _, decision in sources.iter_decisions(agent_owner):
                ctx_id = str(decision.get("decision_context_id") or "").strip()
                if ctx_id:
                    store.db.execute(
                        "INSERT OR IGNORE INTO _contexts VALUES (?, ?, ?, ?, 0, 0)",
                        (ctx_id, receiver_key, _opt_int(decision.get("decision_point")), _opt_int(decision.get("tick"))),
                    )
        return

    memory_rows_seen = 0
    for agent_owner, agent in sources.iter_agents():
        receiver_typed = encode_typed_id(agent["agent_id"])
        receiver_key = store.register_actor(
            ActorKind.AGENT,
            receiver_typed,
            role=str(agent.get("agent_type")) if agent.get("agent_type") is not None else None,
            identity_source="agent_inventory",
        )
        for d_idx, (decision_owner, decision) in enumerate(sources.iter_decisions(agent_owner), start=1):
            if cancel_check is not None and d_idx % 64 == 0:
                cancel_check()
            context_id = str(decision.get("decision_context_id") or "").strip()
            if not context_id:
                continue
            input_dp = _opt_int(decision.get("decision_point"))
            input_tick = _opt_int(decision.get("tick"))

            # For in-memory sources, detect per-decision missing memory_view explicitly.
            dec_has_mem = True
            if sources.source_kind == "in_memory" and not isinstance(decision.get("memory_view"), list):
                dec_has_mem = False

            tasks_for_decision = list(sources.iter_tasks(decision_owner))
            has_complete_chains = all(
                isinstance((t.get("responder") or {}).get("evidence_chain"), list)
                for t in tasks_for_decision
                if str(t.get("status") or "").strip().lower() == "completed"
            )
            store.db.execute(
                "INSERT OR REPLACE INTO _contexts VALUES (?, ?, ?, ?, ?, ?)",
                (context_id, receiver_key, input_dp, input_tick, int(dec_has_mem), int(has_complete_chains)),
            )

            if not dec_has_mem:
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="missing_decision_memory_view",
                    component="inputs",
                    source_ref=context_id,
                    detail="Decision has no frozen memory_view array; context exposure counts are unavailable.",
                )
                continue

            # Map local alias -> (input_key, memory_event_id) strictly within THIS context_id.
            alias_to_input: dict[str, tuple[str, str | None]] = {}

            for ordinal, item in sources.iter_memory_view(decision_owner):
                memory_rows_seen += 1
                alias = catalogue_alias("M", item, ordinal)
                is_inbound = _is_inbound_memory_item(item)
                is_summary = _is_summary_item(item)

                # Summaries with no attributable event are preserved as unresolved inputs if inbound or summary.
                if not is_inbound and not is_summary:
                    continue

                raw_event_id = item.get("memory_event_id")
                memory_event_id = (
                    str(raw_event_id).strip()
                    if raw_event_id is not None and str(raw_event_id).strip()
                    else None
                )
                expansion_ordinal = _opt_int(item.get("memory_expansion_ordinal"))
                source_agent_id = item.get("source_agent_id")
                source_dp = _opt_int(item.get("decision_point"))
                source_tick = _opt_int(item.get("tick"))
                mem_status = str(item.get("status") or "").strip().lower()

                docking_id: str | None = None
                match_method = MatchMethod.UNRESOLVED

                if is_summary and memory_event_id is None:
                    match_method = MatchMethod.UNRESOLVED
                elif memory_event_id is None:
                    match_method = MatchMethod.UNRESOLVED
                    store.record_issue(
                        severity=IssueSeverity.WARNING,
                        code="inbound_memory_missing_event_id",
                        component="inputs",
                        source_ref=f"{context_id}:{alias}",
                        detail="Inbound memory_view item lacks memory_event_id; preserved as unresolved.",
                    )
                elif not has_docking:
                    match_method = MatchMethod.UNAVAILABLE
                else:
                    # Join strictly by typed receiver_key + receiver_memory_event_id (no cross-recipient collision).
                    candidates = store.db.execute(
                        """
                        SELECT d.docking_id, d.sender_key, d.dp, d.tick, d.delivery_status,
                               a.id_type AS sender_id_type, a.id_json AS sender_id_json
                        FROM docking d
                        JOIN actors a ON a.actor_key = d.sender_key
                        WHERE d.receiver_key = ? AND d.receiver_memory_event_id = ?
                        """,
                        (receiver_key, memory_event_id),
                    ).fetchall()
                    if len(candidates) == 1:
                        cand = candidates[0]
                        consistent = True
                        if source_agent_id is not None and not isinstance(source_agent_id, (bool, dict, list, tuple)):
                            try:
                                src_typed = encode_typed_id(source_agent_id)
                                if (cand["sender_id_type"], cand["sender_id_json"]) != src_typed.pair:
                                    consistent = False
                            except Exception:
                                consistent = False
                        if source_dp is not None and cand["dp"] is not None and cand["dp"] != source_dp:
                            consistent = False
                        if source_tick is not None and cand["tick"] is not None and cand["tick"] != source_tick:
                            consistent = False
                        if consistent:
                            docking_id = cand["docking_id"]
                            match_method = MatchMethod.OWNER_EVENT
                        else:
                            match_method = MatchMethod.AMBIGUOUS
                            store.record_issue(
                                severity=IssueSeverity.WARNING,
                                code="memory_docking_coordinate_mismatch",
                                component="inputs",
                                source_ref=f"{context_id}:{alias}",
                                detail="Inbound memory source actor or send coordinates disagreed with docking receipt; link left unresolved.",
                            )
                    elif len(candidates) > 1:
                        match_method = MatchMethod.AMBIGUOUS
                        store.record_issue(
                            severity=IssueSeverity.WARNING,
                            code="ambiguous_receiver_memory_event",
                            component="inputs",
                            source_ref=f"{context_id}:{alias}",
                            detail="Multiple docking receipts share the same receiver and receiver_memory_event_id; link left unresolved.",
                        )
                    else:
                        if sources.scoped_agent_pairs is not None:
                            # Sender may be outside the requested scope; do not leak or flag false errors.
                            match_method = MatchMethod.UNAVAILABLE
                        else:
                            match_method = MatchMethod.UNMATCHED
                            store.record_issue(
                                severity=IssueSeverity.WARNING,
                                code="unmatched_inbound_memory_event",
                                component="inputs",
                                source_ref=f"{context_id}:{alias}",
                                detail="Inbound memory_view item has no matching docking receipt for this receiver.",
                            )

                # Keep summaries without an event ID as unresolved inputs.
                # Their NULL docking_id excludes them from relationship flags.
                input_key = make_key("inp", sources.simulation_run_id, context_id, alias)
                dedup_payload = [
                    docking_id,
                    receiver_key,
                    context_id,
                    input_dp,
                    input_tick,
                    memory_event_id,
                    alias,
                    expansion_ordinal,
                    match_method.value,
                ]
                dedup_state = store.check_dedup("inputs", input_key, dedup_payload)
                if dedup_state == "conflict":
                    store.record_issue(
                        severity=IssueSeverity.ERROR,
                        code="conflicting_duplicate_input_alias",
                        component="inputs",
                        source_ref=f"{context_id}:{alias}",
                        detail="Conflicting duplicate memory alias inside the same decision context; quarantined.",
                    )
                    continue
                if dedup_state == "new":
                    store.db.execute(
                        "INSERT INTO inputs("
                        "input_key, docking_id, receiver_key, context_id, input_dp, input_tick, "
                        "memory_event_id, alias, expansion_ordinal, match_method"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            input_key,
                            docking_id,
                            receiver_key,
                            context_id,
                            input_dp,
                            input_tick,
                            memory_event_id,
                            alias,
                            expansion_ordinal,
                            match_method.value,
                        ),
                    )
                alias_to_input[alias] = (input_key, memory_event_id)

                # Update per-context distinct inbound event buckets (for Context counts).
                if is_inbound and mem_status == "landed":
                    # Exclude self-messages and events occurring strictly after the decision.
                    is_self = False
                    if source_agent_id is not None and not isinstance(source_agent_id, (bool, dict, list, tuple)):
                        try:
                            is_self = encode_typed_id(source_agent_id).pair == receiver_typed.pair
                        except Exception:
                            is_self = False
                    after_decision = (
                        source_dp is not None
                        and source_tick is not None
                        and input_dp is not None
                        and input_tick is not None
                        and (source_dp, source_tick) > (input_dp, input_tick)
                    )
                    if not is_self and not after_decision:
                        if memory_event_id is not None:
                            dedup_ev = f"me:{memory_event_id}"
                        elif item.get("sequence") is not None:
                            dedup_ev = f"seq:{item['sequence']}"
                        else:
                            dedup_ev = f"alias:{alias}"
                        bucket = _classify_inbound_event_bucket(
                            store,
                            docking_id=docking_id,
                            source_agent_id=source_agent_id,
                            source_element_type=item.get("source_element_type"),
                        )
                        existing_ev = store.db.execute(
                            "SELECT bucket FROM _context_events WHERE context_id = ? AND event_dedup_key = ?",
                            (context_id, dedup_ev),
                        ).fetchone()
                        if existing_ev is None:
                            store.db.execute(
                                "INSERT INTO _context_events(context_id, event_dedup_key, bucket) VALUES (?, ?, ?)",
                                (context_id, dedup_ev, bucket),
                            )
                        elif existing_ev["bucket"] != bucket:
                            store.db.execute(
                                "UPDATE _context_events SET bucket = 'unknown' WHERE context_id = ? AND event_dedup_key = ?",
                                (context_id, dedup_ev),
                            )

            # Resolve explicit task evidence-chain citations strictly within THIS context_id.
            for task in tasks_for_decision:
                task_id = str(task.get("task_id") or "").strip()
                if not task_id:
                    continue
                responder = task.get("responder")
                chain = responder.get("evidence_chain") if isinstance(responder, Mapping) else None
                if not isinstance(chain, list):
                    continue
                answer = task.get("answer")
                choice_key = (
                    str(answer["key"])
                    if isinstance(answer, Mapping) and answer.get("key") is not None
                    else None
                )
                for chain_pos, raw_alias in enumerate(chain, start=1):
                    alias = str(raw_alias).strip()
                    if alias not in alias_to_input:
                        continue
                    input_key, expected_mem_event = alias_to_input[alias]
                    evidence_ref_id: str | None = None
                    reasoning_stage: str | None = None

                    if has_evidence_tables:
                        step_row = store.db.execute(
                            "SELECT evidence_ref_id, raw_alias, reasoning_stage FROM _meas_chain_steps "
                            "WHERE context_id = ? AND task_id = ? AND chain_position = ?",
                            (context_id, task_id, chain_pos),
                        ).fetchone()
                        if step_row is not None:
                            reasoning_stage = step_row["reasoning_stage"]
                            cand_ref = step_row["evidence_ref_id"]
                            if step_row["raw_alias"] and step_row["raw_alias"] != alias:
                                store.record_issue(
                                    severity=IssueSeverity.WARNING,
                                    code="citation_chain_alias_mismatch",
                                    component="citations",
                                    source_ref=f"{context_id}:{task_id}:{chain_pos}",
                                    detail="Measurement chain_step_table alias differs from task evidence_chain.",
                                )
                            elif cand_ref:
                                ev_row = store.db.execute(
                                    "SELECT context_id, task_id, raw_alias, memory_event_id "
                                    "FROM _meas_evidence WHERE evidence_ref_id = ?",
                                    (cand_ref,),
                                ).fetchone()
                                if ev_row is not None and (
                                    ev_row["context_id"] == context_id
                                    and ev_row["task_id"] == task_id
                                    and ev_row["raw_alias"] == alias
                                    and (
                                        expected_mem_event is None
                                        or ev_row["memory_event_id"] is None
                                        or ev_row["memory_event_id"] == expected_mem_event
                                    )
                                ):
                                    evidence_ref_id = cand_ref
                                else:
                                    store.record_issue(
                                        severity=IssueSeverity.WARNING,
                                        code="citation_evidence_catalog_mismatch",
                                        component="citations",
                                        source_ref=f"{context_id}:{task_id}:{chain_pos}",
                                        detail="Measurement evidence_catalog_table entry disagreed with receiving context/alias.",
                                    )

                    cit_key = f"{context_id}|{task_id}|{chain_pos}"
                    cit_dedup = store.check_dedup(
                        "citations",
                        cit_key,
                        [input_key, evidence_ref_id, reasoning_stage, choice_key],
                    )
                    if cit_dedup == "duplicate":
                        continue
                    if cit_dedup == "conflict":
                        store.record_issue(
                            severity=IssueSeverity.ERROR,
                            code="conflicting_duplicate_citation",
                            component="citations",
                            source_ref=f"{context_id}:{task_id}:{chain_pos}",
                            detail="Conflicting duplicate citation at the same context/task/position; quarantined.",
                        )
                        continue
                    store.db.execute(
                        "INSERT INTO citations("
                        "context_id, task_id, chain_position, input_key, evidence_ref_id, reasoning_stage, choice_key"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            context_id,
                            task_id,
                            chain_pos,
                            input_key,
                            evidence_ref_id,
                            reasoning_stage,
                            choice_key,
                        ),
                    )

    store.put_coverage(
        Coverage(
            component="source_memory",
            status=CoverageStatus.COMPLETE if sources.scope.get("mode") == "full_run" else CoverageStatus.PARTIAL,
            row_count=memory_rows_seen,
            reason="Frozen decision memory_view rows.",
        )
    )
