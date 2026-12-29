"""Streaming reader, stage decoder and tracker parser for generator_behaviour.csv."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import csv
import json
from pathlib import Path
from typing import Any

from .contracts import (
    DEFAULT_CSV_FIELD_LIMIT,
    ActionKind,
    ActorKind,
    CompanionValidationError,
    Coverage,
    CoverageStatus,
    DeliveryMode,
    IssueSeverity,
    SourceBundle,
    canonical_json,
    decode_typed_csv_id,
    json_pointer_escape,
    json_value_type,
    make_key,
    normalize_content_list,
    payload_digest,
    sanitize_detail,
)
from .store import InteractionStore

KNOWN_MODEL_PHASES = frozenset({"decision", "tool_planning", "tool_builder"})
KNOWN_PHASES = KNOWN_MODEL_PHASES | frozenset({"final_docking", "section_status"})
_REQUIRED_COLUMNS = frozenset(
    {"run_id", "decision_point", "tick", "generator_id", "activation_id", "phase"}
)


def _optional_int(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def _parse_json_cell(raw: str | None) -> tuple[Any, bool]:
    """Return (decoded_value, ok). Empty string returns (None, True)."""
    if raw is None or raw == "":
        return None, True
    try:
        return json.loads(raw), True
    except ValueError:
        return None, False


def iter_generator_rows(
    sources: SourceBundle,
    *,
    cancel_check: Callable[[], None] | None = None,
    field_limit: int = DEFAULT_CSV_FIELD_LIMIT,
) -> Iterator[tuple[int, dict[str, str]]]:
    """Stream validated generator_behaviour.csv rows without retaining prompts or changing global CSV limits."""
    csv_path: Path | None = sources.companion_csv_path
    if csv_path is None:
        return
    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous_limit, field_limit))
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            if not fieldnames:
                raise CompanionValidationError("Companion generator_behaviour.csv has no header.")
            missing = _REQUIRED_COLUMNS - set(fieldnames)
            if missing:
                raise CompanionValidationError(
                    f"Companion CSV missing required columns: {', '.join(sorted(missing))}."
                )
            for row_num, raw_row in enumerate(reader, start=1):
                if cancel_check is not None and row_num % 128 == 0:
                    cancel_check()
                if None in raw_row:
                    raise CompanionValidationError(
                        f"Companion CSV row {row_num} has malformed extra columns."
                    )
                if raw_row.get("run_id") != sources.simulation_run_id:
                    raise CompanionValidationError(
                        f"Companion CSV row {row_num} has mismatched run_id (wrong simulation run)."
                    )
                # Drop raw prompt columns immediately so they never enter downstream structures.
                compact = {
                    k: ("" if v is None else v)
                    for k, v in raw_row.items()
                    if k not in {"system_message", "input_text"}
                }
                yield row_num, compact
    except CompanionValidationError:
        raise
    except (csv.Error, UnicodeError, OSError) as exc:
        raise CompanionValidationError(
            f"Failed while streaming generator_behaviour.csv: {sanitize_detail(str(exc))}"
        ) from exc
    finally:
        csv.field_size_limit(previous_limit)


def _ensure_activation(
    store: InteractionStore,
    *,
    activation_key: str,
    generator_key: str,
    local_id: str,
    lineage: str,
    dp: int | None,
    tick: int | None,
    step_id: str | None,
    execution_scope: str | None,
    flow_id: str | None,
    stage_index: int | None,
    structure_id: str | None,
    visit_key: str | None,
    parent_key: str | None,
) -> None:
    existing = store.db.execute(
        "SELECT dp, tick, step_id, execution_scope, flow_id, stage_index, structure_id, visit_key, parent_key "
        "FROM activations WHERE activation_key = ?",
        (activation_key,),
    ).fetchone()
    if existing is None:
        store.db.execute(
            "INSERT INTO activations("
            "activation_key, generator_key, local_id, lineage, dp, tick, step_id, "
            "execution_scope, flow_id, stage_index, structure_id, visit_key, parent_key"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                activation_key,
                generator_key,
                local_id,
                lineage,
                dp,
                tick,
                step_id,
                execution_scope,
                flow_id,
                stage_index,
                structure_id,
                visit_key,
                parent_key,
            ),
        )
    else:
        store.db.execute(
            "UPDATE activations SET "
            "dp = COALESCE(dp, ?), tick = COALESCE(tick, ?), step_id = COALESCE(step_id, ?), "
            "execution_scope = COALESCE(execution_scope, ?), flow_id = COALESCE(flow_id, ?), "
            "stage_index = COALESCE(stage_index, ?), structure_id = COALESCE(structure_id, ?), "
            "visit_key = COALESCE(visit_key, ?), parent_key = COALESCE(parent_key, ?) "
            "WHERE activation_key = ?",
            (
                dp,
                tick,
                step_id,
                execution_scope,
                flow_id,
                stage_index,
                structure_id,
                visit_key,
                parent_key,
                activation_key,
            ),
        )


def _decode_decision_output(
    raw_output: str,
    metadata: Any,
    *,
    store: InteractionStore,
    source_ref: str,
) -> tuple[str | None, str | None, str | None, str]:
    """Return (decision_status, objective, reason, parse_status)."""
    if isinstance(metadata, Mapping) and metadata.get("status") == "failed":
        return None, None, sanitize_detail(str(metadata.get("error") or "")) or None, "failed"

    parsed: Any = None
    parse_status = "ok"
    if isinstance(metadata, Mapping) and isinstance(metadata.get("accepted_output"), Mapping):
        parsed = metadata["accepted_output"]
        parse_status = "repaired"
    elif raw_output:
        decoded, ok = _parse_json_cell(raw_output)
        if not ok or not isinstance(decoded, Mapping):
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="malformed_decision_output",
                component="activations",
                source_ref=source_ref,
                detail="Generator decision.output_text is not a valid JSON object; decision fields left blank.",
            )
            return None, None, None, "malformed"
        parsed = decoded
    else:
        store.record_issue(
            severity=IssueSeverity.WARNING,
            code="empty_decision_output",
            component="activations",
            source_ref=source_ref,
            detail="Generator decision stage has empty output_text; decision fields left blank.",
        )
        return None, None, None, "malformed"

    decision = parsed.get("decision") if isinstance(parsed.get("decision"), Mapping) else parsed
    if not isinstance(decision, Mapping):
        store.record_issue(
            severity=IssueSeverity.WARNING,
            code="malformed_decision_payload",
            component="activations",
            source_ref=source_ref,
            detail="Generator decision payload lacks a mapping decision object.",
        )
        return None, None, None, "malformed"

    status = decision.get("status")
    objective = decision.get("objective")
    reason = decision.get("reason")
    return (
        str(status) if status is not None else None,
        str(objective) if objective is not None else None,
        str(reason) if reason is not None else None,
        parse_status,
    )


def _extract_tracker_rows(
    raw_tracker: str,
    *,
    activation_key: str,
    source_ref: str,
    store: InteractionStore,
) -> str | None:
    """Decode tracker_values into normalized JSON Pointer rows. Return tracker_ref digest."""
    if not raw_tracker:
        return None
    decoded, ok = _parse_json_cell(raw_tracker)
    if not ok or not isinstance(decoded, Mapping):
        store.record_issue(
            severity=IssueSeverity.WARNING,
            code="malformed_tracker_values",
            component="tracker",
            source_ref=source_ref,
            detail="tracker_values cell is not a valid JSON object; tracker fields omitted.",
        )
        return "raw_invalid:" + canonical_json(source_ref)[:24]

    tracker_ref = "sha256:" + payload_digest(decoded).split(":", 1)[1]
    for channel_name, channel_obj in decoded.items():
        snapshot_key = str(channel_name)
        if not isinstance(channel_obj, Mapping):
            _insert_tracker_field(
                store,
                activation_key=activation_key,
                snapshot_key=snapshot_key,
                field_path="/" + json_pointer_escape(snapshot_key),
                value=channel_obj,
                encoding="raw",
                updated=None,
                source_ref=source_ref,
            )
            continue

        updated_raw = channel_obj.get("updated")
        updated = int(bool(updated_raw)) if isinstance(updated_raw, bool) else None
        if channel_obj.get("error"):
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="tracker_channel_error",
                component="tracker",
                source_ref=f"{source_ref}:{snapshot_key}",
                detail=f"Tracker channel {snapshot_key!r} recorded an error: {sanitize_detail(str(channel_obj.get('error')))}",
            )

        if snapshot_key == "snapshot":
            content = channel_obj.get("content")
            if not isinstance(content, Mapping):
                if content is not None:
                    _insert_tracker_field(
                        store,
                        activation_key=activation_key,
                        snapshot_key=snapshot_key,
                        field_path="/content",
                        value=content,
                        encoding="raw",
                        updated=updated,
                        source_ref=source_ref,
                    )
                continue
            values = content.get("values")
            if values is None:
                continue
            if not isinstance(values, Mapping):
                _insert_tracker_field(
                    store,
                    activation_key=activation_key,
                    snapshot_key=snapshot_key,
                    field_path="/values",
                    value=values,
                    encoding="raw",
                    updated=updated,
                    source_ref=source_ref,
                )
                continue
            encoding = "fields"
            target_values: Mapping[str, Any] = values
            if set(values.keys()) == {"summary"} and isinstance(values.get("summary"), str):
                parsed_summary, summary_ok = _parse_json_cell(values["summary"])
                if summary_ok and isinstance(parsed_summary, Mapping):
                    target_values = parsed_summary
                    encoding = "summary JSON"
            for field_name, field_value in target_values.items():
                field_path = "/" + json_pointer_escape(str(field_name))
                _insert_tracker_field(
                    store,
                    activation_key=activation_key,
                    snapshot_key=snapshot_key,
                    field_path=field_path,
                    value=field_value,
                    encoding=encoding,
                    updated=updated,
                    source_ref=source_ref,
                )
        else:
            # Trend or other custom tracker channel: preserve structured fields without fixed vocabulary.
            if channel_obj.get("values_corrupt"):
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="tracker_values_corrupt",
                    component="tracker",
                    source_ref=f"{source_ref}:{snapshot_key}",
                    detail=f"Tracker channel {snapshot_key!r} flagged corrupt values.",
                )
            for field_name, field_value in channel_obj.items():
                if field_name in {"updated", "error"}:
                    continue
                field_path = "/" + json_pointer_escape(str(field_name))
                _insert_tracker_field(
                    store,
                    activation_key=activation_key,
                    snapshot_key=snapshot_key,
                    field_path=field_path,
                    value=field_value,
                    encoding="channel_fields",
                    updated=updated,
                    source_ref=source_ref,
                )
    return tracker_ref


def _insert_tracker_field(
    store: InteractionStore,
    *,
    activation_key: str,
    snapshot_key: str,
    field_path: str,
    value: Any,
    encoding: str,
    updated: int | None,
    source_ref: str,
) -> None:
    try:
        v_type = json_value_type(value)
        v_json = canonical_json(value)
    except Exception:
        store.record_issue(
            severity=IssueSeverity.WARNING,
            code="non_finite_tracker_value",
            component="tracker",
            source_ref=f"{source_ref}:{field_path}",
            detail="Tracker field contained a non-finite or non-JSON value and was skipped.",
        )
        return
    dedup_key = f"{activation_key}|{snapshot_key}|{field_path}"
    status = store.check_dedup("tracker", dedup_key, [v_type, v_json, encoding, updated])
    if status == "duplicate":
        return
    if status == "conflict":
        store.record_issue(
            severity=IssueSeverity.ERROR,
            code="conflicting_duplicate_tracker",
            component="tracker",
            source_ref=source_ref,
            detail=f"Conflicting duplicate tracker field {field_path} for activation; quarantined.",
        )
        return
    store.db.execute(
        "INSERT INTO tracker(activation_key, snapshot_key, field_path, value_type, value_json, encoding, updated, source_ref) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (activation_key, snapshot_key, field_path, v_type, v_json, encoding, updated, source_ref),
    )


def _derive_generator_mode(requested_target: Any, dispatch_reasons: set[str]) -> DeliveryMode:
    if requested_target == "ALL":
        return DeliveryMode.BROADCAST
    if any(r in {"broadcast_all", "broadcast_has_no_receivers"} for r in dispatch_reasons):
        return DeliveryMode.BROADCAST
    if requested_target is not None:
        return DeliveryMode.DIRECT
    return DeliveryMode.UNKNOWN


def load_generator_trace(
    sources: SourceBundle,
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Stream generator_behaviour.csv into actors, activations, stages, tracker, tools and dispatch."""
    status = sources.companion_status
    diag = sources.companion_diagnostics
    bounds: dict[str, Any] = {}
    if diag is not None:
        bounds = {
            "status": diag.status,
            "coverage": diag.coverage,
            "expected_rows": diag.rows,
            "expected_bytes": diag.bytes,
            "dropped_activations": diag.dropped_activations,
            "problems": list(diag.problems),
        }
    if sources.companion_selection_mode:
        bounds["selection_mode"] = sources.companion_selection_mode
    if sources.companion_match_basis:
        bounds["match_basis"] = sources.companion_match_basis

    if status in {CoverageStatus.UNAVAILABLE, CoverageStatus.DISABLED, CoverageStatus.REFUSED} or sources.companion_csv_path is None:
        store.put_coverage(
            Coverage(
                component="source_generator_trace",
                status=status,
                row_count=None,
                source_hash=sources.companion_hash,
                source_version=diag.schema if diag else None,
                bounds_json=canonical_json(bounds) if bounds else None,
                reason=sources.companion_reason,
            )
        )
        return

    lineage = sources.companion_lineage or f"csv_sha256:{(sources.companion_hash or 'unknown')[:16]}"
    observed_rows = 0
    stage_ordinal_by_key: dict[tuple[str, str], int] = {}

    for row_num, row in iter_generator_rows(sources, cancel_check=cancel_check):
        observed_rows += 1
        source_ref = f"generator_behaviour.csv:row:{row_num}"
        phase = row.get("phase", "").strip()

        if phase == "section_status":
            store.record_issue(
                severity=IssueSeverity.INFO,
                code="generator_section_status",
                component="stages",
                source_ref=source_ref,
                detail=f"Observed section_status trace marker ({sanitize_detail(row.get('metadata'))}).",
            )
            continue

        raw_gen_id = row.get("generator_id", "")
        raw_gen_type = row.get("generator_id_type") or "str"
        raw_act_id = row.get("activation_id", "").strip()
        if not raw_gen_id or not raw_act_id:
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="missing_generator_or_activation_id",
                component="activations",
                source_ref=source_ref,
                detail="Generator trace row is missing generator_id or activation_id and was skipped.",
            )
            continue

        try:
            gen_typed = decode_typed_csv_id(raw_gen_id, raw_gen_type)
        except Exception as exc:
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="invalid_generator_id",
                component="actors",
                source_ref=source_ref,
                detail=f"Could not decode generator identity: {sanitize_detail(str(exc))}",
            )
            continue

        generator_key = store.register_actor(
            ActorKind.GENERATOR,
            gen_typed,
            identity_source="generator_trace",
        )
        dp = _optional_int(row.get("decision_point"))
        tick = _optional_int(row.get("tick"))
        step_id = row.get("step_id") or None
        execution_scope = row.get("execution_scope") or None
        flow_id = row.get("flow_id") or None
        stage_index = _optional_int(row.get("stage_index"))
        structure_id = row.get("structure_id") or None
        visit_key = row.get("visit_key") or None

        parent_key: str | None = None
        raw_parent = row.get("parent_element_id", "")
        if raw_parent != "":
            decoded_parent, parent_ok = _parse_json_cell(raw_parent)
            if parent_ok and decoded_parent is not None:
                parent_key, _ = store.resolve_actor(
                    decoded_parent,
                    source_ref=f"{source_ref}:parent",
                    component="activations",
                )
            elif not parent_ok:
                # Fallback if older trace wrote an unquoted string parent ID.
                parent_key, _ = store.resolve_actor(
                    raw_parent,
                    source_ref=f"{source_ref}:parent",
                    component="activations",
                )

        activation_key = make_key(
            "gact",
            sources.simulation_run_id,
            generator_key,
            lineage,
            raw_act_id,
        )
        _ensure_activation(
            store,
            activation_key=activation_key,
            generator_key=generator_key,
            local_id=raw_act_id,
            lineage=lineage,
            dp=dp,
            tick=tick,
            step_id=step_id,
            execution_scope=execution_scope,
            flow_id=flow_id,
            stage_index=stage_index,
            structure_id=structure_id,
            visit_key=visit_key,
            parent_key=parent_key,
        )

        metadata, meta_ok = _parse_json_cell(row.get("metadata"))
        if not meta_ok:
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="malformed_stage_metadata",
                component="stages",
                source_ref=source_ref,
                detail="Generator trace metadata cell is not valid JSON.",
            )
            metadata = None

        if phase != "final_docking":
            plan_index = _optional_int(row.get("plan_index"))
            tool_task_id = row.get("tool_task_id") or None
            invocation_id = row.get("invocation_id") or None
            request_id = row.get("request_id") or None
            accepted_attempt = _optional_int(row.get("accepted_attempt"))
            content_episode = _optional_int(row.get("content_episode"))
            llm_role = row.get("llm_role") or None

            parse_status = "ok"
            if phase not in KNOWN_MODEL_PHASES:
                parse_status = "unknown_phase"
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="unknown_generator_phase",
                    component="stages",
                    source_ref=source_ref,
                    detail=f"Observed unsupported generator trace phase {phase!r}; preserved as unknown_phase.",
                )
            elif isinstance(metadata, Mapping) and metadata.get("status") == "failed":
                parse_status = "failed"
            elif isinstance(metadata, Mapping) and metadata.get("repair") is not None:
                parse_status = "repaired"

            if phase == "decision":
                dec_status, dec_objective, dec_reason, dec_parse = _decode_decision_output(
                    row.get("output_text", ""),
                    metadata,
                    store=store,
                    source_ref=source_ref,
                )
                parse_status = dec_parse
                dedup_res = store.check_dedup(
                    "activation_decision",
                    activation_key,
                    [dec_status, dec_objective, dec_reason],
                )
                if dedup_res == "conflict":
                    store.record_issue(
                        severity=IssueSeverity.ERROR,
                        code="conflicting_duplicate_decision",
                        component="activations",
                        source_ref=source_ref,
                        detail="Conflicting duplicate decision stage for the same activation; quarantined.",
                    )
                elif dedup_res == "new":
                    store.db.execute(
                        "UPDATE activations SET decision_status = ?, objective = ?, reason = ? "
                        "WHERE activation_key = ?",
                        (dec_status, dec_objective, dec_reason, activation_key),
                    )

            if request_id:
                stage_key = make_key(
                    "gstg",
                    sources.simulation_run_id,
                    activation_key,
                    phase,
                    plan_index,
                    tool_task_id,
                    request_id,
                    content_episode,
                    accepted_attempt,
                )
            else:
                ord_key = (activation_key, f"{phase}:{plan_index}:{tool_task_id}:{content_episode}:{accepted_attempt}")
                seq = stage_ordinal_by_key.get(ord_key, 0) + 1
                stage_ordinal_by_key[ord_key] = seq
                stage_key = make_key(
                    "gstg",
                    sources.simulation_run_id,
                    activation_key,
                    phase,
                    plan_index,
                    tool_task_id,
                    content_episode,
                    accepted_attempt,
                    seq,
                )

            stage_payload = [
                activation_key,
                phase,
                plan_index,
                tool_task_id,
                invocation_id,
                request_id,
                accepted_attempt,
                content_episode,
                llm_role,
                parse_status,
            ]
            stage_dedup = store.check_dedup("stages", stage_key, stage_payload)
            if stage_dedup == "conflict":
                store.record_issue(
                    severity=IssueSeverity.ERROR,
                    code="conflicting_duplicate_stage",
                    component="stages",
                    source_ref=source_ref,
                    detail="Conflicting duplicate generator stage row for the same stable stage key; quarantined.",
                )
                continue
            if stage_dedup == "duplicate":
                continue

            store.db.execute(
                "INSERT INTO stages("
                "stage_key, activation_key, phase, plan_index, tool_task_id, invocation_id, "
                "request_id, accepted_attempt, content_episode, llm_role, parse_status, source_ref"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    stage_key,
                    activation_key,
                    phase,
                    plan_index,
                    tool_task_id,
                    invocation_id,
                    request_id,
                    accepted_attempt,
                    content_episode,
                    llm_role,
                    parse_status,
                    source_ref,
                ),
            )
            continue

        # phase == "final_docking"
        made_raw, made_ok = _parse_json_cell(row.get("tools_made"))
        sent_raw, sent_ok = _parse_json_cell(row.get("tools_dispatched"))
        if not made_ok or (made_raw is not None and not isinstance(made_raw, list)):
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="malformed_tools_made",
                component="tools",
                source_ref=source_ref,
                detail="Generator final_docking tools_made cell is not a valid JSON array.",
            )
            made_list: list[Any] = []
        else:
            made_list = list(made_raw or [])
        if not sent_ok or (sent_raw is not None and not isinstance(sent_raw, list)):
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="malformed_tools_dispatched",
                component="dispatch",
                source_ref=source_ref,
                detail="Generator final_docking tools_dispatched cell is not a valid JSON array.",
            )
            sent_list: list[Any] = []
        else:
            sent_list = list(sent_raw or [])

        final_status = (
            str(metadata.get("status"))
            if isinstance(metadata, Mapping) and metadata.get("status") is not None
            else None
        )
        rejections = (
            list(metadata.get("rejections") or [])
            if isinstance(metadata, Mapping) and isinstance(metadata.get("rejections"), list)
            else []
        )
        failed_builds = (
            list(metadata.get("failed_builds") or [])
            if isinstance(metadata, Mapping) and isinstance(metadata.get("failed_builds"), list)
            else []
        )
        gen_errors = (
            list(metadata.get("generation_errors") or [])
            if isinstance(metadata, Mapping) and isinstance(metadata.get("generation_errors"), list)
            else []
        )

        final_dedup = store.check_dedup(
            "activation_final",
            activation_key,
            [final_status, len(made_list), len(sent_list), row.get("tracker_values", ""), made_list, sent_list, rejections],
        )
        if final_dedup == "duplicate":
            continue
        if final_dedup == "conflict":
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="conflicting_duplicate_final_docking",
                component="activations",
                source_ref=source_ref,
                detail="Conflicting duplicate final_docking row for the same activation; quarantined.",
            )
            continue

        tracker_ref = _extract_tracker_rows(
            row.get("tracker_values", ""),
            activation_key=activation_key,
            source_ref=source_ref,
            store=store,
        )
        store.db.execute(
            "UPDATE activations SET final_status = ?, built_count = ?, dispatched_count = ?, tracker_ref = ? "
            "WHERE activation_key = ?",
            (final_status, len(made_list), len(sent_list), tracker_ref, activation_key),
        )

        if failed_builds:
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="generator_failed_builds",
                component="tools",
                source_ref=source_ref,
                affected_count=len(failed_builds),
                detail=f"{len(failed_builds)} planned generator tool build(s) failed in this activation.",
            )
        if gen_errors:
            store.record_issue(
                severity=IssueSeverity.WARNING,
                code="generator_generation_errors",
                component="activations",
                source_ref=source_ref,
                affected_count=len(gen_errors),
                detail=f"{len(gen_errors)} generator stage/generation error(s) recorded.",
            )
        if isinstance(metadata, Mapping) and metadata.get("tool_id_mismatch"):
            store.record_issue(
                severity=IssueSeverity.ERROR,
                code="generator_tool_id_mismatch",
                component="tools",
                source_ref=source_ref,
                detail="Producer flagged tool_id_mismatch in final_docking metadata.",
            )

        # Group dispatch/rejection reasons by local tool_id to help corroborate broadcast mode.
        reasons_by_tool: dict[str, set[str]] = {}
        for entry in (*sent_list, *rejections):
            if isinstance(entry, Mapping) and entry.get("tool_id") is not None:
                t_key = canonical_json(entry["tool_id"])
                if entry.get("reason"):
                    reasons_by_tool.setdefault(t_key, set()).add(str(entry["reason"]))

        # Expand tools_made -> tools table.
        tool_info_by_local_json: dict[str, tuple[str, str]] = {}  # local_id_json -> (tool_key, content_hash)
        for idx, tool in enumerate(made_list, start=1):
            if not isinstance(tool, Mapping):
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="malformed_tool_entry",
                    component="tools",
                    source_ref=f"{source_ref}:made:{idx}",
                    detail="Generator tools_made entry is not a JSON object.",
                )
                continue
            raw_tid = tool.get("tool_id")
            if raw_tid is None:
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="missing_generator_tool_id",
                    component="tools",
                    source_ref=f"{source_ref}:made:{idx}",
                    detail="Generator tools_made entry lacks tool_id; skipped.",
                )
                continue
            local_tid_type = type(raw_tid).__name__
            local_tid_json = canonical_json(raw_tid)
            if local_tid_json in tool_info_by_local_json:
                store.record_issue(
                    severity=IssueSeverity.ERROR,
                    code="repeated_generator_local_tool_id",
                    component="tools",
                    source_ref=f"{source_ref}:made:{idx}",
                    detail=f"Repeated local tool_id {raw_tid!r} inside the same activation; quarantined.",
                )
                continue
            tool_key = make_key(
                "tool",
                sources.simulation_run_id,
                "generator",
                activation_key,
                local_tid_type,
                local_tid_json,
            )
            requested_target = tool.get("receiver_id")
            action_kind = (
                ActionKind.LIFECYCLE
                if str(tool.get("action_kind") or tool.get("element_type") or "").strip().lower() == "lifecycle"
                else ActionKind.COMMUNICATION
            )
            mode = (
                DeliveryMode.NONE
                if action_kind == ActionKind.LIFECYCLE
                else _derive_generator_mode(requested_target, reasons_by_tool.get(local_tid_json, set()))
            )
            c_hash = payload_digest(tool.get("content"))
            tool_info_by_local_json[local_tid_json] = (tool_key, c_hash)
            store.db.execute(
                "INSERT INTO tools("
                "tool_key, actor_key, context_id, activation_key, active_step, local_tool_id, "
                "tool_task_id, source_task_id, plan_index, dp, tick, step_id, action_kind, mode, "
                "requested_target_json, payload_ref, execution_status, source_ref"
                ") VALUES (?, ?, NULL, ?, NULL, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    tool_key,
                    generator_key,
                    activation_key,
                    str(raw_tid),
                    str(tool["tool_task_id"]) if tool.get("tool_task_id") is not None else None,
                    _optional_int(tool.get("plan_index")),
                    dp,
                    tick,
                    step_id,
                    action_kind.value,
                    mode.value,
                    canonical_json(requested_target) if requested_target is not None else None,
                    c_hash,
                    final_status,
                    f"{source_ref}:made:{idx}",
                ),
            )

        # Expand tools_dispatched -> dispatch table + _gen_dispatch_match.
        for ord_idx, entry in enumerate(sent_list, start=1):
            if not isinstance(entry, Mapping):
                continue
            raw_tid = entry.get("tool_id")
            tid_json = canonical_json(raw_tid) if raw_tid is not None else None
            tool_pair = tool_info_by_local_json.get(tid_json) if tid_json else None
            tool_key = tool_pair[0] if tool_pair else None
            c_hash = tool_pair[1] if tool_pair else payload_digest(entry.get("content"))
            if tool_key is None:
                store.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="dispatch_missing_tool",
                    component="dispatch",
                    source_ref=f"{source_ref}:dispatched:{ord_idx}",
                    detail="Generator tools_dispatched references an unknown tool_id in tools_made.",
                )
            receiver_raw = entry.get("receiver_id")
            receiver_key: str | None = None
            if receiver_raw is not None:
                receiver_key, _ = store.resolve_actor(
                    receiver_raw,
                    source_ref=f"{source_ref}:dispatched:{ord_idx}:receiver",
                    component="dispatch",
                )
            native_id = (
                entry.get("dispatch_id")
                or entry.get("producer_result_id")
                or entry.get("result_id")
                or entry.get("docking_id")
            )
            native_id_str = str(native_id) if native_id is not None and str(native_id).strip() else None
            dispatch_key = make_key(
                "disp",
                sources.simulation_run_id,
                "generator",
                activation_key,
                tid_json or "",
                "allowed",
                ord_idx,
            )
            store.db.execute(
                "INSERT INTO dispatch("
                "dispatch_key, tool_key, sender_key, receiver_key, producer_result_id, "
                "result_ordinal, allowed, reason, attempt_ref, source_ref"
                ") VALUES (?, ?, ?, ?, ?, ?, 1, ?, NULL, ?)",
                (
                    dispatch_key,
                    tool_key,
                    generator_key,
                    receiver_key,
                    native_id_str,
                    ord_idx,
                    str(entry["reason"]) if entry.get("reason") is not None else None,
                    f"{source_ref}:dispatched:{ord_idx}",
                ),
            )
            if receiver_key is not None:
                store.db.execute(
                    "INSERT INTO _gen_dispatch_match("
                    "dispatch_key, sender_key, dp, tick, step_id, receiver_key, content_hash, expected_status, native_id"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, 'landed', ?)",
                    (
                        dispatch_key,
                        generator_key,
                        dp,
                        tick,
                        step_id,
                        receiver_key,
                        c_hash,
                        native_id_str,
                    ),
                )

        # Expand metadata.rejections -> dispatch table (allowed=0), distinct from rejected docking.
        for rej_idx, entry in enumerate(rejections, start=1):
            if not isinstance(entry, Mapping):
                continue
            raw_tid = entry.get("tool_id")
            tid_json = canonical_json(raw_tid) if raw_tid is not None else None
            tool_pair = tool_info_by_local_json.get(tid_json) if tid_json else None
            tool_key = tool_pair[0] if tool_pair else None
            c_hash = tool_pair[1] if tool_pair else payload_digest(entry.get("content"))
            receiver_raw = entry.get("receiver_id")
            receiver_key = None
            # Broadcast with no receivers records intended receiver "ALL" (not an individual actor).
            if receiver_raw is not None and receiver_raw != "ALL":
                receiver_key, _ = store.resolve_actor(
                    receiver_raw,
                    source_ref=f"{source_ref}:rejection:{rej_idx}:receiver",
                    component="dispatch",
                )
            native_id = (
                entry.get("dispatch_id")
                or entry.get("producer_result_id")
                or entry.get("result_id")
                or entry.get("docking_id")
            )
            native_id_str = str(native_id) if native_id is not None and str(native_id).strip() else None
            dispatch_key = make_key(
                "disp",
                sources.simulation_run_id,
                "generator",
                activation_key,
                tid_json or "",
                "rejected",
                rej_idx,
            )
            store.db.execute(
                "INSERT INTO dispatch("
                "dispatch_key, tool_key, sender_key, receiver_key, producer_result_id, "
                "result_ordinal, allowed, reason, attempt_ref, source_ref"
                ") VALUES (?, ?, ?, ?, ?, ?, 0, ?, NULL, ?)",
                (
                    dispatch_key,
                    tool_key,
                    generator_key,
                    receiver_key,
                    native_id_str,
                    rej_idx,
                    str(entry["reason"]) if entry.get("reason") is not None else None,
                    f"{source_ref}:rejection:{rej_idx}",
                ),
            )
            if receiver_key is not None:
                store.db.execute(
                    "INSERT INTO _gen_dispatch_match("
                    "dispatch_key, sender_key, dp, tick, step_id, receiver_key, content_hash, expected_status, native_id"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, 'rejected', ?)",
                    (
                        dispatch_key,
                        generator_key,
                        dp,
                        tick,
                        step_id,
                        receiver_key,
                        c_hash,
                        native_id_str,
                    ),
                )

    # Verify observed row count against run_summary.generator_behaviour when status is complete.
    if diag is not None and diag.rows is not None and diag.status == "complete":
        if observed_rows != diag.rows:
            raise CompanionValidationError(
                f"Companion CSV row count ({observed_rows}) conflicts with run_summary.generator_behaviour ({diag.rows})."
            )

    bounds["observed_rows"] = observed_rows
    store.put_coverage(
        Coverage(
            component="source_generator_trace",
            status=status,
            row_count=observed_rows,
            source_hash=sources.companion_hash,
            source_version=diag.schema if diag else "generator_behaviour.v1",
            bounds_json=canonical_json(bounds),
            reason=sources.companion_reason,
        )
    )
