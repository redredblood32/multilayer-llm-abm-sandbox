"""Streaming worksheet builder and checked interactions.xlsx writer."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import tempfile
from typing import Any

from reflection_engine.Reflection_engine_main.result_export_workbook import (
    Column,
    ExportSheet,
    write_workbook,
)

from .contracts import (
    COLUMN_DEFINITIONS,
    SCHEMA_VERSION,
    SHEET_GRAINS,
    SHEET_JOINS,
    WORKBOOK_NAME,
    ActorKind,
    CompanionSpec,
    CoverageStatus,
    Issue,
    IssueSeverity,
)
from .sources import open_sources
from .store import InteractionStore, build_store

_PAGE_SIZE = 256
_AVAILABLE_STATUSES = frozenset(
    {CoverageStatus.COMPLETE, CoverageStatus.UNVERIFIED, CoverageStatus.PARTIAL}
)

_SHEET_SPECS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "Coverage",
        "coverage",
        ("component", "status", "row_count", "source_hash", "source_version", "bounds_json", "reason"),
        "ORDER BY component",
    ),
    (
        "Actors",
        "actors",
        ("actor_key", "kind", "id_type", "id_json", "role", "layer_json", "identity_source"),
        "ORDER BY kind, id_type, id_json, actor_key",
    ),
    (
        "Activations",
        "activations",
        (
            "activation_key",
            "generator_key",
            "local_id",
            "lineage",
            "dp",
            "tick",
            "step_id",
            "execution_scope",
            "flow_id",
            "stage_index",
            "structure_id",
            "visit_key",
            "parent_key",
            "decision_status",
            "objective",
            "reason",
            "final_status",
            "built_count",
            "dispatched_count",
            "tracker_ref",
        ),
        "ORDER BY dp, tick, generator_key, CAST(local_id AS INTEGER), local_id, activation_key",
    ),
    (
        "Stages",
        "stages",
        (
            "stage_key",
            "activation_key",
            "phase",
            "plan_index",
            "tool_task_id",
            "invocation_id",
            "request_id",
            "accepted_attempt",
            "content_episode",
            "llm_role",
            "parse_status",
            "source_ref",
        ),
        "ORDER BY activation_key, phase, plan_index, accepted_attempt, stage_key",
    ),
    (
        "Tracker",
        "tracker",
        (
            "activation_key",
            "snapshot_key",
            "field_path",
            "value_type",
            "value_json",
            "encoding",
            "updated",
            "source_ref",
        ),
        "ORDER BY activation_key, snapshot_key, field_path",
    ),
    (
        "Tools",
        "tools",
        (
            "tool_key",
            "actor_key",
            "context_id",
            "activation_key",
            "active_step",
            "local_tool_id",
            "tool_task_id",
            "source_task_id",
            "plan_index",
            "dp",
            "tick",
            "step_id",
            "action_kind",
            "mode",
            "requested_target_json",
            "payload_ref",
            "execution_status",
            "source_ref",
        ),
        "ORDER BY dp, tick, actor_key, context_id, activation_key, local_tool_id, tool_key",
    ),
    (
        "Dispatch",
        "dispatch",
        (
            "dispatch_key",
            "tool_key",
            "sender_key",
            "receiver_key",
            "producer_result_id",
            "result_ordinal",
            "allowed",
            "reason",
            "attempt_ref",
            "source_ref",
        ),
        "ORDER BY sender_key, tool_key, result_ordinal, dispatch_key",
    ),
    (
        "Docking",
        "docking",
        (
            "docking_id",
            "dispatch_key",
            "sender_key",
            "receiver_key",
            "capture_sequence",
            "result_ordinal",
            "dp",
            "tick",
            "step_id",
            "execution_scope",
            "source_context_id",
            "delivery_status",
            "sender_memory_event_id",
            "receiver_memory_event_id",
            "match_method",
            "payload_ref",
            "narrative",
        ),
        "ORDER BY dp, tick, capture_sequence, result_ordinal, docking_id",
    ),
    (
        "Inputs",
        "inputs",
        (
            "input_key",
            "docking_id",
            "receiver_key",
            "context_id",
            "input_dp",
            "input_tick",
            "memory_event_id",
            "alias",
            "expansion_ordinal",
            "match_method",
        ),
        "ORDER BY input_dp, input_tick, context_id, alias, input_key",
    ),
    (
        "Citations",
        "citations",
        (
            "context_id",
            "task_id",
            "chain_position",
            "input_key",
            "evidence_ref_id",
            "reasoning_stage",
            "choice_key",
        ),
        "ORDER BY context_id, task_id, chain_position",
    ),
)

_CONTEXT_COUNTS_COLUMNS = (
    "context_id",
    "receiver_key",
    "dp",
    "tick",
    "peer_count",
    "generator_directed_count",
    "generator_broadcast_count",
    "unknown_count",
    "total_distinct_events",
    "coverage_status",
)

_RELATIONSHIPS_COLUMNS = (
    "sender_key",
    "receiver_key",
    "dp",
    "tick",
    "docking_results",
    "landed",
    "rejected",
    "linked_tools",
    "observed_in_inputs",
    "observed_cited",
    "input_coverage",
    "citation_coverage",
)

_ISSUES_COLUMNS = (
    "issue_key",
    "severity",
    "code",
    "component",
    "source_ref",
    "affected_count",
    "detail",
)


def _column_spec(name: str) -> Column:
    definition = COLUMN_DEFINITIONS.get(
        name,
        f"Recorded '{name.replace('_', ' ')}' field from interaction_export.v1.",
    )
    if name in {
        "row_count",
        "dp",
        "tick",
        "stage_index",
        "built_count",
        "dispatched_count",
        "plan_index",
        "accepted_attempt",
        "content_episode",
        "active_step",
        "result_ordinal",
        "capture_sequence",
        "input_dp",
        "input_tick",
        "expansion_ordinal",
        "chain_position",
        "docking_results",
        "landed",
        "rejected",
        "linked_tools",
        "observed_in_inputs",
        "observed_cited",
        "peer_count",
        "generator_directed_count",
        "generator_broadcast_count",
        "unknown_count",
        "total_distinct_events",
        "affected_count",
    }:
        units = "Integer/count"
    elif name in {"allowed", "updated"}:
        units = "Flag, 1/0"
    elif name.endswith("_json"):
        units = "Canonical JSON text"
    elif name.endswith("_key") or name.endswith("_id"):
        units = "Text identifier"
    else:
        units = "Text/category"
    coding = "Blank: not applicable, unavailable, or masked by coverage. 0: observed zero under available coverage."
    return Column(name=name, definition=definition, type_and_units=units, coding=coding)


class _PagedStoreRows:
    """Disk-backed sequence compatible with result_export_workbook.write_workbook."""

    def __init__(
        self,
        store: InteractionStore,
        *,
        count_sql: str,
        select_sql: str,
        transform: Callable[[Mapping[str, Any]], dict[str, Any]],
        cancel_check: Callable[[], None] | None = None,
        page_size: int = _PAGE_SIZE,
    ) -> None:
        self._store = store
        self._select_sql = select_sql
        self._transform = transform
        self._cancel_check = cancel_check
        self._page_size = page_size
        self._size = int(store.db.execute(count_sql).fetchone()[0])
        self._start = -1
        self._page: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._size))]
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError(index)
        if not self._start <= index < self._start + len(self._page):
            if self._cancel_check is not None:
                self._cancel_check()
            self._start = index
            raw_rows = self._store.fetch_page(
                self._select_sql, (), limit=self._page_size, offset=index
            )
            self._page = [self._transform(dict(row)) for row in raw_rows]
        return self._page[index - self._start]


def _make_paged_sheet(
    store: InteractionStore,
    *,
    name: str,
    table_or_view: str,
    columns: tuple[str, ...],
    order_by: str,
    cancel_check: Callable[[], None] | None,
) -> ExportSheet:
    run_id = store.simulation_run_id
    schema_ver = store.schema_version
    all_columns = ("simulation_run_id", "schema_version", *columns)
    col_sql = ", ".join(columns)

    def _project(row: Mapping[str, Any]) -> dict[str, Any]:
        return {"simulation_run_id": run_id, "schema_version": schema_ver, **row}

    rows = _PagedStoreRows(
        store,
        count_sql=f"SELECT COUNT(*) FROM {table_or_view}",
        select_sql=f"SELECT {col_sql} FROM {table_or_view} {order_by}",
        transform=_project,
        cancel_check=cancel_check,
    )
    return ExportSheet(
        name=name,
        columns=[_column_spec(c) for c in all_columns],
        rows=rows,  # type: ignore[arg-type]
        grain=SHEET_GRAINS[name],
        joins=SHEET_JOINS[name],
    )


def _make_relationships_sheet(
    store: InteractionStore,
    *,
    cancel_check: Callable[[], None] | None,
) -> ExportSheet:
    """Build Relationships sheet with coverage-based masking of unavailable metrics."""
    run_id = store.simulation_run_id
    schema_ver = store.schema_version
    cov = store.coverage_map()
    inputs_status = cov["inputs"].status if "inputs" in cov else CoverageStatus.UNAVAILABLE
    citations_status = cov["citations"].status if "citations" in cov else CoverageStatus.UNAVAILABLE
    agent_tools_avail = (
        "source_agent_tools" in cov and cov["source_agent_tools"].status in _AVAILABLE_STATUSES
    )
    gen_trace_avail = (
        "source_generator_trace" in cov and cov["source_generator_trace"].status in _AVAILABLE_STATUSES
    )
    inputs_avail = inputs_status in _AVAILABLE_STATUSES
    citations_avail = citations_status in _AVAILABLE_STATUSES

    select_sql = """
        WITH incomplete_rel AS (
          SELECT d.sender_key, d.receiver_key, d.dp, d.tick,
                 MAX(CASE WHEN ctx.has_complete_chains = 0 THEN 1 ELSE 0 END) AS has_incomplete_chain
          FROM docking d
          JOIN inputs i ON i.docking_id = d.docking_id
          JOIN _contexts ctx ON ctx.context_id = i.context_id
          GROUP BY d.sender_key, d.receiver_key, d.dp, d.tick
        )
        SELECT r.sender_key, r.receiver_key, r.dp, r.tick,
               r.docking_results, r.landed, r.rejected, r.linked_tools,
               r.observed_in_inputs, r.observed_cited,
               sa.kind AS _sender_kind, ra.kind AS _receiver_kind,
               COALESCE(ir.has_incomplete_chain, 0) AS _has_incomplete_chain
        FROM relationships r
        JOIN actors sa ON sa.actor_key = r.sender_key
        JOIN actors ra ON ra.actor_key = r.receiver_key
        LEFT JOIN incomplete_rel ir
          ON ir.sender_key = r.sender_key
         AND ir.receiver_key = r.receiver_key
         AND ir.dp IS r.dp
         AND ir.tick IS r.tick
        ORDER BY r.dp, r.tick, r.sender_key, r.receiver_key
    """

    def _mask(row: Mapping[str, Any]) -> dict[str, Any]:
        sender_kind = row["_sender_kind"]
        receiver_kind = row["_receiver_kind"]
        linked_tools = row["linked_tools"]
        if (
            (sender_kind == ActorKind.GENERATOR.value and not gen_trace_avail)
            or (sender_kind == ActorKind.AGENT.value and not agent_tools_avail)
            or sender_kind == ActorKind.UNKNOWN.value
        ):
            linked_tools = None

        if receiver_kind == ActorKind.GENERATOR.value:
            obs_in_inputs = None
            obs_cited = None
            in_cov = "not_applicable"
            cit_cov = "not_applicable"
        elif receiver_kind != ActorKind.AGENT.value or not inputs_avail:
            obs_in_inputs = None
            obs_cited = None
            in_cov = CoverageStatus.UNAVAILABLE.value
            cit_cov = CoverageStatus.UNAVAILABLE.value
        else:
            obs_in_inputs = row["observed_in_inputs"]
            in_cov = inputs_status.value
            if not citations_avail:
                obs_cited = None
                cit_cov = CoverageStatus.UNAVAILABLE.value
            elif row["_has_incomplete_chain"] and (row["observed_cited"] or 0) == 0:
                obs_cited = None
                cit_cov = CoverageStatus.PARTIAL.value
            else:
                obs_cited = row["observed_cited"]
                cit_cov = citations_status.value

        return {
            "simulation_run_id": run_id,
            "schema_version": schema_ver,
            "sender_key": row["sender_key"],
            "receiver_key": row["receiver_key"],
            "dp": row["dp"],
            "tick": row["tick"],
            "docking_results": row["docking_results"],
            "landed": row["landed"],
            "rejected": row["rejected"],
            "linked_tools": linked_tools,
            "observed_in_inputs": obs_in_inputs,
            "observed_cited": obs_cited,
            "input_coverage": in_cov,
            "citation_coverage": cit_cov,
        }

    all_columns = ("simulation_run_id", "schema_version", *_RELATIONSHIPS_COLUMNS)
    rows = _PagedStoreRows(
        store,
        count_sql="SELECT COUNT(*) FROM relationships",
        select_sql=select_sql,
        transform=_mask,
        cancel_check=cancel_check,
    )
    return ExportSheet(
        name="Relationships",
        columns=[_column_spec(c) for c in all_columns],
        rows=rows,  # type: ignore[arg-type]
        grain=SHEET_GRAINS["Relationships"],
        joins=SHEET_JOINS["Relationships"],
    )


def write_interactions(
    store: InteractionStore,
    staging_dir: Path | str,
    progress: Callable[[str], None] | None = None,
    *,
    max_rows: int = 1_048_576,
    max_columns: int = 16_384,
    max_text: int = 32_767,
    cancel_check: Callable[[], None] | None = None,
    include_context_counts: bool = True,
) -> dict[str, int]:
    """Stream all interaction worksheets into staging_dir/interactions.xlsx and verify."""
    if cancel_check is not None:
        cancel_check()
    if progress is not None:
        progress(f"Saving {WORKBOOK_NAME}")
    store.check_invariants()

    sheets: list[ExportSheet] = []
    for name, table, columns, order_by in _SHEET_SPECS:
        if cancel_check is not None:
            cancel_check()
        sheets.append(
            _make_paged_sheet(
                store,
                name=name,
                table_or_view=table,
                columns=columns,
                order_by=order_by,
                cancel_check=cancel_check,
            )
        )

    sheets.append(_make_relationships_sheet(store, cancel_check=cancel_check))
    if include_context_counts:
        sheets.append(
            _make_paged_sheet(
                store,
                name="Context counts",
                table_or_view="context_counts",
                columns=_CONTEXT_COUNTS_COLUMNS,
                order_by="ORDER BY dp, tick, context_id",
                cancel_check=cancel_check,
            )
        )
    sheets.append(
        _make_paged_sheet(
            store,
            name="Issues",
            table_or_view="issues",
            columns=_ISSUES_COLUMNS,
            order_by="ORDER BY severity, component, code, issue_key",
            cancel_check=cancel_check,
        )
    )

    destination = Path(staging_dir) / WORKBOOK_NAME
    try:
        write_workbook(
            destination,
            sheets,
            max_rows=max_rows,
            max_columns=max_columns,
            max_text=max_text,
        )
    except BaseException:
        destination.unlink(missing_ok=True)
        raise

    if cancel_check is not None:
        try:
            cancel_check()
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    store.sources.verify_stable()
    return {sheet.name: len(sheet.rows) for sheet in sheets}


def collect_issues(store: InteractionStore) -> tuple[Issue, ...]:
    """Read bounded issues recorded in the staging store."""
    rows = store.db.execute(
        "SELECT issue_key, severity, code, component, source_ref, affected_count, detail "
        "FROM issues ORDER BY severity, component, code, issue_key"
    ).fetchall()
    return tuple(
        Issue(
            issue_key=row["issue_key"],
            severity=IssueSeverity(row["severity"]),
            code=row["code"],
            component=row["component"],
            source_ref=row["source_ref"],
            affected_count=row["affected_count"],
            detail=row["detail"],
        )
        for row in rows
    )


def export_interactions_workbook(
    record: Any,
    staging_dir: Path | str,
    *,
    companion: Path | str | Mapping[str, Any] | CompanionSpec | None = None,
    progress: Callable[[str], None] | None = None,
    max_rows: int = 1_048_576,
    max_columns: int = 16_384,
    max_text: int = 32_767,
    cancel_check: Callable[[], None] | None = None,
    include_context_counts: bool = True,
) -> tuple[Path, dict[str, int], tuple[Issue, ...]]:
    """Build the temporary SQLite store and write staging_dir/interactions.xlsx cleanly."""
    with open_sources(record, companion=companion, cancel_check=cancel_check) as sources:
        with tempfile.TemporaryDirectory(prefix="reflection-interaction-store-") as tmp_dir:
            with build_store(sources, Path(tmp_dir), cancel_check=cancel_check) as store:
                counts = write_interactions(
                    store,
                    staging_dir,
                    progress=progress,
                    max_rows=max_rows,
                    max_columns=max_columns,
                    max_text=max_text,
                    cancel_check=cancel_check,
                    include_context_counts=include_context_counts,
                )
                issues = collect_issues(store)
                return Path(staging_dir) / WORKBOOK_NAME, counts, issues
