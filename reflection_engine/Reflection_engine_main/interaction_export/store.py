"""Temporary indexed SQLite staging store, actor registry and invariant checks."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any

from .contracts import (
    SCHEMA_VERSION,
    ActorKind,
    Coverage,
    CoverageStatus,
    InteractionExportError,
    Issue,
    IssueSeverity,
    SourceBundle,
    TypedId,
    canonical_json,
    canonical_sha256,
    encode_typed_id,
    make_key,
    sanitize_detail,
    sanitize_source_ref,
)

# Interaction export tables, supporting indexes and staging tables for bounded joins.
_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = FILE;

CREATE TABLE manifest (
  simulation_run_id TEXT PRIMARY KEY,
  schema_version TEXT NOT NULL,
  scope_json TEXT NOT NULL,
  source_revision TEXT NOT NULL
);
CREATE TABLE coverage (
  component TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  row_count INTEGER,
  source_hash TEXT,
  source_version TEXT,
  bounds_json TEXT,
  reason TEXT,
  CHECK(row_count IS NULL OR row_count >= 0)
);
CREATE TABLE actors (
  actor_key TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  id_type TEXT NOT NULL,
  id_json TEXT NOT NULL,
  role TEXT,
  layer_json TEXT,
  identity_source TEXT NOT NULL,
  UNIQUE(kind, id_type, id_json)
);
CREATE TABLE activations (
  activation_key TEXT PRIMARY KEY,
  generator_key TEXT NOT NULL REFERENCES actors,
  local_id TEXT NOT NULL,
  lineage TEXT NOT NULL,
  dp INTEGER,
  tick INTEGER,
  step_id TEXT,
  execution_scope TEXT,
  flow_id TEXT,
  stage_index INTEGER,
  structure_id TEXT,
  visit_key TEXT,
  parent_key TEXT REFERENCES actors,
  decision_status TEXT,
  objective TEXT,
  reason TEXT,
  final_status TEXT,
  built_count INTEGER,
  dispatched_count INTEGER,
  tracker_ref TEXT,
  UNIQUE(generator_key, lineage, local_id)
);
CREATE TABLE stages (
  stage_key TEXT PRIMARY KEY,
  activation_key TEXT NOT NULL REFERENCES activations,
  phase TEXT NOT NULL,
  plan_index INTEGER,
  tool_task_id TEXT,
  invocation_id TEXT,
  request_id TEXT,
  accepted_attempt INTEGER,
  content_episode INTEGER,
  llm_role TEXT,
  parse_status TEXT NOT NULL,
  source_ref TEXT NOT NULL
);
CREATE TABLE tracker (
  activation_key TEXT NOT NULL REFERENCES activations,
  snapshot_key TEXT NOT NULL,
  field_path TEXT NOT NULL,
  value_type TEXT NOT NULL,
  value_json TEXT NOT NULL,
  encoding TEXT NOT NULL,
  updated INTEGER,
  source_ref TEXT NOT NULL,
  PRIMARY KEY(activation_key, snapshot_key, field_path)
);
CREATE TABLE tools (
  tool_key TEXT PRIMARY KEY,
  actor_key TEXT NOT NULL REFERENCES actors,
  context_id TEXT,
  activation_key TEXT REFERENCES activations,
  active_step INTEGER,
  local_tool_id TEXT,
  tool_task_id TEXT,
  source_task_id TEXT,
  plan_index INTEGER,
  dp INTEGER,
  tick INTEGER,
  step_id TEXT,
  action_kind TEXT NOT NULL,
  mode TEXT NOT NULL,
  requested_target_json TEXT,
  payload_ref TEXT,
  execution_status TEXT,
  source_ref TEXT NOT NULL,
  CHECK(context_id IS NULL OR activation_key IS NULL)
);
CREATE TABLE dispatch (
  dispatch_key TEXT PRIMARY KEY,
  tool_key TEXT REFERENCES tools,
  sender_key TEXT NOT NULL REFERENCES actors,
  receiver_key TEXT REFERENCES actors,
  producer_result_id TEXT,
  result_ordinal INTEGER,
  allowed INTEGER,
  reason TEXT,
  attempt_ref TEXT,
  source_ref TEXT NOT NULL
);
CREATE TABLE docking (
  docking_id TEXT PRIMARY KEY,
  dispatch_key TEXT UNIQUE REFERENCES dispatch,
  sender_key TEXT NOT NULL REFERENCES actors,
  receiver_key TEXT NOT NULL REFERENCES actors,
  capture_sequence INTEGER,
  result_ordinal INTEGER,
  dp INTEGER,
  tick INTEGER,
  step_id TEXT,
  execution_scope TEXT,
  source_context_id TEXT,
  delivery_status TEXT NOT NULL,
  sender_memory_event_id TEXT,
  receiver_memory_event_id TEXT,
  match_method TEXT NOT NULL,
  payload_ref TEXT,
  narrative TEXT
);
CREATE TABLE inputs (
  input_key TEXT PRIMARY KEY,
  docking_id TEXT REFERENCES docking,
  receiver_key TEXT NOT NULL REFERENCES actors,
  context_id TEXT NOT NULL,
  input_dp INTEGER,
  input_tick INTEGER,
  memory_event_id TEXT,
  alias TEXT NOT NULL,
  expansion_ordinal INTEGER,
  match_method TEXT NOT NULL,
  UNIQUE(context_id, alias)
);
CREATE TABLE citations (
  context_id TEXT NOT NULL,
  task_id TEXT NOT NULL,
  chain_position INTEGER NOT NULL,
  input_key TEXT NOT NULL REFERENCES inputs,
  evidence_ref_id TEXT,
  reasoning_stage TEXT,
  choice_key TEXT,
  PRIMARY KEY(context_id, task_id, chain_position)
);
CREATE TABLE issues (
  issue_key TEXT PRIMARY KEY,
  severity TEXT NOT NULL,
  code TEXT NOT NULL,
  component TEXT NOT NULL,
  source_ref TEXT,
  affected_count INTEGER,
  detail TEXT
);

CREATE VIEW relationships AS
WITH flags AS (
  SELECT i.docking_id,
         COUNT(DISTINCT i.context_id) AS contexts,
         MAX(CASE WHEN c.input_key IS NOT NULL THEN 1 ELSE 0 END) AS cited
  FROM inputs i
  LEFT JOIN citations c
    ON c.input_key = i.input_key AND c.context_id = i.context_id
  WHERE i.docking_id IS NOT NULL
  GROUP BY i.docking_id
)
SELECT d.sender_key,
       d.receiver_key,
       d.dp,
       d.tick,
       COUNT(*) AS docking_results,
       SUM(d.delivery_status = 'landed') AS landed,
       SUM(d.delivery_status = 'rejected') AS rejected,
       COUNT(DISTINCT x.tool_key) AS linked_tools,
       SUM(CASE WHEN f.contexts > 0 THEN 1 ELSE 0 END) AS observed_in_inputs,
       SUM(COALESCE(f.cited, 0)) AS observed_cited
FROM docking d
LEFT JOIN dispatch x USING(dispatch_key)
LEFT JOIN flags f USING(docking_id)
GROUP BY d.sender_key, d.receiver_key, d.dp, d.tick;

-- Indexes for bounded disk-backed joins and deterministic export ordering.
CREATE INDEX idx_actors_typed ON actors(id_type, id_json, kind);
CREATE INDEX idx_activations_gen ON activations(generator_key, dp, tick, local_id);
CREATE INDEX idx_stages_act ON stages(activation_key, phase);
CREATE INDEX idx_tools_ctx ON tools(context_id, active_step, local_tool_id);
CREATE INDEX idx_tools_act ON tools(activation_key, local_tool_id);
CREATE INDEX idx_dispatch_tool ON dispatch(tool_key);
CREATE INDEX idx_docking_receiver_event ON docking(receiver_key, receiver_memory_event_id);
CREATE INDEX idx_docking_sender_dp ON docking(sender_key, receiver_key, dp, tick);
CREATE INDEX idx_inputs_docking ON inputs(docking_id);
CREATE INDEX idx_inputs_ctx_alias ON inputs(context_id, alias);
CREATE INDEX idx_citations_input ON citations(input_key, context_id);

-- Internal staging tables for bounded-memory reconciliation (not exported as sheets).
CREATE TABLE _dedup (
  table_name TEXT NOT NULL,
  record_key TEXT NOT NULL,
  content_digest TEXT NOT NULL,
  PRIMARY KEY(table_name, record_key)
);
CREATE TABLE _gen_dispatch_match (
  dispatch_key TEXT PRIMARY KEY,
  sender_key TEXT NOT NULL,
  dp INTEGER,
  tick INTEGER,
  step_id TEXT,
  receiver_key TEXT,
  content_hash TEXT NOT NULL,
  expected_status TEXT NOT NULL,
  native_id TEXT
);
CREATE INDEX idx_gdm_native ON _gen_dispatch_match(native_id) WHERE native_id IS NOT NULL;
CREATE INDEX idx_gdm_comp ON _gen_dispatch_match(sender_key, dp, tick, step_id, receiver_key, content_hash, expected_status);

CREATE TABLE _agent_dispatch_match (
  dispatch_key TEXT PRIMARY KEY,
  tool_key TEXT NOT NULL,
  context_id TEXT NOT NULL,
  active_step INTEGER,
  local_tool_id_type TEXT NOT NULL,
  local_tool_id_json TEXT NOT NULL,
  result_ordinal INTEGER NOT NULL,
  sender_key TEXT NOT NULL,
  receiver_key TEXT,
  dp INTEGER,
  tick INTEGER,
  step_id TEXT,
  content_hash TEXT NOT NULL,
  expected_status TEXT NOT NULL,
  native_id TEXT
);
CREATE INDEX idx_adm_ctx_ord ON _agent_dispatch_match(context_id, result_ordinal, sender_key, receiver_key);
CREATE INDEX idx_adm_tool ON _agent_dispatch_match(context_id, active_step, local_tool_id_type, local_tool_id_json);
CREATE INDEX idx_adm_native ON _agent_dispatch_match(native_id) WHERE native_id IS NOT NULL;

CREATE TABLE _docking_pending_gen (
  docking_id TEXT PRIMARY KEY,
  sender_key TEXT NOT NULL,
  dp INTEGER,
  tick INTEGER,
  step_id TEXT,
  receiver_key TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  delivery_status TEXT NOT NULL,
  native_id TEXT
);
CREATE INDEX idx_dpg_native ON _docking_pending_gen(native_id) WHERE native_id IS NOT NULL;
CREATE INDEX idx_dpg_comp ON _docking_pending_gen(sender_key, dp, tick, step_id, receiver_key, content_hash, delivery_status);

CREATE TABLE _contexts (
  context_id TEXT PRIMARY KEY,
  receiver_key TEXT NOT NULL REFERENCES actors,
  dp INTEGER,
  tick INTEGER,
  has_memory_view INTEGER NOT NULL,
  has_complete_chains INTEGER NOT NULL
);
CREATE TABLE _context_events (
  context_id TEXT NOT NULL REFERENCES _contexts,
  event_dedup_key TEXT NOT NULL,
  bucket TEXT NOT NULL,
  PRIMARY KEY(context_id, event_dedup_key)
);

CREATE VIEW context_counts AS
SELECT c.context_id,
       c.receiver_key,
       c.dp,
       c.tick,
       CASE WHEN c.has_memory_view = 1 THEN COALESCE(SUM(e.bucket = 'peer'), 0) END AS peer_count,
       CASE WHEN c.has_memory_view = 1 THEN COALESCE(SUM(e.bucket = 'generator_directed'), 0) END AS generator_directed_count,
       CASE WHEN c.has_memory_view = 1 THEN COALESCE(SUM(e.bucket = 'generator_broadcast'), 0) END AS generator_broadcast_count,
       CASE WHEN c.has_memory_view = 1 THEN COALESCE(SUM(e.bucket = 'unknown'), 0) END AS unknown_count,
       CASE WHEN c.has_memory_view = 1 THEN COUNT(e.event_dedup_key) END AS total_distinct_events,
       CASE
         WHEN c.has_memory_view = 0 THEN 'unavailable'
         WHEN COALESCE(SUM(e.bucket = 'unknown'), 0) > 0 THEN 'partial'
         ELSE 'complete'
       END AS coverage_status
FROM _contexts c
LEFT JOIN _context_events e ON e.context_id = c.context_id
GROUP BY c.context_id, c.receiver_key, c.dp, c.tick, c.has_memory_view;
"""


class InteractionStore:
    """Disk-backed temporary SQLite store for one simulation run."""

    def __init__(self, db_path: Path, sources: SourceBundle) -> None:
        self.db_path = Path(db_path)
        self.sources = sources
        self.simulation_run_id = sources.simulation_run_id
        self.schema_version = SCHEMA_VERSION
        self.db = sqlite3.connect(str(self.db_path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA_SQL)
        self._actor_cache: dict[tuple[str, str, str], str] = {}
        self._authoritative_by_typed: dict[tuple[str, str], dict[str, str]] = {}
        self._context_owner_cache: dict[str, str] = {}
        self.db.execute(
            "INSERT INTO manifest VALUES (?, ?, ?, ?)",
            (
                sources.simulation_run_id,
                SCHEMA_VERSION,
                canonical_json(sources.scope),
                sources.source_revision,
            ),
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def commit(self) -> None:
        self.db.commit()

    # -- Deduplication / conflict tracking -----------------------------------

    def check_dedup(self, table_name: str, record_key: str, content_payload: Any) -> str:
        """Return 'new', 'duplicate', or 'conflict' without loading table rows."""
        digest = canonical_sha256(content_payload)
        row = self.db.execute(
            "SELECT content_digest FROM _dedup WHERE table_name = ? AND record_key = ?",
            (table_name, record_key),
        ).fetchone()
        if row is None:
            self.db.execute(
                "INSERT INTO _dedup(table_name, record_key, content_digest) VALUES (?, ?, ?)",
                (table_name, record_key, digest),
            )
            return "new"
        if row[0] == digest:
            return "duplicate"
        return "conflict"

    # -- Issues & coverage ---------------------------------------------------

    def record_issue(
        self,
        *,
        severity: IssueSeverity,
        code: str,
        component: str,
        source_ref: str | None = None,
        affected_count: int = 1,
        detail: str | None = None,
    ) -> str:
        clean_ref = sanitize_source_ref(source_ref)
        clean_detail = sanitize_detail(detail)
        issue_key = make_key(
            "iss",
            self.simulation_run_id,
            component,
            code,
            clean_ref or "",
            canonical_sha256(clean_detail or "")[:12],
        )
        existing = self.db.execute(
            "SELECT affected_count FROM issues WHERE issue_key = ?", (issue_key,)
        ).fetchone()
        if existing is not None:
            prev = existing[0] or 0
            self.db.execute(
                "UPDATE issues SET affected_count = ? WHERE issue_key = ?",
                (prev + affected_count, issue_key),
            )
        else:
            self.db.execute(
                "INSERT INTO issues(issue_key, severity, code, component, source_ref, affected_count, detail) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    issue_key,
                    severity.value,
                    code,
                    component,
                    clean_ref,
                    affected_count,
                    clean_detail,
                ),
            )
        return issue_key

    def put_coverage(self, cov: Coverage) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO coverage(component, status, row_count, source_hash, source_version, bounds_json, reason) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                cov.component,
                cov.status.value,
                cov.row_count,
                cov.source_hash,
                cov.source_version,
                cov.bounds_json,
                sanitize_detail(cov.reason),
            ),
        )

    def coverage_map(self) -> dict[str, Coverage]:
        result: dict[str, Coverage] = {}
        for row in self.db.execute(
            "SELECT component, status, row_count, source_hash, source_version, bounds_json, reason FROM coverage"
        ):
            result[row["component"]] = Coverage(
                component=row["component"],
                status=CoverageStatus(row["status"]),
                row_count=row["row_count"],
                source_hash=row["source_hash"],
                source_version=row["source_version"],
                bounds_json=row["bounds_json"],
                reason=row["reason"],
            )
        return result

    # -- Actor registry ------------------------------------------------------

    def register_actor(
        self,
        kind: ActorKind,
        typed_id: TypedId,
        *,
        role: str | None = None,
        layer_json: str | None = None,
        identity_source: str,
    ) -> str:
        cache_key = (kind.value, typed_id.id_type, typed_id.id_json)
        if cache_key in self._actor_cache:
            actor_key = self._actor_cache[cache_key]
            if role is not None or layer_json is not None:
                self.db.execute(
                    "UPDATE actors SET role = COALESCE(role, ?), layer_json = COALESCE(layer_json, ?) "
                    "WHERE actor_key = ?",
                    (role, layer_json, actor_key),
                )
            return actor_key
        actor_key = make_key("act", self.simulation_run_id, kind.value, typed_id.id_type, typed_id.id_json)
        self.db.execute(
            "INSERT OR IGNORE INTO actors(actor_key, kind, id_type, id_json, role, layer_json, identity_source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                actor_key,
                kind.value,
                typed_id.id_type,
                typed_id.id_json,
                role,
                layer_json,
                identity_source,
            ),
        )
        self._actor_cache[cache_key] = actor_key
        if kind in {ActorKind.AGENT, ActorKind.GENERATOR}:
            self._authoritative_by_typed.setdefault(typed_id.pair, {})[kind.value] = actor_key
        return actor_key

    def register_anonymous_actor(self, source_ref: str, *, identity_source: str = "anonymous_endpoint") -> str:
        clean_ref = sanitize_source_ref(source_ref) or "anonymous"
        typed_id = TypedId("anonymous", canonical_json(clean_ref), clean_ref)
        return self.register_actor(
            ActorKind.UNKNOWN,
            typed_id,
            identity_source=identity_source,
        )

    def resolve_actor(
        self,
        raw_id: Any,
        *,
        explicit_kind: ActorKind | None = None,
        source_context_owner_key: str | None = None,
        source_ref: str = "",
        component: str = "actors",
    ) -> tuple[str, ActorKind]:
        """Resolve an observed endpoint strictly via authoritative registry or explicit metadata."""
        if raw_id is None or isinstance(raw_id, (bool, dict, list, tuple)):
            self.record_issue(
                severity=IssueSeverity.WARNING,
                code="anonymous_or_invalid_actor_id",
                component=component,
                source_ref=source_ref,
                detail="Observed endpoint lacks a valid scalar identifier; preserved as an anonymous unknown actor.",
            )
            return self.register_anonymous_actor(source_ref or "missing_actor"), ActorKind.UNKNOWN

        try:
            typed_id = encode_typed_id(raw_id)
        except InteractionExportError:
            self.record_issue(
                severity=IssueSeverity.WARNING,
                code="invalid_actor_id",
                component=component,
                source_ref=source_ref,
                detail="Observed endpoint has a non-canonical identifier; preserved as an anonymous unknown actor.",
            )
            return self.register_anonymous_actor(source_ref or "invalid_actor"), ActorKind.UNKNOWN

        auth = self._authoritative_by_typed.get(typed_id.pair, {})
        if explicit_kind in {ActorKind.AGENT, ActorKind.GENERATOR}:
            if explicit_kind.value in auth:
                return auth[explicit_kind.value], explicit_kind
            if auth and explicit_kind.value not in auth:
                self.record_issue(
                    severity=IssueSeverity.WARNING,
                    code="conflicting_actor_kind_metadata",
                    component=component,
                    source_ref=source_ref,
                    detail="Producer metadata actor kind disagrees with authoritative registry; preserved separately.",
                )
            key = self.register_actor(
                explicit_kind,
                typed_id,
                identity_source="producer_metadata",
            )
            return key, explicit_kind

        if len(auth) == 1:
            kind_str, actor_key = next(iter(auth.items()))
            return actor_key, ActorKind(kind_str)

        if len(auth) > 1:
            if source_context_owner_key and source_context_owner_key == auth.get(ActorKind.AGENT.value):
                return source_context_owner_key, ActorKind.AGENT
            self.record_issue(
                severity=IssueSeverity.WARNING,
                code="ambiguous_actor_kind",
                component=component,
                source_ref=source_ref,
                detail="Observed ID exists as both agent and generator without explicit kind disambiguation; preserved as unknown.",
            )
            key = self.register_actor(
                ActorKind.UNKNOWN,
                typed_id,
                identity_source="ambiguous_collision",
            )
            return key, ActorKind.UNKNOWN

        # Never classify by string prefix or naming convention; keep unclassified endpoints unknown.
        key = self.register_actor(
            ActorKind.UNKNOWN,
            typed_id,
            identity_source="observed_unclassified",
        )
        return key, ActorKind.UNKNOWN

    def register_context_owner(self, context_id: str, actor_key: str) -> None:
        self._context_owner_cache[context_id] = actor_key

    def context_owner(self, context_id: str | None) -> str | None:
        if not context_id:
            return None
        return self._context_owner_cache.get(context_id)

    def is_in_scope(self, raw_id: Any) -> bool:
        """Check whether an observed actor is allowed when a scoped export is active."""
        if self.sources.scoped_agent_pairs is None:
            return True
        try:
            return encode_typed_id(raw_id).pair in self.sources.scoped_agent_pairs
        except InteractionExportError:
            return False

    # -- Invariants & bounded queries ----------------------------------------

    def check_invariants(self) -> None:
        """Fail closed if any relational foreign key, context boundary or stability check fails."""
        fk_errors = self.db.execute("PRAGMA foreign_key_check").fetchall()
        if fk_errors:
            sample = ", ".join(f"{r[0]}:{r[1]}->{r[2]}" for r in fk_errors[:5])
            raise InteractionExportError(
                f"Interaction store failed foreign-key verification ({len(fk_errors)} violations: {sample})."
            )
        cross_ctx = self.db.execute(
            "SELECT c.context_id, c.task_id, i.context_id FROM citations c "
            "JOIN inputs i ON i.input_key = c.input_key "
            "WHERE c.context_id <> i.context_id LIMIT 1"
        ).fetchone()
        if cross_ctx is not None:
            raise InteractionExportError(
                "Invariant violation: a citation attached to an input from a different decision context."
            )
        self.sources.verify_stable()

    def count_rows(self, table_or_view: str) -> int:
        return int(self.db.execute(f"SELECT COUNT(*) FROM {table_or_view}").fetchone()[0])

    def fetch_page(
        self,
        sql_query: str,
        params: Sequence[Any],
        *,
        limit: int,
        offset: int,
    ) -> list[sqlite3.Row]:
        return list(
            self.db.execute(
                f"{sql_query} LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        )


@contextmanager
def build_store(
    sources: SourceBundle,
    temporary_dir: Path,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> Iterator[InteractionStore]:
    """Build and validate the disk-backed relational staging store for one simulation run."""
    from .evidence import link_evidence
    from .generators import load_generator_trace
    from .interactions import build_interactions

    def _check() -> None:
        if cancel_check is not None:
            cancel_check()

    _check()
    tmp_path = Path(temporary_dir)
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "interactions.sqlite3"
    store = InteractionStore(db_path, sources)
    try:
        # 1. Seed source coverage baselines.
        store.put_coverage(
            Coverage(
                component="source_import",
                status=CoverageStatus.COMPLETE if sources.scope.get("mode") == "full_run" else CoverageStatus.PARTIAL,
                source_hash=sources.import_hash,
                source_version=sources.import_version,
                bounds_json=canonical_json(sources.scope),
                reason="Sealed simulation import" if sources.source_kind == "indexed_import" else "In-memory simulation source",
            )
        )
        store.put_coverage(
            Coverage(
                component="source_measurement",
                status=CoverageStatus.COMPLETE if sources.measurement_version else CoverageStatus.UNAVAILABLE,
                source_hash=sources.measurement_hash,
                source_version=sources.measurement_version,
                reason=None if sources.measurement_version else "No Reflection measurement attached.",
            )
        )

        # 2. Populate authoritative agent inventory & context owner index.
        agent_count = 0
        for agent_owner, agent in sources.iter_agents():
            _check()
            typed_id = encode_typed_id(agent["agent_id"])
            layer_val = agent.get("layer") if "layer" in agent else agent.get("layer_id")
            actor_key = store.register_actor(
                ActorKind.AGENT,
                typed_id,
                role=str(agent.get("agent_type")) if agent.get("agent_type") is not None else None,
                layer_json=canonical_json(layer_val) if layer_val is not None else None,
                identity_source="agent_inventory",
            )
            agent_count += 1
            for _, decision in sources.iter_decisions(agent_owner):
                ctx_id = decision.get("decision_context_id")
                if ctx_id:
                    store.register_context_owner(str(ctx_id), actor_key)
        store.commit()

        # 3. Stream optional generator_behaviour.csv trace on disk.
        load_generator_trace(sources, store, cancel_check=cancel_check)
        store.commit()

        # 4. Reconcile agent tools, dispatch results and docking receipts.
        build_interactions(sources, store, cancel_check=cancel_check)
        store.commit()

        # 5. Link receiver memory inputs, task citations and per-context counts.
        link_evidence(sources, store, cancel_check=cancel_check)
        store.commit()

        # 6. Finalize output table coverage counts and run full invariant checks.
        _finalize_output_coverage(sources, store)
        store.commit()
        store.check_invariants()
        yield store
    finally:
        store.close()


def _finalize_output_coverage(sources: SourceBundle, store: InteractionStore) -> None:
    cov = store.coverage_map()
    is_scoped = sources.scope.get("mode") != "full_run"
    gen_cov = cov.get("source_generator_trace")
    gen_status = gen_cov.status if gen_cov else CoverageStatus.UNAVAILABLE
    gen_available = gen_status in {CoverageStatus.COMPLETE, CoverageStatus.UNVERIFIED, CoverageStatus.PARTIAL}

    dock_cov = cov.get("source_docking")
    dock_status = dock_cov.status if dock_cov else CoverageStatus.UNAVAILABLE
    dock_available = dock_status in {CoverageStatus.COMPLETE, CoverageStatus.PARTIAL, CoverageStatus.UNVERIFIED}

    agent_tool_cov = cov.get("source_agent_tools")
    harness_cov = cov.get("source_harness")
    mem_cov = cov.get("source_memory")
    ev_cov = cov.get("source_evidence")

    has_agent_tools = agent_tool_cov is not None and agent_tool_cov.status in {CoverageStatus.COMPLETE, CoverageStatus.PARTIAL}
    has_harness = harness_cov is not None and harness_cov.status in {CoverageStatus.COMPLETE, CoverageStatus.PARTIAL}
    has_mem = mem_cov is not None and mem_cov.status in {CoverageStatus.COMPLETE, CoverageStatus.PARTIAL}

    # Actors
    store.put_coverage(
        Coverage(
            component="actors",
            status=CoverageStatus.PARTIAL if is_scoped else (
                CoverageStatus.COMPLETE if gen_status == CoverageStatus.COMPLETE else CoverageStatus.PARTIAL if not gen_available else gen_status
            ),
            row_count=store.count_rows("actors"),
            reason="Typed actor registry from authoritative sources and observed endpoints.",
        )
    )
    # Generator-specific tables
    for table in ("activations", "stages", "tracker"):
        store.put_coverage(
            Coverage(
                component=table,
                status=gen_status,
                row_count=store.count_rows(table) if gen_available else None,
                source_hash=sources.companion_hash if gen_available else None,
                source_version=gen_cov.source_version if gen_cov else None,
                bounds_json=gen_cov.bounds_json if gen_cov else None,
                reason=gen_cov.reason if gen_cov else None,
            )
        )
    # Tools
    if has_agent_tools and has_harness and gen_status == CoverageStatus.COMPLETE and not is_scoped:
        tools_status = CoverageStatus.COMPLETE
    elif has_agent_tools or has_harness or gen_available:
        tools_status = CoverageStatus.PARTIAL
    else:
        tools_status = CoverageStatus.UNAVAILABLE
    store.put_coverage(
        Coverage(
            component="tools",
            status=tools_status,
            row_count=store.count_rows("tools") if tools_status != CoverageStatus.UNAVAILABLE else None,
            reason=None if tools_status == CoverageStatus.COMPLETE else "Partial tool coverage (missing agent or generator tool source).",
        )
    )
    # Dispatch
    if has_agent_tools and gen_status == CoverageStatus.COMPLETE and not is_scoped:
        disp_status = CoverageStatus.COMPLETE
    elif has_agent_tools or gen_available:
        disp_status = CoverageStatus.PARTIAL
    else:
        disp_status = CoverageStatus.UNAVAILABLE
    store.put_coverage(
        Coverage(
            component="dispatch",
            status=disp_status,
            row_count=store.count_rows("dispatch") if disp_status != CoverageStatus.UNAVAILABLE else None,
            reason=None if disp_status == CoverageStatus.COMPLETE else "Partial dispatch coverage (missing agent or generator dispatch source).",
        )
    )
    # Docking
    store.put_coverage(
        Coverage(
            component="docking",
            status=CoverageStatus.PARTIAL if (is_scoped and dock_available) else dock_status,
            row_count=store.count_rows("docking") if dock_available else None,
            reason=dock_cov.reason if dock_cov else None,
        )
    )
    # Inputs & Citations
    if has_mem and dock_available and not is_scoped:
        inp_status = CoverageStatus.COMPLETE
    elif has_mem:
        inp_status = CoverageStatus.PARTIAL
    else:
        inp_status = CoverageStatus.UNAVAILABLE
    store.put_coverage(
        Coverage(
            component="inputs",
            status=inp_status,
            row_count=store.count_rows("inputs") if has_mem else None,
            reason=None if inp_status == CoverageStatus.COMPLETE else "Memory inputs incomplete or docking source unavailable.",
        )
    )
    has_ev = ev_cov is not None and ev_cov.status == CoverageStatus.COMPLETE
    has_incomplete_chains = bool(
        store.db.execute("SELECT 1 FROM _contexts WHERE has_complete_chains = 0 LIMIT 1").fetchone()
    )
    cit_status = (
        CoverageStatus.PARTIAL
        if (inp_status == CoverageStatus.COMPLETE and has_incomplete_chains)
        else inp_status
    )
    store.put_coverage(
        Coverage(
            component="citations",
            status=cit_status,
            row_count=store.count_rows("citations") if has_mem else None,
            reason=(
                "Some completed tasks lack an available evidence_chain; affected citation counts are masked rather than zero-filled."
                if has_incomplete_chains
                else (
                    "Validated against Reflection evidence_catalog_table and chain_step_table."
                    if has_ev
                    else "Derived from task evidence_chain without measurement evidence catalog."
                )
            ),
        )
    )
    # Relationships
    store.put_coverage(
        Coverage(
            component="relationships",
            status=CoverageStatus.PARTIAL if (is_scoped and dock_available) else dock_status,
            row_count=store.count_rows("relationships") if dock_available else None,
            reason="Observed counts over recorded docking results; unavailable metrics masked.",
        )
    )
    # Context counts
    ctx_status = (
        CoverageStatus.COMPLETE
        if (has_mem and dock_available and gen_status == CoverageStatus.COMPLETE and not is_scoped)
        else CoverageStatus.PARTIAL
        if has_mem
        else CoverageStatus.UNAVAILABLE
    )
    store.put_coverage(
        Coverage(
            component="context_counts",
            status=ctx_status,
            row_count=store.count_rows("context_counts") if has_mem else None,
            reason=None if ctx_status == CoverageStatus.COMPLETE else "Context counts include partial or unknown sender/mode classifications.",
        )
    )
    # Issues & Coverage self-entries
    store.put_coverage(
        Coverage(
            component="issues",
            status=CoverageStatus.COMPLETE,
            row_count=store.count_rows("issues"),
            reason="Bounded diagnostics recorded during extraction and reconciliation.",
        )
    )
    # Record Coverage's own count after all other components are registered (plus itself).
    cov_count = store.count_rows("coverage") + (
        0 if store.db.execute("SELECT 1 FROM coverage WHERE component='coverage'").fetchone() else 1
    )
    store.put_coverage(
        Coverage(
            component="coverage",
            status=CoverageStatus.COMPLETE,
            row_count=cov_count,
            reason="Source and output table provenance.",
        )
    )
