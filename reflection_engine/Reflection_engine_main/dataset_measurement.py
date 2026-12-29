"""Disk-backed Reflection measurement with bounded preparation and scope checks.

The dataset schema keeps source and result rows off the UI heap. Consolidation
still uses the existing global Agent-type algorithm. A scope which exceeds the
explicit memory budget is refused before provider calls for that scope.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Iterator
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from collections import deque, OrderedDict
from contextvars import copy_context
from dataclasses import dataclass, asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
from typing import Any

from . import reflection_measurement as core
from .imported_dataset import ImportedDatasetRef, open_dataset
from .processing.answer_signal_processing import (
    process_atomic_signals, AtomicProcessingResult, AtomicSignalLabeler,
    AtomicBatchOutcome, _reduce_atomic_batch_outcomes, _uses_legacy_atomic_callback,
    _execution_checkpoint, _cached_atomic_outcome, _merge_atomic_outcomes,
    _save_atomic_items, _atomic_attempt_checkpoint_callback, _atomic_attempt_history, _atomic_item_input_sha256,
)
from .llm_agents.agent_atomic_labeler import ATOMIC_BATCH_SIZE, MAX_ATTEMPTS
from .v2_contract import AnswerUnit, ChainStep, ResolvedEvidence
from . import v2_contract as contract
from .imported_dataset import _identity
from .processing.hierarchical_consolidator import HierarchicalMapReduceConsolidator
from .llm.llm_model_capabilities_reflection import llm_options_for_role
from .llm.async_runtime_reflection import reflection_role_concurrency
from .reflection_execution_store import canonical_sha256, ReflectionExecutionCorrupt, source_aware_checkpoint_binding
from .comparability_ingestion import _identity_key as _comparison_identity_key
from .reflection_failure import ReflectionFailure, ReflectionFailureError
from .llm.provider_recovery import provider_attempt

SCHEMA = "reflection_measurement_dataset.v1"
MAX_SCOPE_BYTES = 64 * 1024 * 1024
MAX_METADATA_BYTES = 16 * 1024 * 1024
_VERIFIED_LOCK = threading.Lock()
_VERIFIED_MEASUREMENTS: OrderedDict[tuple, None] = OrderedDict()
_VERIFIED_MAX = 64


def _file_identity(path: Path) -> tuple:
    """Identify both the database and any committed rows still in its WAL."""
    stat = path.stat()
    wal = path.with_name(path.name + "-wal")
    try:
        wal_stat = wal.stat()
        wal_identity = (wal_stat.st_dev, wal_stat.st_ino, wal_stat.st_size, wal_stat.st_mtime_ns)
    except FileNotFoundError:
        wal_identity = None
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, wal_identity)


def clear_verified_measurements() -> None:
    """Forget process-local verification, for explicit reloads and tests."""
    with _VERIFIED_LOCK:
        _VERIFIED_MEASUREMENTS.clear()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class MeasurementCapacityError(core.ReflectionMeasurementError):
    pass


class RowSequence(Sequence):
    """Ordered SQL rows; iteration and slicing never load the complete table."""
    def __init__(self, reader: "MeasurementReader", table: str):
        self.reader, self.table = reader, table

    def __len__(self):
        return self.reader.count_rows(self.table)

    def __iter__(self):
        return self.reader.iter_rows(self.table)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1:
                raise ValueError("Dataset slices require step=1")
            return list(self.reader.iter_rows(self.table, offset=start, limit=stop-start))
        if key < 0:
            key += len(self)
        result = next(self.reader.iter_rows(self.table, offset=key, limit=1), None)
        if result is None:
            raise IndexError(key)
        return result


def _content_digest(connection, metadata):
    digest=sha256()
    for name in ("measurement","identity_catalogues","table_names","provenance_names"):
        digest.update(_json([name,metadata.get(name)]).encode())
    version = metadata.get("digest_version", 1)
    if version == 2:
        digest.update(b"reflection_measurement_digest.v2")
        columns = "kind,item_key,scope,ordinal,payload"
    elif version == 1:
        columns = "kind,item_key,payload"
    else:
        raise ValueError(f"Unsupported measurement digest version {version}")
    sql = f"SELECT {columns} FROM rows WHERE substr(kind,1,1) != '_' ORDER BY kind,item_key"
    for row in connection.execute(sql):
        digest.update(_json(row).encode())
    return digest.hexdigest()


class MeasurementReader:
    def __init__(self, reference: Mapping[str, Any]):
        self.reference = dict(reference)
        if self.reference.get("schema") != SCHEMA:
            raise ValueError("Unsupported measurement dataset")
        self.path = Path(self.reference["dataset_path"]).resolve(strict=True)
        self.connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            self.connection.execute("PRAGMA query_only=ON")
            self.metadata = {key: json.loads(value) for key,value in self.connection.execute("SELECT name,payload FROM metadata")}
            expected = self.reference.get("measurement_sha256")
            if self.metadata.get("measurement_sha256") != expected:
                raise ValueError("Measurement dataset identity mismatch")
            # Serialize first verification across readers so simultaneous page
            # requests do not each hash the entire immutable dataset.
            with _VERIFIED_LOCK:
                before = _file_identity(self.path)
                key = (before, expected)
                if key in _VERIFIED_MEASUREMENTS:
                    _VERIFIED_MEASUREMENTS.move_to_end(key)
                else:
                    digest = _content_digest(self.connection, self.metadata)
                    after = _file_identity(self.path)
                    if digest != expected:
                        raise ValueError("Measurement dataset identity mismatch")
                    if before == after:
                        _VERIFIED_MEASUREMENTS[key] = None
                        if len(_VERIFIED_MEASUREMENTS) > _VERIFIED_MAX:
                            _VERIFIED_MEASUREMENTS.popitem(last=False)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.connection.close()

    def count_rows(self, table: str) -> int:
        return self.connection.execute("SELECT count(*) FROM rows WHERE kind=?", (table,)).fetchone()[0]

    def iter_rows(self, table: str, *, offset: int = 0, limit: int | None = None) -> Iterator[dict]:
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("Invalid page")
        query = "SELECT payload FROM rows WHERE kind=? ORDER BY ordinal LIMIT ? OFFSET ?"
        cursor = self.connection.execute(query, (table, -1 if limit is None else limit, offset))
        for (payload,) in cursor:
            yield json.loads(payload)

    def get_table_page(self, table: str, *, offset: int = 0, limit: int = 100):
        return list(self.iter_rows(table, offset=offset, limit=limit))

    def table_names(self):
        return [row[0] for row in self.connection.execute("SELECT DISTINCT kind FROM rows ORDER BY kind") if not row[0].startswith("_")]

    @property
    def tables(self):
        return {name: RowSequence(self,name) for name in self.table_names()}

    def materialize(self, *, max_bytes: int = MAX_SCOPE_BYTES) -> dict:
        size = self.connection.execute("SELECT coalesce(sum(length(payload)),0) FROM rows WHERE kind NOT LIKE '\\_%' ESCAPE '\\'").fetchone()[0]
        if size > max_bytes:
            raise MeasurementCapacityError("Explicit small-result materialization exceeds its byte budget")
        value = dict(self.metadata["measurement"])
        value["observations"] = list(self.iter_rows("observations"))
        value["tables"] = {name:list(self.iter_rows(name)) for name in self.metadata["table_names"]}
        value["provenance"] = {name:list(self.iter_rows(name)) for name in self.metadata["provenance_names"]}
        value["identity_catalogues"] = self.metadata["identity_catalogues"]
        # Legacy hash describes actual materialized v3 content.
        value["schema"] = core.MEASUREMENT_SCHEMA_VERSION
        value["measurement_sha256"] = core._measurement_digest(value)
        return core.validate_reflection_measurement(value)


@contextmanager
def open_measurement(reference: Mapping[str, Any]):
    reader = MeasurementReader(reference)
    try:
        yield reader
    finally:
        reader.close()


class _Writer:
    def __init__(self, path):
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS rows(kind TEXT NOT NULL, item_key TEXT NOT NULL,
                scope TEXT NOT NULL DEFAULT '', ordinal INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL,
                UNIQUE(kind,item_key));
            CREATE INDEX IF NOT EXISTS rows_scope ON rows(kind,scope);
            CREATE TABLE IF NOT EXISTS metadata(name TEXT PRIMARY KEY,payload TEXT NOT NULL);
        """)

    def meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES(?,?)",(key,_json(value)))

    def get(self,key,default=None):
        row=self.db.execute("SELECT payload FROM metadata WHERE name=?",(key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, kind, key, row, scope=""):
        self.db.execute("INSERT OR REPLACE INTO rows(kind,item_key,scope,payload) VALUES(?,?,?,?)",
                        (kind,str(key),scope,_json(row)))

    def append(self,kind,rows,scope="",prefix=""):
        for index,row in enumerate(rows):
            self.put(kind,f"{prefix}:{index}",row,scope)

    def load(self,kind,scope=None,max_bytes=MAX_SCOPE_BYTES):
        where,args=("kind=?",(kind,)) if scope is None else ("kind=? AND scope=?",(kind,scope))
        size=self.db.execute(f"SELECT coalesce(sum(length(cast(payload AS blob))),0) FROM rows WHERE {where}",args).fetchone()[0]
        if size>max_bytes:
            raise MeasurementCapacityError(f"Agent-type scope exceeds the {max_bytes}-byte semantic working-set budget ({size} bytes). Input stays staged; no truncated scope was analysed.")
        return [json.loads(row[0]) for row in self.db.execute(f"SELECT payload FROM rows WHERE {where} ORDER BY item_key",args)]


def _bounded_catalogue_merge(target, incoming, order_state=None):
    # Match build_comparability_index: identity is checked by its full digest,
    # source variants accumulate, and authored display casing is first-seen.
    set_fields={"agent_type_labels","source_answer_slot_ids","routed_task_ids",
                "task_titles","instruction_variants","observed_colours"}
    first={}
    if order_state is not None:
        for observation in incoming.get("observations",[]):
            identity_kind,identity_bytes=_comparison_identity_key(observation["agent_id"])
            # Hex encoding preserves byte ordering and can round-trip through
            # the durable JSON metadata used by interrupted preparations.
            position=[observation["decision_point"],observation["tick"],identity_kind,
                      identity_bytes.hex(),observation["decision_context_id"],
                      observation["task_ordinal"],observation["task_id"]]
            for name,field in (("full_task_catalog","full_task_id"),("action_space_catalog","action_space_id")):
                key=(name,observation[field])
                if key not in first or position<first[key]:first[key]=position
    for name in ("full_task_catalog","routed_task_catalog","action_space_catalog"):
        target.setdefault(name,{})
        for key,value in incoming.get(name,{}).items():
            old=target[name].get(key)
            earlier=False
            if order_state is not None and (name,key) in first:
                ordering=order_state.setdefault(name,{})
                position=first[(name,key)]
                earlier=key not in ordering or position<ordering[key]
                if earlier:ordering[key]=position
            if old is None:
                target[name][key]=value
                continue
            if old.get("signature_sha256")!=value.get("signature_sha256"):
                raise core.ReflectionMeasurementError(f"Dataset truncated identity collision in {name}: {key}")
            for field,content in value.items():
                if field in set_fields:
                    old[field]=sorted(set(old[field])|set(content))
                elif field in {"observation_count","display_label"}:
                    continue  # Recomputed from unique observed rows after import.
                elif ((name=="full_task_catalog" and field=="agent_type_label")
                      or (name=="action_space_catalog" and field=="options")):
                    if earlier:old[field]=content
                    continue  # First in canonical comparison order owns casing.
                elif old.get(field)!=content:
                    raise core.ReflectionMeasurementError(f"Dataset identity catalogue collision in {name}.{field}: {key}")
    for record in target["routed_task_catalog"].values():
        titles=sorted(set(record["task_titles"]),key=str.casefold)
        title=titles[0] if titles else record["source_authored_item_id"]
        labels=" / ".join(option["label"] for option in target["action_space_catalog"][record["action_space_id"]]["options"])
        record["display_label"]=f"{title} [{record['source_authored_item_id']}] — {labels}"
    target["detected_colours"]=sorted(set(target.get("detected_colours",[]))|set(incoming.get("detected_colours",[])))
    if len(_json(target).encode())>MAX_METADATA_BYTES:
        raise MeasurementCapacityError("Identity catalogue exceeds the metadata working-set budget")


def _canonical_catalogues(reader, writer, unit):
    """Keep original catalogue ordinals while projecting computation to a task.

    Catalogue identity belongs to the original array, including uncited rows.
    Stream full audit rows to disk and retain only cited evidence in the unit.
    """
    agent=reader.get_record("agent",_identity(unit.agent_id))
    decision=reader.get_record("decision",unit.decision_context_id)
    task=reader.get_record("task",unit.task_id,decision["_index_owner"])
    d_owner,t_owner=decision["_index_owner"],task["_index_owner"]
    selected={family:[] for family in ("M","SURR","V","P","L")}
    aliases=set(unit.evidence_chain)
    ledger_rows=[]
    for family,kind,owner in (("M","memory_view",d_owner),("SURR","surrounding",d_owner),
                              ("V","profile_fact",t_owner),("P","pathway",t_owner),
                              ("L","answer_ledger",t_owner)):
        for ordinal,item in enumerate(reader.iter_records(kind,owner),1):
            if family=="M":
                item=reader.memory_with_event(item,d_owner)
                evidence=contract._normalize_memory(unit,item,ordinal)
            elif family=="SURR":
                evidence=contract._normalize_surrounding(unit,decision,item,ordinal)
            elif family=="V":
                evidence=contract._normalize_profile(unit,agent,task,item,ordinal)
            elif family=="P":
                evidence=contract._normalize_pathway(unit,agent,task,item,ordinal)
            else:
                evidence,row=contract._normalize_ledger(unit,item,ordinal)
                # Source task metadata is indexed independently of its evidence.
                try:
                    source=reader.get_record("task",row["source_task_id"],d_owner)
                except KeyError:
                    source=None
                if source is not None and source.get("task_ordinal",0)<unit.task_ordinal:
                    row["availability_status"]="available"
                    row["source_answer_slot_id"]=source.get("answer_slot_id","")
                    answer=source.get("answer") or {}
                    if row.get("source_answer_key") in (None,""):
                        row["source_answer_key"]=answer.get("key")
                    if not row.get("source_answer_raw"):
                        row["source_answer_raw"]=answer.get("raw","")
                else:
                    row["availability_status"]="invalid"
                audit=dict(row)
                audit.pop("table_schema_version",None);audit["table_schema"]=core.V3_TABLE_SCHEMA_VERSION
                writer.put("answer_ledger_table",audit["ledger_ref_id"],audit)
                if evidence.alias in aliases:
                    ledger_rows.append(row)
            row=evidence.table_row(unit)
            row.pop("table_schema_version",None);row["table_schema"]=core.V3_TABLE_SCHEMA_VERSION
            writer.put("evidence_catalog_table",evidence.evidence_ref_id,row)
            if evidence.alias in aliases:
                selected[family].append(evidence)
    # Rebuilding the small chain also applies event-backed canonical text and
    # direct-carryover validation exactly as the ordinary normalizer does.
    unit.evidence_catalog=selected
    unit.answer_ledger_rows=ledger_rows
    if unit.status == "rejected" and unit.chain_steps:
        # Duplicate slots are rejected after chain resolution. Retain that
        # provenance, rebinding its evidence to the full catalogue ordinals.
        by_alias = {item.alias: item for family in selected.values() for item in family}
        unit.chain_steps = [replace(step, evidence=by_alias[step.alias]) for step in unit.chain_steps]
        for step in unit.chain_steps:
            contract._mark_ledger_use(unit, step)
    else:
        unit.chain_steps=[];unit.direct_carryover_rows=[]
        contract._resolve_answer_chain(unit)
    for row in unit.answer_ledger_rows:
        if row["explicit_use"] and row["availability_status"]!="available":
            unit.reject(f"referenced answer-ledger source {row.get('source_answer_unit_id')!r} does not resolve to an earlier task within the decision context")
        row.pop("table_schema_version",None);row["table_schema"]=core.V3_TABLE_SCHEMA_VERSION
        writer.put("answer_ledger_table",row["ledger_ref_id"],row)
    for edge in unit.direct_carryover_rows:
        if edge["carryover_type"]=="direct_same_decision":
            source=reader.get_record("task",edge["source_task_id"],d_owner)
            edge["source_answer_slot_id"]=source.get("answer_slot_id","")
            edge["source_decision_point"]=unit.decision_point
            edge["source_tick"]=unit.tick
            if not edge.get("carried_content"):
                edge["carried_content"]=(source.get("answer") or {}).get("raw","")


def _prepared_atomic_tasks(reader, writer, scopes, options):
    for context in reader.iter_normalized_contexts():
        identity=context.answer_units[0].answer_unit_id
        if writer.db.execute("SELECT 1 FROM rows WHERE kind='_prepared' AND item_key=?",(identity,)).fetchone():
            continue
        prepared=core._prepare_measurement_inputs(context.payload)
        target_ids={unit.answer_unit_id for unit in context.answer_units}
        prepared.context.answer_units=[unit for unit in prepared.context.answer_units if unit.answer_unit_id in target_ids]
        for decision in prepared.context.decisions:
            decision.units=[unit for unit in decision.units if unit.answer_unit_id in target_ids]
        prepared.observations=[row for row in prepared.observations if row["observation_id"] in target_ids]
        for observation in prepared.observations:
            observation["context"]["contacted_before_decision"]=reader.contacted_before_decision(
                observation["context"]["decision_context_id"],observation["agent_id"])

        for unit in prepared.context.answer_units:
            _canonical_catalogues(reader,writer,unit)
            normalized=core._normalized_text(unit.agent_type,field="agent_type")
            unit.cohort_id=scopes[normalized]["scope_id"]
            unit.comparison_group_id=unit.cohort_id
            writer.put("_full_unit",unit.answer_unit_id,asdict(unit),normalized)
        yield identity,prepared,AtomicProcessingResult([],[],[])


def _unit_from_json(payload):
    value=json.loads(payload)
    value["evidence_catalog"]={name:[ResolvedEvidence(**row) for row in rows]
                               for name,rows in value["evidence_catalog"].items()}
    value["chain_steps"]=[ChainStep(**{**row,"evidence":ResolvedEvidence(**row["evidence"])})
                           for row in value["chain_steps"]]
    return AnswerUnit(**value)


def _save_atomic_result(writer,unit,result):
    normalized=core._normalized_text(unit.agent_type,field="agent_type")
    identity=unit.answer_unit_id
    for kind,rows in (("_signals",result.signal_rows),("_occurrences",result.occurrence_rows),("_events",result.event_rows)):
        writer.append(kind,rows,normalized,prefix=identity)
    writer.put("_unit",identity,{"answer_unit_id":identity,"status":unit.status,"exclusion_reason":unit.exclusion_reason},normalized)
    writer.put("_unit_finished",identity,{"complete":True})
    writer.db.commit()


def _global_step_items(writer):
    # Import traversal is the canonical agent/decision/task traversal. Packing
    # therefore matches _atomic_work_batches without materializing all steps.
    for (payload,) in writer.db.execute("SELECT payload FROM rows WHERE kind='_full_unit' ORDER BY ordinal"):
        unit=_unit_from_json(payload)
        if unit.status!="ready":
            continue
        for step in unit.chain_steps:
            yield unit, step


def _global_atomic_batches(writer, book=None):
    from .processing.answer_signal_processing import _routed_batches
    if book:
        for batch in _routed_batches(_global_step_items(writer), book):
            yield batch.batch_id, list(batch.items)
        return
    items = []
    ordinal = 0
    for item in _global_step_items(writer):
        items.append(item)
        if len(items) == ATOMIC_BATCH_SIZE:
            ordinal += 1
            yield f"atomic-batch-{ordinal:06d}", items
            items = []
    if items:
        yield f"atomic-batch-{ordinal + 1:06d}", items


def _require_complete_atomic_evidence(writer):
    """Hold all downstream analysis when any bounded item remains invalid."""
    invalid="kind='_step_outcome' AND coalesce(json_extract(payload,'$.error'),'')<>''"
    unresolved=writer.db.execute(f"SELECT count(*) FROM rows WHERE {invalid}").fetchone()[0]
    if not unresolved:
        writer.db.execute("DELETE FROM metadata WHERE name='atomic_validation_gate'")
        writer.db.commit()
        return
    affected=writer.db.execute(f"SELECT count(DISTINCT json_extract(payload,'$.attempts[0].answer_unit_id')) FROM rows WHERE {invalid}").fetchone()[0]
    processed=writer.db.execute("SELECT count(*) FROM rows WHERE kind='_step_outcome'").fetchone()[0]
    batches=writer.db.execute("SELECT count(*) FROM rows WHERE kind='_batch_finished' "
                              "AND json_extract(payload,'$.complete')=1").fetchone()[0]
    counts={"unresolved_step_count":unresolved,"affected_answer_count":affected,
            "completed_batch_count":batches,"processed_step_count":processed,
            "retained_step_count":processed-unresolved,"accepted_step_count":processed-unresolved}
    writer.meta("atomic_validation_gate",counts)
    writer.db.commit()
    raise ReflectionFailureError(ReflectionFailure(
        code="atomic_response_invalid",phase="decomposition",recoverable=True,
        user_message="Some response evidence could not be validated. Accepted work is safely saved.",
        technical_detail=_json({"gate":"atomic_response_invalid","counts":counts}),
    ))


def _run_global_atomic(writer,options,progress_callback=None):
    book = options.get("_labelling_codebook")
    role_options=llm_options_for_role(options,"signal_decomposition")
    check=options.get("_cancellation_check")
    total=writer.db.execute("SELECT count(*) FROM rows WHERE kind='_full_unit'").fetchone()[0]
    def progress(detail):
        completed=writer.db.execute("SELECT count(*) FROM rows WHERE kind='_unit_finished'").fetchone()[0]
        core._notify(progress_callback,phase="profiles",step="decompose",completed=completed,total=total,detail=detail)
    progress("Extracting response themes")
    if _uses_legacy_atomic_callback(role_options):
        for (payload,) in writer.db.execute("SELECT payload FROM rows WHERE kind='_full_unit' ORDER BY ordinal"):
            unit=_unit_from_json(payload)
            if writer.db.execute("SELECT 1 FROM rows WHERE kind='_unit_finished' AND item_key=?",(unit.answer_unit_id,)).fetchone():
                continue
            context=SimpleNamespace(answer_units=[unit],cohort_plan_applied=False)
            result=process_atomic_signals(context,llm_options=role_options)
            _save_atomic_result(writer,unit,result)
            progress("Response themes extracted")
        return
    evidence_total = writer.db.execute(
        "SELECT COALESCE(SUM(json_array_length(payload, '$.chain_steps')), 0) "
        "FROM rows WHERE kind='_full_unit' AND json_extract(payload, '$.status')='ready'"
    ).fetchone()[0]
    checkpoint=_execution_checkpoint(role_options)
    labeler_options=dict(role_options)
    labeler_options["_atomic_attempt_checkpoint"]=_atomic_attempt_checkpoint_callback(checkpoint,check)
    history = _atomic_attempt_history(checkpoint)
    epoch = int(options.get("_atomic_resume_epoch", 0))
    def current_history(unit, step):
        attempts = history(unit, step)
        if len(attempts) >= MAX_ATTEMPTS and epoch > attempts[-1].get("retry_cycle", 0):
            return []
        return attempts
    labeler_options["_atomic_attempt_history"] = current_history
    labeler_options["_atomic_resume_epoch"] = epoch
    def work(batch_id,items):
        cached,pending=_cached_atomic_outcome(checkpoint,items)
        if pending and options.get("_require_full_reuse"):
            raise ReflectionExecutionCorrupt("Recovery evidence is incomplete.")
        live=AtomicSignalLabeler(llm_options=labeler_options).label_batch(pending,batch_id=batch_id) if pending else None
        outcome=_merge_atomic_outcomes(cached,live)
        _save_atomic_items(checkpoint,pending,outcome)
        return outcome
    def save(batch_id,items,outcome):
        for unit,step in items:
            writer.put("_step_outcome",step.chain_step_id,{
                "atoms":outcome.atoms_by_item.get(step.chain_step_id,[]),
                "attempts":outcome.attempts_by_item.get(step.chain_step_id,[]),
                "error":outcome.errors_by_item.get(step.chain_step_id),
                **(book.routing_record(step) if book else {}),
            })
        writer.put("_batch_finished",batch_id,{"complete":not outcome.errors_by_item})
        writer.db.commit()
        accepted = writer.db.execute("SELECT count(*) FROM rows WHERE kind='_step_outcome' "
                                     "AND json_extract(payload,'$.error') IS NULL").fetchone()[0]
        detail = f"{accepted:,}/{evidence_total:,} evidence steps accepted"
        if book:
            counts = writer.db.execute("SELECT json_extract(payload,'$.labelling_route'), count(*) "
                "FROM rows WHERE kind='_step_outcome' GROUP BY 1").fetchall()
            detail += " (" + ", ".join(f"{n} {route}" for route, n in counts) + ")"
        progress(detail)
    limit=reflection_role_concurrency(options,"signal_decomposition")
    queue=deque()
    with ThreadPoolExecutor(max_workers=limit,thread_name_prefix="reflection-atomic") as pool:
        for batch_id,items in _global_atomic_batches(writer, book):
            if callable(check):check()
            pending = []
            for unit, step in items:
                row = writer.db.execute(
                    "SELECT payload FROM rows WHERE kind='_step_outcome' AND item_key=?",
                    (step.chain_step_id,)).fetchone()
                outcome = json.loads(row[0]) if row else None
                if outcome is None or (outcome.get("error") and epoch):
                    pending.append((unit, step))
                elif checkpoint is not None and not outcome.get("error"):
                    cached = checkpoint.load_work("atomic_items", step.chain_step_id, _atomic_item_input_sha256(unit, step))
                    if not cached or cached.get("atoms") != outcome["atoms"]:
                        raise ReflectionExecutionCorrupt(f"Accepted checkpoint differs for {step.chain_step_id}.")
            if not pending:
                continue
            queue.append((batch_id,pending,pool.submit(copy_context().run, work, batch_id, pending)))
            if len(queue)>=limit:
                key,work_items,future=queue.popleft()
                save(key,work_items,future.result())
        while queue:
            key,work_items,future=queue.popleft()
            save(key,work_items,future.result())
    _require_complete_atomic_evidence(writer)
    for (payload,) in writer.db.execute("SELECT payload FROM rows WHERE kind='_full_unit' ORDER BY ordinal"):
        unit=_unit_from_json(payload)
        if writer.db.execute("SELECT 1 FROM rows WHERE kind='_unit_finished' AND item_key=?",(unit.answer_unit_id,)).fetchone():
            continue
        atoms={};attempts={};errors={}
        for step in unit.chain_steps:
            row=writer.db.execute("SELECT payload FROM rows WHERE kind='_step_outcome' AND item_key=?",(step.chain_step_id,)).fetchone()
            if row is None:
                if unit.status=="ready":raise ValueError("Atomic batch outcome is missing")
                continue
            outcome=json.loads(row[0])
            atoms[step.chain_step_id]=outcome["atoms"]
            attempts[step.chain_step_id]=outcome["attempts"]
            if outcome["error"]:errors[step.chain_step_id]=outcome["error"]
        result=_reduce_atomic_batch_outcomes(SimpleNamespace(answer_units=[unit]),[SimpleNamespace(batch_id="unit")],
                    {"unit":AtomicBatchOutcome(atoms,attempts,errors)})
        _save_atomic_result(writer,unit,result)
        progress("Response themes extracted")


@provider_attempt
def run_dataset_measurement(reference, *, output_dir, llm_configuration=None, llm_options=None, progress_callback=None):
    """Measure staged input without materializing the uploaded source.

    Atomic request boundaries match the ordinary pipeline. High-level dictionaries
    remain global per simulated Agent type. Oversized semantic scopes fail closed.
    """
    ref=reference.to_dict() if isinstance(reference,ImportedDatasetRef) else dict(reference)
    output=Path(output_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    options=core._llm_options(llm_configuration,llm_options)
    # Direct dataset callers can reopen a saved execution without going through
    # the headless runner. Honour the same frozen embedding identity there.
    frozen_path = output.parent / "measurement_execution" / "frozen_input.json"
    if "_embedding_binding" not in options and output.name == "dataset_measurement" and frozen_path.is_file():
        frozen = json.loads(frozen_path.read_bytes())
        if (frozen.get("execution_json_sha256") != canonical_sha256(ref)
                or frozen.get("llm_configuration_sha256") != canonical_sha256(llm_configuration or {})):
            raise ValueError("Saved dataset inputs differ from the execution")
        options["_embedding_binding"] = frozen.get("embedding")
        options["_embedding_ledger"] = frozen_path.parent / "embedding_requests.sqlite3"
        options["_require_full_reuse"] = bool(frozen.get("accepted_atomic_source", {}).get("complete_decision_count"))
    writer=_Writer(output/"measurement.sqlite3")
    options["hierarchical_checkpoint_dir"]=str(output/"hierarchy")
    options["semantic_workspace_dir"]=str(output/"semantic_work")
    cancellation=options.get("_cancellation_check")
    check=lambda: cancellation() if callable(cancellation) else None
    configuration_digest=canonical_sha256(llm_configuration or {})
    binding={"source":canonical_sha256(ref),"model":configuration_digest}
    if options.get("_embedding_binding"):
        binding["embedding"] = canonical_sha256(options["_embedding_binding"])
    book = options.get("_labelling_codebook")
    if book:
        binding.update(source_aware_checkpoint_binding(book))
    try:
        old=writer.get("binding")
        if old is not None and old!=binding:
            raise ValueError("Dataset measurement source, model, or labelling policy differs from its checkpoint")
        writer.meta("binding",binding)
        if book:
            writer.meta("labelling_codebook", book.document)
        writer.db.commit()
        catalogues=writer.get("identity_catalogues",{})
        catalogue_ordering=writer.get("catalogue_ordering",{})
        type_records=writer.get("agent_types",[])
        completed=writer.get("prepared_count",0)
        table_names=set(writer.get("table_names",[]))
        provenance_names=set(writer.get("provenance_names",[]))
        source_counts=writer.get("source_counts",{"valid_no_work_route_count":0,"unresolved_routing_count":0,"failed_execution_count":0})
        with open_dataset(ref) as reader:
            type_records=core._agent_type_records(reader.iter_agents())
            if len(_json(type_records).encode())>MAX_METADATA_BYTES:
                raise MeasurementCapacityError("Agent-type catalogue exceeds the metadata working-set budget")
            scopes={row["normalized_agent_type"]:{**row,"scope_id":f"scope::{row['agent_type_id']}"} for row in type_records}
            for previous in writer.get("agent_types",[]):
                if previous.get("normalized_agent_type") in scopes:
                    scopes[previous["normalized_agent_type"]].update(previous)
            for identity,prepared,atomic in _prepared_atomic_tasks(reader,writer,scopes,options):
                check()
                _bounded_catalogue_merge(catalogues,prepared.comparability_index,catalogue_ordering)
                provenance=core._v3_provenance(prepared.context,prepared.execution,book)
                for table,rows in provenance.items():
                    if table not in {"evidence_catalog_table","answer_ledger_table"}:
                        writer.append(table,rows,prefix=identity)
                    provenance_names.add(table)
                for observation in prepared.observations:
                    normalized=core._normalized_text(observation["agent_type"],field="agent_type")
                    observation.update(agent_type=scopes[normalized]["agent_type"],agent_type_id=scopes[normalized]["agent_type_id"])
                    writer.put("observations",observation["observation_id"],observation,normalized)
                for unit in prepared.context.answer_units:
                    writer.put("_unit",unit.answer_unit_id,{"answer_unit_id":unit.answer_unit_id,"status":unit.status,"exclusion_reason":unit.exclusion_reason},
                               core._normalized_text(unit.agent_type,field="agent_type"))
                for kind,rows in (("_signals",atomic.signal_rows),("_occurrences",atomic.occurrence_rows),("_events",atomic.event_rows)):
                    for index,row in enumerate(rows):
                        normalized=core._normalized_text(row.get("agent_type") or prepared.context.answer_units[0].agent_type,field="agent_type")
                        writer.put(kind,f"{identity}:{index:09d}",row,normalized)
                source_counts["failed_execution_count"]+=sum(unit.task_status=="failed" for unit in prepared.context.answer_units)
                completed+=1
                writer.put("_prepared",identity,{"complete":True})
                writer.meta("prepared_count",completed)
                writer.meta("identity_catalogues",catalogues)
                writer.meta("catalogue_ordering",catalogue_ordering)
                writer.meta("source_counts",source_counts)
                writer.meta("provenance_names",sorted(provenance_names))
                writer.meta("agent_types",type_records)
                writer.db.commit()
                core._notify(progress_callback,phase="preparing",step="observations",completed=completed,total=reader.counts["task"],detail=f"{completed} task answers prepared")
            run_id=reader.metadata["run_id"]
            source_schema=reader.metadata.get("source_schema_version","reflection_signals.v2")
            if "source_status_counts" in reader.metadata:
                source_counts={key:reader.metadata["source_status_counts"][key] for key in source_counts}
            # Full execution provenance is streamed once, independent of selected
            # evidence and the bounded task projections used for computation.
            for name in ("simulation_tool_call_table","harness_trace_table","docking_protocol_table"):
                for index,row in enumerate(reader.iter_records(name)):
                    row.pop("table_schema_version",None)
                    row["table_schema"]=core.V3_TABLE_SCHEMA_VERSION
                    row.pop("comparison_group_id",None);row.pop("cohort_id",None)
                    writer.put(name,f"global:{index:012d}",row)
                provenance_names.add(name)
            writer.meta("provenance_names",sorted(provenance_names))
            writer.meta("source_counts",source_counts)
            writer.db.commit()
        _run_global_atomic(writer,options,progress_callback)
        failures=writer.get("scope_failures",{})
        grouped = sum(bool(writer.get(f"consolidated:{key}")) for key in scopes)
        for normalized, scope in scopes.items():
            check()
            if writer.get(f"consolidated:{normalized}"):
                continue
            def report_grouping(activity, level=0, completed=0, total=None):
                check()
                core._notify(progress_callback, phase="profiles", step="consolidate",
                             completed=grouped, total=len(scopes),
                             grouping=core._grouping_activity(scope, activity, level, completed, total))

            report_grouping("preparing")
            signals=writer.load("_signals",normalized)
            occurrences=writer.load("_occurrences",normalized)
            events=writer.load("_events",normalized)
            minimal_context=SimpleNamespace(run_id=run_id)
            outcomes={}
            if signals:
                scope_signals=sorted(signals,key=lambda row:(str(row["answer_unit_id"]),int(row["emergence_rank"]),str(row["signal_id"])))
                hierarchical=core._hierarchical_signal_rows(scope_signals,scope)
                consolidation_options = llm_options_for_role(options, "consolidation")
                consolidation_options["grouping_progress_callback"] = report_grouping
                result=HierarchicalMapReduceConsolidator(llm_options=consolidation_options).consolidate(
                    run_id=run_id,agent_type=scope["agent_type"],agent_type_id=scope["agent_type_id"],
                    normalized_agent_type=normalized,signals=hierarchical,
                    known_observation_ids=[str(row["observation_id"]) for row in hierarchical],
                    source_span_owners={str(span):str(row["observation_id"]) for row in hierarchical for span in row["source_span_ids"]})
                if result.get("ok") is not True:
                    raise ReflectionFailureError(core._consolidation_failure(result, scope))
                error = ""
                outcomes[scope["scope_id"]]=(result,core._hierarchical_attempts(result),error)
            report_grouping("profiles")
            tables,scope_failures=core._reduce_semantic_tables(minimal_context,{normalized:scope},AtomicProcessingResult(signals,occurrences,events),outcomes)
            failures.update(scope_failures)
            observations=writer.load("observations",normalized)
            units=[SimpleNamespace(**row) for row in writer.load("_unit",normalized)]
            profiles,presence=core._build_profiles(SimpleNamespace(answer_units=units),observations,{normalized:scope},tables,scope_failures)
            tables["observation_profile_table"]=profiles
            tables["category_presence_table"]=presence
            by_id={row["observation_id"]:row for row in profiles}
            for observation in observations:
                observation["frozen_profile"]=by_id[observation["observation_id"]]
                writer.put("observations",observation["observation_id"],observation,normalized)
            for name,rows in tables.items():
                writer.append(name,rows,scope=normalized,prefix=normalized)
                table_names.add(name)
            scope.update(observation_count=len(observations),category_count=len(tables["high_level_category_table"]),
                         semantic_failure_count=sum(row["profile_status"]=="semantic_failure" for row in profiles),table_schema=core.V3_TABLE_SCHEMA_VERSION)
            writer.meta(f"consolidated:{normalized}",True)
            writer.meta("scope_failures",failures)
            writer.meta("table_names",sorted(table_names))
            writer.meta("agent_types",list(scopes.values()))
            writer.db.commit()
            grouped += 1
            core._notify(progress_callback, phase="profiles", step="consolidate",
                         completed=grouped, total=len(scopes), detail=f"{grouped}/{len(scopes)} agent types grouped")
        if failures and len(failures)==len(scopes):
            raise core.ReflectionMeasurementError("High-level consolidation failed for every Agent type")
        type_records=list(scopes.values())
        writer.append("agent_type_scope_table",type_records)
        table_names.add("agent_type_scope_table")
        count=lambda kind: writer.db.execute("SELECT count(*) FROM rows WHERE kind=?",(kind,)).fetchone()[0]
        frozen=writer.db.execute("SELECT count(*) FROM rows WHERE kind='observation_profile_table' AND json_extract(payload,'$.profile_status')='frozen'").fetchone()[0]
        counts={"realised_observation_count":count("observations"),**source_counts,"detected_agent_type_count":len(type_records),
                "frozen_profile_count":frozen,"semantic_failure_count":count("observations")-frozen}
        header={"schema":SCHEMA,"table_schema":core.V3_TABLE_SCHEMA_VERSION,"run_id":run_id,"source_schema_version":source_schema,
                "source_json_sha256":canonical_sha256(ref),"execution_json_sha256":canonical_sha256(ref),
                "status":"awaiting_controls","counts":counts,"agent_types":type_records}
        core._notify(progress_callback, phase="profiles", step="catalogues",
                     completed=0, total=len(catalogues), detail="Preparing the theme catalogue")
        header.update(book.metadata if book else {"labelling_method": "legacy"})
        for index, (name, catalogue) in enumerate(catalogues.items(), 1):
            if not isinstance(catalogue,dict):
                continue
            for record in catalogue.values():
                if name=="routed_task_catalog":
                    ids=[record["routed_task_id"]]
                else:
                    ids=record.get("routed_task_ids",[])
                record["observation_count"]=sum(writer.db.execute(
                    "SELECT count(*) FROM rows WHERE kind='observations' AND json_extract(payload,'$.context.routed_task_id')=?",(key,)).fetchone()[0] for key in ids)
            core._notify(progress_callback, phase="profiles", step="catalogues",
                         completed=index, total=len(catalogues), detail=f"{index}/{len(catalogues)} catalogues prepared")
        core._notify(progress_callback, phase="saving", step="validate", total=1, detail="Checking analysed responses")
        writer.meta("measurement",header); writer.meta("table_names",sorted(table_names))
        writer.meta("identity_catalogues",catalogues)
        writer.meta("provenance_names",sorted(provenance_names))
        writer.meta("digest_version", 2)
        metadata={key:json.loads(payload) for key,payload in writer.db.execute("SELECT name,payload FROM metadata")}
        value=_content_digest(writer.db,metadata)
        writer.meta("measurement_sha256",value)
        writer.db.commit()
        writer.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return {**header,"dataset_path":str(writer.path),"measurement_sha256":value}
    finally:
        writer.db.close()


def build_dataset_cohorts(reference, *, agent_type, configuration, output_dir=None):
    """Apply the existing exact cohort algorithm to one bounded global type."""
    with open_measurement(reference) as reader:
        records=reader.metadata["measurement"]["agent_types"]
        matches=[row for row in records if row["agent_type"]==agent_type or row["agent_type_id"]==agent_type]
        if len(matches)!=1:
            raise ValueError("Choose one recorded Agent type")
        scope=matches[0]; normalized=scope["normalized_agent_type"]
        db=reader.connection
        size=db.execute("SELECT coalesce(sum(length(cast(payload AS blob))),0) FROM rows WHERE scope=? AND kind NOT LIKE '\\_%' ESCAPE '\\'",(normalized,)).fetchone()[0]
        if size>MAX_SCOPE_BYTES:
            raise MeasurementCapacityError("Selected Agent type exceeds the cohort working-set budget")
        def selected(name):
            return [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM rows WHERE kind=? AND scope=? ORDER BY ordinal",(name,normalized))]
        measurement=dict(reader.metadata["measurement"])
        measurement["schema"]=core.MEASUREMENT_SCHEMA_VERSION
        measurement["agent_types"]=[scope]
        measurement["observations"]=selected("observations")
        measurement["tables"]={name:selected(name) for name in reader.metadata["table_names"]}
        measurement["tables"]["agent_type_scope_table"]=[scope]
        measurement["provenance"]={name:[] for name in reader.metadata["provenance_names"]}
        measurement["identity_catalogues"]=reader.metadata["identity_catalogues"]
        measurement["measurement_sha256"]=core._measurement_digest(measurement)
        result=core.build_controlled_cohorts(measurement,agent_type=scope["agent_type"],configuration=configuration)
        # Bind derived controls to the immutable dataset, not the temporary
        # scoped v3 adapter hash.
        result["measurement_sha256"]=reference["measurement_sha256"]
        if output_dir is None:
            return result
        target=Path(output_dir).resolve()
        target.mkdir(parents=True,exist_ok=True)
        destination=target/(result["agent_type_id"]+"-cohorts.json")
        from .reflection_execution_store import durable_json_replace
        durable_json_replace(destination,result)
        return {"schema":"reflection_cohort_dataset.v1","result_path":str(destination),
                "measurement_sha256":reference["measurement_sha256"],"agent_type_id":result["agent_type_id"],
                "counts":result["counts"],"configuration":result["configuration"]}


def _write_dataset_workbook(reader, path, names, *, max_rows, max_columns, max_text):
    """Write bounded row/column partitions and disk-spooled text continuations."""
    import re
    import tempfile
    from openpyxl import Workbook, load_workbook
    from openpyxl.cell import WriteOnlyCell
    from .result_export_workbook import scalar
    if max_rows<3 or max_columns<6 or max_text<100:
        raise ValueError("Workbook limits are too small")
    book=Workbook(write_only=True)
    used=set();guide=[];counts={}
    def create(base):
        base=re.sub(r"[\\/*?:\[\]]","_",base).strip("'")[:31]
        title=base;number=2
        while title.casefold() in used or title=="Guide":
            title=base[:25]+"_"+str(number);number+=1
        used.add(title.casefold())
        sheet=book.create_sheet(title);sheet.freeze_panes="A2"
        return sheet
    def append(sheet,values):
        cells=[]
        for value in values:
            cell=WriteOnlyCell(sheet,value=value)
            if isinstance(value,str):cell.data_type="s"
            cells.append(cell)
        sheet.append(cells)
    with tempfile.TemporaryFile(mode="w+t",encoding="utf-8",dir=path.parent) as spool:
        long_count=0
        for name in dict.fromkeys(names):
            headers=set()
            for row in reader.iter_rows(name):headers.update(row)
            headers=sorted(headers)
            count=reader.count_rows(name);counts[name]=count
            if not headers:
                guide.append([name,"",count,"Empty dataset table"])
                continue
            wide=len(headers)>max_columns
            width=max_columns-1 if wide else max_columns
            for column_part,start in enumerate(range(0,len(headers),width),1):
                subset=headers[start:start+width]
                sheet=None
                for index,row in enumerate(reader.iter_rows(name)):
                    if index%(max_rows-1)==0:
                        row_part=index//(max_rows-1)+1
                        suffix=("_c"+str(column_part) if wide else "")+"_r"+str(row_part)
                        sheet=create(name[:31-len(suffix)]+suffix)
                        append(sheet,(["source_row"] if wide else [])+subset)
                        guide.append([name,sheet.title,count,
                            "Original table rows in source order; source_row joins horizontal parts. Text continues in Long text sheets by sheet/row_number/column/part_number."])
                    values=[index+1] if wide else []
                    for key in subset:
                        value=scalar(row.get(key))
                        if isinstance(value,str) and len(value)>max_text:
                            for part,offset in enumerate(range(max_text,len(value),max_text),2):
                                spool.write(_json({"sheet":sheet.title,"row_number":index%(max_rows-1)+2,
                                    "column":key,"part_number":part,"text":value[offset:offset+max_text]})+"\n")
                                long_count+=1
                            value=value[:max_text]
                        values.append(value)
                    append(sheet,values)
        spool.seek(0)
        long_headers=["sheet","row_number","column","part_number","text"]
        for index,line in enumerate(spool):
            if index%(max_rows-1)==0:
                sheet=create("Long text_r"+str(index//(max_rows-1)+1))
                append(sheet,long_headers)
                guide.append(["Long text",sheet.title,long_count,
                    "Append text chunks to the original cell in part_number order without separators; the original cell is part 1. XML control characters are escaped as \\uXXXX. Integers with 16+ digits are text."])
            row=json.loads(line)
            append(sheet,[row[key] for key in long_headers])
        sheet=book.create_sheet("Guide")
        append(sheet,["Dataset table","Sheet","Records","Reading and joins"])
        if path.name == "chart_data.xlsx":
            append(sheet, ["Cohorts", "", None, "Cohort membership, distributions and cohort-level theme statistics require finalized cohorts."])
            append(sheet, ["Regression", "", None, "No fitted models are available for this unprepared measurement."])
        for row in guide:append(sheet,row)
        book.save(path)
    check=load_workbook(path,read_only=True,data_only=False)
    try:
        if not check.sheetnames or check.sheetnames[-1]!="Guide":
            raise ValueError("Incomplete workbook")
    finally:check.close()
    return counts


def export_dataset(reference, directory, *, max_rows=1_048_576, max_columns=16_384, max_text=32_767, unique_folder=False, progress=None, extra_stage=None, cancel_check=None):
    """Stream the complete measurement tables to checked XLSX workbooks.

    This exports measurement/provenance rows without fabricating statistical
    results for a dataset whose controls have not been applied.
    """
    import os
    import shutil
    import tempfile
    parent=Path(directory).expanduser().resolve(strict=True)
    staging=Path(tempfile.mkdtemp(prefix=".reflection-dataset-export-",dir=parent))
    try:
        with open_measurement(reference) as reader:
            groups={"tasks.xlsx":["observations","agent_type_scope_table"],
                    "labels.xlsx":reader.metadata["table_names"],
                    "profiles_pathways.xlsx":["evidence_catalog_table","chain_step_table","answer_ledger_table","direct_carryover_table"],
                    "chart_data.xlsx":["simulation_tool_call_table","harness_trace_table","docking_protocol_table"]}
            counts={}
            workbook_counts = {}
            exported_names = list(groups.keys())
            issues = ()
            for filename,names in groups.items():
                if cancel_check is not None:
                    cancel_check()
                if progress:
                    progress(f"Saving {filename}")
                workbook_counts[filename] = _write_dataset_workbook(reader,staging/filename,names,
                    max_rows=max_rows,max_columns=max_columns,max_text=max_text)
                counts.update(workbook_counts[filename])
            if extra_stage is not None:
                if cancel_check is not None:
                    cancel_check()
                extra_filename, extra_counts, extra_issues = extra_stage(staging)
                exported_names.append(extra_filename)
                workbook_counts[extra_filename] = extra_counts
                issues = tuple(extra_issues)
        if progress:
            progress("Checking results")
        if set(path.name for path in staging.iterdir()) != set(exported_names):
            raise ValueError("The export folder does not contain exactly the requested workbooks.")
        if progress:
            progress("Publishing results")
        base = "reflection_dataset_" + reference["measurement_sha256"][:16]
        sequence = 1
        while True:
            final = parent / (base if sequence == 1 else f"{base}_{sequence}")
            try:
                if final.exists():
                    raise FileExistsError(final)
                os.rename(staging, final)
                break
            except OSError:
                if not unique_folder or not final.exists():
                    raise
                sequence += 1
        result = {"directory":str(final),"files":[str(final/name) for name in exported_names],"row_counts":counts,"workbook_counts":workbook_counts}
        if issues:
            result["issues"] = list(issues)
        return result
    finally:
        if staging.exists():shutil.rmtree(staging)

