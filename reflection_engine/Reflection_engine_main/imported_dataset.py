"""Immutable local imports with record-indexed, read-only Reflection datasets."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
from contextlib import contextmanager
from typing import Any, Mapping
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import uuid

from .v2_contract import CATALOGUE_ARRAY_KEYS

MAX_IMPORT_BYTES = 40 * 1024 ** 3
SCHEMA = "reflection_import.v1"
CHUNK_BYTES = 1024 * 1024
MAX_RECORD_WORKING_BYTES = 32 * 1024 * 1024
DISK_RESERVE_BYTES = 64 * 1024 * 1024


class ImportCapacityError(OSError):
    """Import can be retried after disk space is made available."""


def import_capacity_requirements(source_size: int, *, max_bytes: int = MAX_IMPORT_BYTES) -> int:
    """Check the intake boundary without allocating source-sized objects.

    Three source copies is an initial estimate for the immutable source plus
    SQLite/index/journal overhead, not a guarantee for unusually dense JSON.
    Periodic free-space checks also protect index growth.
    """
    if source_size < 0 or source_size > max_bytes:
        raise ValueError("Reflection input exceeds the 40 GiB import limit")
    return source_size * 3 + DISK_RESERVE_BYTES


def _require_disk_space(path, required=DISK_RESERVE_BYTES):
    free = shutil.disk_usage(path).free
    if free < required:
        raise ImportCapacityError(28, f"Reflection import needs {required} free bytes; {free} available. Free disk space and retry; the source is unchanged.")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            sha.update(chunk)
    return sha.hexdigest()


@dataclass(frozen=True)
class ImportedDatasetRef:
    schema_version: str
    import_id: str
    source_path: str
    index_path: str
    source_filename: str
    source_size: int
    raw_sha256: str
    index_sha256: str
    source_schema_version: str
    run_id: str
    counts: dict[str, int]
    agent_types: tuple[dict[str, Any], ...]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        result = cls(**{**dict(value), "agent_types": tuple(value.get("agent_types", ()))})
        if result.schema_version != SCHEMA:
            raise ValueError("Unsupported Reflection import schema")
        return result


class _Record:
    def __init__(self, prefix, kind, owner, ignored=()):
        from ijson.common import ObjectBuilder
        self.prefix, self.kind, self.owner = prefix, kind, owner
        self.ignored = set(ignored)
        self.builder = ObjectBuilder()
        self.working_bytes = 0

    def consume(self, prefix, event, value):
        relative = prefix[len(self.prefix):].lstrip(".")
        first = relative.split(".", 1)[0]
        if first in self.ignored or (not relative and event == "map_key" and value in self.ignored):
            return
        self.working_bytes += 32 + (4 * len(value) if isinstance(value,str) else 16)
        if self.working_bytes > MAX_RECORD_WORKING_BYTES:
            raise ValueError("One Reflection record exceeds the bounded import working size")
        self.builder.event(event, value)


# The parent builders omit these fields. Feed one catalogue at a time to
# the index so lists, named wrappers and ID-keyed maps share the same ordinals.
_DECISION = "agents.item.decisions.item."
_TASK = _DECISION + "tasks.item."
_CATALOGUES = {
    _DECISION + "memory_view": "memory_view",
    _DECISION + "memory_events": "memory_event",
    _DECISION + "surroundings": "surrounding",
    _TASK + "profile_facts": "profile_fact",
    _TASK + "pathways": "pathway",
    _TASK + "answer_ledger": "answer_ledger",
}


def _catalogue_records(events, container, db):
    """Consume exactly one catalogue from the ijson event stream.

    An object may offer several arrays in arbitrary order. Buffer candidates
    on disk until the contract's preferred array (even an empty one) is known.
    """
    def record(first):
        if first != "start_map":
            raise ValueError("A catalogue item must be an object")
        row = _Record("", "", "")
        row.consume("", first, None)
        depth = 1
        for prefix, event, value in events:
            row.consume(prefix, event, value)
            if event in ("start_map", "start_array"):
                depth += 1
            elif event in ("end_map", "end_array"):
                depth -= 1
            if not depth:
                return row.builder.value
        raise ValueError("Incomplete catalogue item")

    def array():
        for _, event, _ in events:
            if event == "end_array":
                return
            yield record(event)

    if container == "null":
        return
    if container == "start_array":
        yield from array()
        return
    if container != "start_map":
        raise ValueError("Expected a list or catalogue object")

    # Lower rank wins, with keyed records as the last fallback.
    best = len(CATALOGUE_ARRAY_KEYS)
    invalid = False
    for _, event, key in events:
        if event == "end_map":
            break
        if event != "map_key":
            raise ValueError("Invalid catalogue object")
        _, first, _ = next(events)
        rank = CATALOGUE_ARRAY_KEYS.index(key) if key in CATALOGUE_ARRAY_KEYS else len(CATALOGUE_ARRAY_KEYS)
        if first == "start_array" and rank < len(CATALOGUE_ARRAY_KEYS) and rank <= best:
            db.execute("DELETE FROM catalogue_rows")
            best = rank
            invalid = False
            # A higher-priority array may still follow a malformed candidate.
            for _, item_event, _ in events:
                if item_event == "end_array":
                    break
                if item_event == "start_map":
                    db.execute("INSERT INTO catalogue_rows VALUES(?)", (_json(record(item_event)),))
                else:
                    invalid = True
                    _skip_container(events, item_event)
        elif best == len(CATALOGUE_ARRAY_KEYS) and first == "start_map":
            db.execute("INSERT INTO catalogue_rows VALUES(?)", (_json(record(first)),))
        else:
            if best == len(CATALOGUE_ARRAY_KEYS):
                invalid = True
            _skip_container(events, first)
    if invalid:
        raise ValueError("Expected a catalogue of objects")
    for (payload,) in db.execute("SELECT payload FROM catalogue_rows ORDER BY rowid"):
        yield json.loads(payload)
    db.execute("DELETE FROM catalogue_rows")


def _skip_container(events, first):
    if first not in ("start_array", "start_map"):
        return
    depth = 1
    for _, event, _ in events:
        if event in ("start_array", "start_map"):
            depth += 1
        elif event in ("end_array", "end_map"):
            depth -= 1
        if not depth:
            return


def _identity(value):
    return _json([type(value).__name__, value])


def _record_key(kind, record, ordinal):
    fields = {"agent": "agent_id", "decision": "decision_context_id", "task": "task_id",
              "profile_fact": "fact_id", "memory_view": "memory_id", "surrounding": "surrounding_id",
              "answer_ledger": "ledger_id"}
    if kind == "pathway":
        return str(record.get("pid", ordinal))
    field = fields.get(kind)
    return _identity(record[field]) if kind == "agent" else str(record.get(field, ordinal)) if field else str(ordinal)


def _index(source, db, progress_callback=None):
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("Reflection file import requires the ijson package") from exc
    db.execute("CREATE TABLE records(kind TEXT, owner TEXT, key TEXT, ordinal INTEGER, payload TEXT, PRIMARY KEY(kind,owner,key))")
    db.execute("CREATE INDEX ordered_records ON records(kind,owner,ordinal)")
    db.execute("""CREATE INDEX memory_event_lookup ON records
        (owner, CAST(json_extract(payload,'$.memory_event_id') AS TEXT), ordinal)
        WHERE kind='memory_event'""")
    db.execute("CREATE UNIQUE INDEX unique_context ON records(key) WHERE kind='decision'")
    db.execute("CREATE INDEX context_rows ON records(kind,json_extract(payload,'$.decision_context_id'))")
    db.execute("CREATE TEMP TABLE catalogue_rows(payload TEXT)")
    db.execute("CREATE TABLE slots(owner TEXT,key TEXT,task_id TEXT,PRIMARY KEY(owner,key,task_id))")
    db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
    metadata, counts, types = {}, Counter(), Counter()
    source_header = {}
    present_context_tables = set()
    readiness = {}
    route_counts = Counter()
    route_status = route_disposition = ""
    scopes = []
    root = ""
    agent_owner = decision_owner = task_owner = ""
    seen_root = False
    with source.open("rb") as stream:
        events = ijson.parse(stream, use_float=True)
        for prefix, event, value in events:
            if prefix == "" and event == "start_map":
                seen_root = True
            if prefix in ("run_id","contract_revision") and event == "string":
                source_header[prefix] = value
            if prefix == "schema_version" and event == "string":
                metadata["source_schema_version"] = value
                if value == "reflection_signals.v2": root = ""
                elif value == "simulation_reflection_capture.v2": root = "candidate_reflection_payload."
                else: raise ValueError("Unsupported Reflection source schema")
            # Captures may put the candidate before their schema declaration.
            if prefix == "candidate_reflection_payload" and event == "start_map":
                root = "candidate_reflection_payload."
            if prefix.startswith("readiness.") and prefix.count(".")==1 and event in ("number","boolean","null"):
                readiness[prefix.split(".")[1]]=value
            if prefix in {"routing_records.item","route_records.item","routing_events.item"} and event=="start_map":
                route_status=route_disposition=""
            if prefix in {"routing_records.item.status","route_records.item.status","routing_events.item.status"} and event=="string":route_status=value
            if prefix in {"routing_records.item.disposition","route_records.item.disposition","routing_events.item.disposition"} and event=="string":route_disposition=value
            if prefix in {"routing_records.item","route_records.item","routing_events.item"} and event=="end_map":route_counts[str(route_status or route_disposition).casefold()]+=1
            canonical = prefix[len(root):] if root is not None and prefix.startswith(root) else None
            if canonical is not None:
                if canonical.startswith("simulation_context.") and canonical.count(".") == 1 and event == "start_array":
                    present_context_tables.add(canonical.split(".")[1])
                if canonical in ("run_id", "schema_version", "contract_revision") and event in ("string", "number"):
                    metadata[canonical] = value
                target = None
                if canonical == "producer" and event == "start_map": target=("producer", "", ())
                elif canonical == "agents.item" and event == "start_map":
                    target=("agent", "", ("decisions",))
                    agent_owner = "agent#" + str(counts["agent"] + 1)
                elif canonical == "agents.item.decisions.item" and event == "start_map":
                    target=("decision", agent_owner, ("tasks", "memory_view", "memory_events", "surroundings"))
                    decision_owner = "decision#" + str(counts["decision"] + 1)
                elif canonical == "agents.item.decisions.item.tasks.item" and event == "start_map":
                    target=("task", decision_owner, ("profile_facts", "pathways", "answer_ledger"))
                    task_owner = "task#" + str(counts["task"] + 1)
                elif canonical in _CATALOGUES:
                    kind = _CATALOGUES[canonical]
                    owner = task_owner if canonical.startswith(_TASK) else decision_owner
                    for ordinal, item in enumerate(_catalogue_records(events, event, db), 1):
                        db.execute("INSERT INTO records VALUES(?,?,?,?,?)",
                                   (kind, owner, _record_key(kind, item, ordinal), ordinal, _json(item)))
                        counts[kind] += 1
                        if counts[kind] % 500 == 0:
                            _require_disk_space(Path(source).parent)
                            if progress_callback:
                                progress_callback({"phase": "indexing", "records": sum(counts.values())})
                    continue
                elif (event == "start_map" and canonical.startswith("simulation_context.")
                      and canonical.count(".") == 2 and canonical.endswith(".item")):
                    target=(canonical.split(".")[1], "", ())
                if target:
                    kind, owner, ignored=target
                    scopes.append(_Record(prefix, kind, owner, ignored))
                    counts[kind] += 1
                for scope in scopes:
                    scope.consume(prefix,event,value)
                if scopes and prefix==scopes[-1].prefix and event=="end_map":
                    scope=scopes.pop();record=scope.builder.value
                    ordinal=db.execute("SELECT COALESCE(MAX(ordinal),0)+1 FROM records WHERE kind=? AND owner=?",(scope.kind,scope.owner)).fetchone()[0]
                    key=_record_key(scope.kind,record,ordinal)
                    if scope.kind == "task" and str(record.get("status")).strip().lower() == "completed":
                        db.execute("INSERT INTO slots VALUES(?,?,?)",
                                   (scope.owner, record["answer_slot_id"].strip(), key))
                    if scope.kind=="agent":
                        record["_index_owner"]=agent_owner
                        types[str(record.get("agent_type", ""))] += 1
                    elif scope.kind=="decision": record["_index_owner"]=decision_owner
                    elif scope.kind=="task": record["_index_owner"]=task_owner
                    db.execute("INSERT INTO records VALUES(?,?,?,?,?)",(scope.kind,scope.owner,key,ordinal,_json(record)))
                    if sum(counts.values()) % 500 == 0:
                        _require_disk_space(Path(source).parent)
                        if progress_callback:
                            progress_callback({"phase":"indexing","records":sum(counts.values())})
                    if scope.kind=="producer": metadata["producer"]=record
            if sum(counts.values()) % 1000 == 0:
                db.commit()
    if not seen_root or scopes or counts["agent"]==0 or metadata.get("schema_version")!="reflection_signals.v2":
        raise ValueError("Incomplete Reflection dataset")
    if not metadata.get("run_id"):
        raise ValueError("Reflection run_id is required")
    if metadata["source_schema_version"] == "simulation_reflection_capture.v2":
        if any(source_header.get(key) != metadata.get(key) for key in ("run_id","contract_revision")):
            raise ValueError("Diagnostic capture and execution candidate identities differ")
    from reflection_engine.Reflection_engine_main.reflection_source_status import classify_reflection_source_statuses
    source_status=classify_reflection_source_statuses({"readiness":readiness},{"agents":[]})
    grouped=db.execute("SELECT json_extract(payload,'$.status'),COUNT(*) FROM records WHERE kind='task' GROUP BY json_extract(payload,'$.status')")
    completed=failed=empty=unresolved_tasks=0
    for status,count in grouped:
        sample=classify_reflection_source_statuses({}, {"agents":[{"decisions":[{"tasks":[{"status":status}]}]}]})
        completed+=count*sample["completed_task_count"]
        failed+=count*sample["failed_execution_count"]
        empty+=count*sample["valid_no_work_route_count"]
        unresolved_tasks+=count*sample["unresolved_routing_count"]
    source_status["completed_task_count"]=completed
    source_status["failed_execution_count"]=max(source_status["failed_execution_count"],failed)
    source_status["valid_no_work_route_count"]=max(source_status["valid_no_work_route_count"],empty)
    source_status["unresolved_routing_count"]+=unresolved_tasks
    no_work={"no_work","no-work","not_routed","not_applicable","skipped_no_work"}
    unresolved={"unresolved","routing_unresolved","route_failed","unroutable"}
    source_status["valid_no_work_route_count"]+=sum(n for status,n in route_counts.items() if status in no_work)
    source_status["unresolved_routing_count"]+=sum(n for status,n in route_counts.items() if status in unresolved)
    metadata["source_status_counts"]=source_status
    metadata["present_context_tables"]=sorted(present_context_tables)
    metadata["counts"]=dict(counts)
    metadata["agent_types"]=[{"agent_type":kind,"agent_count":n} for kind,n in sorted(types.items())]
    for key,value in metadata.items():db.execute("INSERT INTO metadata VALUES(?,?)",(key,_json(value)))
    db.commit()
    return metadata


def import_local_file(source_path: str | Path, import_root: str | Path, *, max_bytes: int = MAX_IMPORT_BYTES, progress_callback=None) -> ImportedDatasetRef:
    # Pasted paths may include surrounding whitespace or Finder/shell quotes.
    # Keep explicit Path objects literal for filenames that contain end spaces.
    if isinstance(source_path, str):
        source_path = source_path.strip()
        if len(source_path) >= 2 and source_path[0] == source_path[-1] and source_path[0] in {'"', "'"}:
            source_path = source_path[1:-1]
        if not source_path:
            raise ValueError('Enter the path to a Reflection JSON file')
    source=Path(source_path).expanduser().resolve(strict=True)
    if not source.is_file():raise ValueError("Choose a regular Reflection JSON file")
    before=source.stat()
    required_space=import_capacity_requirements(before.st_size,max_bytes=max_bytes)
    root=Path(import_root).resolve();root.mkdir(parents=True,exist_ok=True)
    _require_disk_space(root,required_space)
    partial=Path(tempfile.mkdtemp(prefix=".import-",dir=root))
    try:
        staged=partial/"source.json"; digest=hashlib.sha256();size=0
        with source.open("rb") as incoming, staged.open("xb") as outgoing:
            for chunk in iter(lambda:incoming.read(CHUNK_BYTES),b""):
                size+=len(chunk)
                if size>max_bytes:raise ValueError("Reflection input grew beyond its import limit")
                outgoing.write(chunk);digest.update(chunk)
                if progress_callback:progress_callback({"phase":"copying","bytes":size,"total_bytes":before.st_size})
                current=source.stat()
                if (before.st_ino,before.st_size,before.st_mtime_ns)!=(current.st_ino,current.st_size,current.st_mtime_ns):
                    raise ValueError("Reflection source changed during import")
            outgoing.flush();os.fsync(outgoing.fileno())
        after=source.stat()
        if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns) or size!=before.st_size:
            raise ValueError("Reflection source changed during import")
        index=partial/"index.sqlite3"
        _require_disk_space(partial,size * 2 + DISK_RESERVE_BYTES)
        with sqlite3.connect(index) as db: metadata=_index(staged,db,progress_callback)
        import_id="import_"+uuid.uuid4().hex
        destination=root/import_id
        ref=ImportedDatasetRef(SCHEMA,import_id,str(destination/"source.json"),str(destination/"index.sqlite3"),source.name,size,digest.hexdigest(),_digest(index),metadata["source_schema_version"],metadata["run_id"],metadata["counts"],tuple(metadata["agent_types"]))
        with (partial/"manifest.json").open("x", encoding="utf-8") as manifest:
            manifest.write(_json(ref.to_dict())+"\n")
            manifest.flush()
            os.fsync(manifest.fileno())
        if progress_callback:
            progress_callback({"phase":"publishing","bytes":size,"total_bytes":size})
        partial.rename(destination)
        return ref
    except BaseException:
        shutil.rmtree(partial,ignore_errors=True)
        raise


class DatasetReader:
    def __init__(self, ref: ImportedDatasetRef | Mapping[str, Any], *, verify=True):
        self.ref=ref if isinstance(ref,ImportedDatasetRef) else ImportedDatasetRef.from_dict(ref)
        source,index=Path(self.ref.source_path),Path(self.ref.index_path)
        if source.parent!=index.parent or source.parent.name!=self.ref.import_id:
            raise ValueError("Invalid import file locations")
        manifest=ImportedDatasetRef.from_dict(json.loads((source.parent/"manifest.json").read_text()))
        if manifest!=self.ref:raise ValueError("Import manifest differs from its reference")
        if source.stat().st_size!=self.ref.source_size:raise ValueError("Imported source size changed")
        if verify and (_digest(source)!=self.ref.raw_sha256 or _digest(index)!=self.ref.index_sha256):
            raise ValueError("Imported source or index hash changed")
        self.db=sqlite3.connect(f"file:{index}?mode=ro",uri=True)
        self.db.execute("PRAGMA query_only=ON")
        self.metadata={k:json.loads(v) for k,v in self.db.execute("SELECT key,value FROM metadata")}
        self.counts=self.ref.counts

    def __enter__(self):return self
    def __exit__(self,*_):self.db.close()

    def iter_records(self,kind,owner=None,page_size=128):
        if page_size<=0:raise ValueError("page_size must be positive")
        sql="SELECT payload FROM records WHERE kind=?";args=[kind]
        if owner is not None:sql+=" AND owner=?";args.append(owner)
        sql+=" ORDER BY owner,ordinal"
        cursor=self.db.execute(sql,args)
        for (payload,) in cursor:
            yield json.loads(payload)

    def get_record(self,kind,key,owner=None):
        sql="SELECT payload FROM records WHERE kind=? AND key=?";args=[kind,str(key)]
        if owner is not None:sql+=" AND owner=?";args.append(owner)
        rows=self.db.execute(sql,args).fetchmany(2)
        if len(rows)!=1:raise KeyError((kind,key,owner))
        return json.loads(rows[0][0])

    def iter_agents(self):yield from self.iter_records("agent")

    def memory_with_event(self, item, owner):
        """Use the last matching event in this decision; view fields take precedence."""
        event_id = item.get("memory_event_id")
        if event_id is None:
            return item
        row = self.db.execute(
            "SELECT payload FROM records WHERE kind='memory_event' AND owner=? "
            "AND CAST(json_extract(payload,'$.memory_event_id') AS TEXT)=? "
            "ORDER BY ordinal DESC LIMIT 1", (owner, str(event_id)),
        ).fetchone()
        return {**json.loads(row[0]), **item} if row else item

    def _cited_records(self, kind, family, owner, aliases):
        from .v2_contract import catalogue_alias
        selected = []
        if not aliases:
            return selected
        for ordinal, item in enumerate(self.iter_records(kind, owner), 1):
            if family == "M":
                item = self.memory_with_event(item, owner)
            alias = catalogue_alias(family, item, ordinal)
            if alias in aliases:
                # Filtering must not renumber an implicit V3, M2, etc. to V1/M1.
                if catalogue_alias(family, item, len(selected) + 1) != alias:
                    item = {**item, "alias": alias}
                selected.append(item)
        return selected

    def iter_decisions(self,agent_id=None):
        for agent in self.iter_agents():
            if agent_id is not None and agent["agent_id"]!=agent_id:continue
            for decision in self.iter_records("decision",agent["_index_owner"]):
                yield self._decision(decision)

    def _task(self,task,selected=False):
        task=dict(task);owner=task.pop("_index_owner")
        aliases = {str(a).strip() for a in (task.get("responder") or {}).get("evidence_chain") or []}
        for field, kind, family in (("profile_facts", "profile_fact", "V"), ("pathways", "pathway", "P"),
                                    ("answer_ledger", "answer_ledger", "L")):
            task[field] = (self._cited_records(kind, family, owner, aliases) if selected
                           else list(self.iter_records(kind, owner)))
        return task

    def iter_tasks(self,decision_context_id=None):
        for decision in self.iter_records("decision"):
            if decision_context_id is not None and decision["decision_context_id"]!=decision_context_id:continue
            for task in self.iter_records("task",decision["_index_owner"]):yield self._task(task)

    def _decision(self,decision):
        decision=dict(decision);owner=decision.pop("_index_owner")
        for field,kind in (("memory_view","memory_view"),("memory_events","memory_event"),("surroundings","surrounding")):
            decision[field]=list(self.iter_records(kind,owner))
        decision["tasks"]=[self._task(t) for t in self.iter_records("task",owner)]
        return decision

    def contacted_before_decision(self, decision_context_id, owner_agent_id):
        decision=self.get_record("decision",decision_context_id)
        rows=self.db.execute(
            "SELECT payload FROM records WHERE kind='memory_view' AND owner=? "
            "AND lower(json_extract(payload,'$.direction'))='inbound' "
            "AND lower(json_extract(payload,'$.status'))='landed'",
            (decision["_index_owner"],),
        )
        for (raw,) in rows:
            event=json.loads(raw)
            source=event.get("source_agent_id")
            if type(source) is type(owner_agent_id) and source==owner_agent_id:
                continue
            if source is None or isinstance(source,(bool,list,dict)):
                continue
            if not self.db.execute("SELECT 1 FROM records WHERE kind='agent' AND key=?",(_identity(source),)).fetchone():
                continue
            dp,tick=event.get("decision_point"),event.get("tick")
            if type(dp) is int and type(tick) is int and (dp,tick)<=(decision["decision_point"],decision["tick"]):
                return True
        return False

    def iter_normalized_contexts(self):
        from reflection_engine.Reflection_engine_main.v2_contract import normalize_v2_payload
        indexed_slot_tasks = any(row[1] == "task_id" for row in self.db.execute("PRAGMA table_info(slots)"))
        for agent in self.iter_agents():
            agent=dict(agent);agent_owner=agent.pop("_index_owner")
            for decision in self.iter_records("decision",agent_owner):
                owner=decision["_index_owner"]
                for current in self.iter_records("task",owner):
                    target=self._task(current,selected=True)
                    previous={}
                    for ledger in target.get("answer_ledger",[]):
                        source_id = str(ledger.get("source_task_id") or ledger.get("task_id") or "").strip()
                        if not source_id or source_id == target["task_id"] or source_id in previous:
                            continue
                        try:
                            source = self.get_record("task", source_id, owner)
                        except KeyError:
                            continue  # The normalizer rejects unresolved cited ledger sources.
                        previous[source_id] = self._task(source, selected=True)
                    if indexed_slot_tasks and str(target.get("status")).strip().lower() == "completed":
                        peer = self.db.execute(
                            "SELECT task_id FROM slots WHERE owner=? AND key=? AND task_id<>? LIMIT 1",
                            (owner, target["answer_slot_id"].strip(), target["task_id"]),
                        ).fetchone()
                        if peer and peer[0] not in previous:
                            previous[peer[0]] = self._task(self.get_record("task", peer[0], owner), selected=True)
                    aliases = {str(a).strip() for a in (target.get("responder") or {}).get("evidence_chain") or []}
                    slim={k:v for k,v in decision.items() if k!="_index_owner"}
                    slim.update(tasks=sorted([*previous.values(),target],key=lambda t:t["task_ordinal"]))
                    slim["memory_view"] = self._cited_records("memory_view", "M", owner, aliases)
                    slim["surroundings"] = self._cited_records("surrounding", "SURR", owner, aliases)
                    payload={k:self.metadata[k] for k in ("schema_version","run_id","contract_revision","producer") if k in self.metadata}
                    tables={}
                    table_names=[r[0] for r in self.db.execute("SELECT DISTINCT kind FROM records WHERE kind LIKE '%_table'")]
                    for name in table_names:
                        if name in {"harness_trace_table","simulation_tool_call_table","group_action_table","docking_protocol_table"}:
                            tables[name]=[]
                            continue
                        rows=self.db.execute("SELECT payload FROM records WHERE kind=? AND json_extract(payload,'$.decision_context_id')=? ORDER BY ordinal",(name,decision["decision_context_id"]))
                        tables[name]=[json.loads(r[0]) for r in rows]
                    for required in ("docking_protocol_table","simulation_tool_call_table","group_action_table","harness_trace_table","grid_state_table","agent_placement_table"):
                        tables.setdefault(required,[])
                    payload["simulation_context"]=tables
                    payload["agents"]=[{**agent,"decisions":[slim]}]
                    context=normalize_v2_payload(payload)
                    context.answer_units=[u for u in context.answer_units if u.task_id==target["task_id"]]
                    for d in context.decisions:d.units=list(context.answer_units)
                    yield context


def open_dataset(ref,*,verify=True):return DatasetReader(ref,verify=verify)
