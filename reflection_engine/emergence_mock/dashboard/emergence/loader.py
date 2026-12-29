"""One verified, read-only measurement revision shared by all dashboard projections.

Dataset references use the engine reader. Canonical in-memory measurements use
its validator; schema-less historical artifacts have a deliberately separate
adapter. No reader prepares lookups or writes to the source.
"""
import hashlib
import json
import sqlite3
import sys
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from .identity import typed_identity_token, display_identity

ROOT = Path(__file__).resolve().parents[3] / "Reflection_result"
TABLES = {
    "low_to_high_mapping_table": "observation_id signal_id highlevel_id inventory_id low_level_label direction evidence_ref_id agent_type_id",
    "low_level_signal_table": "signal_id atomic_note",
    "high_level_category_table": "agent_type_id highlevel_id highlevel_label source_node_ids",
    "hierarchy_node_table": "agent_type_id node_id label pyramid_level operation_kind source_node_ids inventory_ids",
    "low_level_inventory_table": "agent_type_id inventory_id label",
    "evidence_catalog_table": "evidence_ref_id source_type source_agent_id canonical_reflection_text",
}
PROJECT_FIELDS = dict(TABLES, **{
    "low_level_signal_table": "signal_id observation_id agent_type_id agent_id atomic_note",
    "evidence_catalog_table": "evidence_ref_id source_type source_agent_id canonical_reflection_text answer_unit_id agent_type_id agent_id",
    "chain_step_table": "answer_unit_id chain_step_id chain_position reasoning_stage source_type evidence_ref_id rendered_segment_text reasoning_contribution agent_type_id agent_id",
    "category_presence_table": "observation_id agent_type_id highlevel_id category_present",
    "observation_profile_table": "observation_id agent_type_id agent_id profile_status",
})
PROJECTION_TABLES = frozenset(TABLES) | {"observations", "chain_step_table", "category_presence_table", "observation_profile_table"}
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024


class DataError(ValueError):
    """A measurement cannot be safely displayed."""


class IdentityError(DataError):
    """Invalid or conflicting identities invalidate the entire measurement."""


class SnapshotChangedError(DataError):
    """The supplied revision no longer identifies the source."""


class ProjectionError(DataError):
    """One optional projection is unavailable; the core identity is sound."""


def discover(root=ROOT):
    sources = []
    for folder in sorted(root.glob("run_*"), reverse=True):
        db = folder / "dataset_measurement/measurement.sqlite3"
        if db.is_file():
            sources.append(db)
        else:
            sources.extend(sorted(folder.glob("*_artifact.json")))
    return sources


def run_folder(path):
    return path.parents[1] if path.suffix == ".sqlite3" else path.parent


def _file_stamp(path):
    try:
        s = path.stat()
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    except FileNotFoundError:
        return None


def stamp(path):
    """Check WAL even on a warm cache hit, then identify this exact revision."""
    path = Path(path).resolve(strict=True)
    wal = _file_stamp(Path(str(path) + "-wal")) if path.suffix == ".sqlite3" else None
    if wal and wal[2]:
        raise SnapshotChangedError("This measurement has uncheckpointed changes. Open a finished snapshot.")
    # SQLite can create/remove an empty WAL when a read-only connection
    # opens. It contains no committed data and is not a measurement revision.
    return (str(path), _file_stamp(path), None, "verified-measurement-v2")


def guard(signature):
    if signature[0] == "memory":
        return  # Frozen, detached in-memory content has no mutable file backing.
    if _file_revision(signature) != stamp(signature[0]):
        raise SnapshotChangedError("The measurement changed. Reload its current revision.")


def _file_revision(signature):
    if len(signature) == 6 and signature[4] == "agent-type":
        return tuple(signature[:4])
    return tuple(signature)


def dataset_menu(source):
    """Read just the picker header. The engine verifies content on a cache miss."""
    if isinstance(source, Snapshot):
        return None
    host = isinstance(source, Mapping)
    if host and source.get("schema") != "reflection_measurement_dataset.v1":
        return None
    try:
        path = Path(source["dataset_path"] if host else source)
        if not host and path.suffix != ".sqlite3":
            return None
        revision = stamp(path)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            header = {k: json.loads(v) for k, v in db.execute(
                "SELECT name,payload FROM metadata WHERE name IN ('measurement','measurement_sha256')")}
        guard(revision)
        digest = header.get("measurement_sha256")
        if not digest or (host and source.get("measurement_sha256") != digest):
            raise IdentityError("Measurement dataset identity mismatch.")
        types = _index(_rows(header["measurement"]["agent_types"], "agent_types"), "agent_type_id", "agent_types")
        if not types:
            raise IdentityError("Measurement has no agent types.")
        return revision, {k: row.get("agent_type") or k for k, row in types.items()}
    except DataError:
        raise
    except (KeyError, TypeError, sqlite3.Error, ValueError) as exc:
        raise DataError(f"Cannot read measurement header: {exc}") from exc


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _engine():
    try:
        from reflection_engine.Reflection_engine_main import dataset_measurement, reflection_measurement
    except ModuleNotFoundError as exc:
        if exc.name != "reflection_engine":
            raise
    else:
        return dataset_measurement, reflection_measurement
    # The standalone dashboard is launched with emergence_mock as cwd. Its
    # sibling engine package is an optional production adapter, not a copy.
    for parent in (Path(__file__).resolve().parents[3], Path(__file__).resolve().parents[4]):
        root = str(parent)
        if root not in sys.path:
            sys.path.insert(0, root)
    try:
        from Reflection_engine_main import dataset_measurement, reflection_measurement
    except ImportError as exc:
        raise DataError("The production engine adapter is unavailable. SQLite references and canonical measurements require the sibling Reflection_engine_main package and its dependencies.") from exc
    return dataset_measurement, reflection_measurement


@dataclass
class Snapshot:
    metadata: dict
    observations: list
    tables: dict
    catalogues: dict
    revision: tuple
    reference: dict = field(default_factory=dict)
    available_tables: frozenset = field(default_factory=frozenset)
    projection_errors: dict = field(default_factory=dict)
    compatibility: str = "canonical"
    population_agents: frozenset | None = None


@dataclass
class Run:
    id: str
    types: dict
    observations: dict
    mentions: list
    tables: dict
    agents: frozenset
    revision: tuple = ()
    available_tables: frozenset = field(default_factory=frozenset)
    projection_errors: dict = field(default_factory=dict)
    reference: dict = field(default_factory=dict)


def _required_id(row, key, table):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise IdentityError(f"Invalid {table}.{key}: expected nonempty text.")
    return value


def _rows(value, name):
    if not isinstance(value, list) or any(not isinstance(r, dict) for r in value):
        raise DataError(f"{name} must be an array of objects.")
    return value


def _index(rows, key, name, *, typed=False):
    index = {}
    for row in rows:
        identity = _required_id(row, key, name)
        if typed:
            identity = (_required_id(row, "agent_type_id", name), identity)
        if identity in index:
            raise IdentityError(f"Duplicate {name} identity: {identity!r}")
        index[identity] = row
    return index


def _validate(snapshot):
    m, tables = snapshot.metadata, snapshot.tables
    types = _index(_rows(m.get("agent_types"), "agent_types"), "agent_type_id", "agent_types")
    if not types:
        raise IdentityError("Measurement has no agent types.")
    if not isinstance(m.get("run_id"), str) or not m["run_id"].strip():
        raise IdentityError("Measurement run_id is required.")
    obs = _index(_rows(snapshot.observations, "observations"), "observation_id", "observations")
    for row in obs.values():
        if row.get("agent_type_id") not in types:
            raise IdentityError("Observation references an unknown agent type.")
        if row.get("context") is not None and not isinstance(row["context"], Mapping):
            raise IdentityError("Observation context must be an object.")
        try:
            typed_identity_token(row["agent_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise IdentityError("Observation has an invalid typed agent identity.") from exc
        for key in ("decision_point", "tick"):
            value = (row.get("context") or {}).get(key)
            if value not in (None, ""):
                try:
                    if isinstance(value, bool) or int(value) != float(value):
                        raise ValueError()
                except (TypeError, ValueError, OverflowError) as exc:
                    raise IdentityError(f"Invalid observation context.{key}.") from exc
    indexed = {}
    for name, key in (("high_level_category_table", "highlevel_id"),
                      ("low_level_inventory_table", "inventory_id"),
                      ("hierarchy_node_table", "node_id")):
        indexed[name] = _index(tables.get(name, []), key, name, typed=True)
        if any(t not in types for t, _ in indexed[name]):
            raise IdentityError(f"{name} references an unknown agent type.")
    signals = _index(tables.get("low_level_signal_table", []), "signal_id", "low_level_signal_table")
    evidence = _index(tables.get("evidence_catalog_table", []), "evidence_ref_id", "evidence_catalog_table")
    profiles = _index(tables.get("observation_profile_table", []), "observation_id", "observation_profile_table")
    def observation_join(row, key, name):
        identity = _required_id(row, key, name)
        if identity not in obs:
            raise IdentityError(f"Unknown observation reference in {name}: {identity}")
        answer = obs[identity]
        if "agent_type_id" in row and row["agent_type_id"] != answer["agent_type_id"]:
            raise IdentityError(f"{name} and observation have different agent_type_id values.")
        if "agent_id" in row and typed_identity_token(row["agent_id"]) != typed_identity_token(answer["agent_id"]):
            raise IdentityError(f"{name} and observation have different agent identities.")
        return answer
    for name in ("low_level_signal_table", "observation_profile_table", "category_presence_table", "low_to_high_mapping_table"):
        for row in tables.get(name, []):
            if name != "low_level_signal_table" or "observation_id" in row:
                answer = observation_join(row, "observation_id", name)
                for field, target in (("highlevel_id", "high_level_category_table"), ("inventory_id", "low_level_inventory_table")):
                    if field in row and (answer["agent_type_id"], row[field]) not in indexed[target]:
                        raise IdentityError(f"{name} references an unknown type-scoped {field}.")
    for row in tables.get("low_to_high_mapping_table", []):
        for key in ("observation_id", "signal_id", "highlevel_id", "inventory_id", "agent_type_id"):
            _required_id(row, key, "low_to_high_mapping_table")
        if row["signal_id"] not in signals:
            raise IdentityError("Mapping references an unknown signal.")
        signal = signals[row["signal_id"]]
        if signal.get("observation_id", row["observation_id"]) != row["observation_id"]:
            raise IdentityError("Mapping signal belongs to a different observation.")
        ref = row.get("evidence_ref_id")
        if ref in evidence and evidence[ref].get("answer_unit_id", row["observation_id"]) != row["observation_id"]:
            raise IdentityError("Mapping evidence belongs to a different observation.")
    # Duplicate recorded step IDs are identity corruption, independently of
    # whether their optional numerical position can be interpreted.
    step_ids = [r for r in tables.get("chain_step_table", []) if "chain_step_id" in r]
    _index(step_ids, "chain_step_id", "chain_step_table")
    presence_keys = set()
    for row in tables.get("category_presence_table", []):
        key = (row["observation_id"], row.get("highlevel_id"))
        if key in presence_keys:
            raise IdentityError("Duplicate category presence identity.")
        presence_keys.add(key)
    # Historical source catalogues also contain evidence for unrealised answer
    # units. They are not members of this measurement. Validate every consumed
    # join, while leaving unconsumed catalogue records outside the population.
    for row in evidence.values():
        if row.get("answer_unit_id") in obs:
            observation_join(row, "answer_unit_id", "evidence_catalog_table")
    for row in tables.get("chain_step_table", []):
        observation_join(row, "answer_unit_id", "chain_step_table")
        ref = row.get("evidence_ref_id")
        if ref in evidence and evidence[ref].get("answer_unit_id", row["answer_unit_id"]) != row["answer_unit_id"]:
            raise IdentityError("Chain evidence belongs to a different observation.")
    missing_details = []
    for name, key in (("low_to_high_mapping_table", "low_level_label"),
                      ("high_level_category_table", "highlevel_label"),
                      ("low_level_inventory_table", "label")):
        if any(key not in row for row in tables.get(name, [])):
            missing_details.append(f"{name}.{key}")
    if missing_details:
        snapshot.projection_errors["labels"] = "Missing recorded label details: " + ", ".join(missing_details)
    # Chain order is an optional analytical projection. Its malformed content
    # must not prevent a sound observation/label population from opening.
    try:
        positions = set()
        for row in tables.get("chain_step_table", []):
            value = row.get("chain_position")
            if isinstance(value, bool) or value is None or int(value) != float(value) or int(value) < 1:
                raise ProjectionError("Recorded chain positions must be positive integers.")
            key = (row["answer_unit_id"], int(value))
            if key in positions:
                raise ProjectionError("Recorded chain positions are duplicated within an answer.")
            positions.add(key)
    except (TypeError, ValueError, OverflowError) as exc:
        snapshot.projection_errors["chains"] = str(exc) or "Malformed recorded chain position."
    return snapshot


def _memory(measurement, revision=(), reference=None):
    schema = measurement.get("schema")
    compatibility = "canonical"
    if schema == "reflection_measurement":
        _, core = _engine()
        measurement = core.validate_reflection_measurement(measurement)
    elif schema is None:
        compatibility = "historical-schema-less-v0"
        if "measurement_sha256" in measurement:
            unhashed = dict(measurement); unhashed.pop("measurement_sha256")
            if measurement["measurement_sha256"] != _digest(unhashed):
                raise IdentityError("Historical measurement hash does not match frozen content.")
    else:
        raise DataError(f"Unsupported inner measurement schema: {schema!r}")
    m = dict(measurement)
    observations = _rows(m.get("observations"), "observations")
    if compatibility != "canonical" and "agent_types" not in m:
        # Earliest decision-reader exports contained observations and no type
        # catalogue. Preserve exactly those named type IDs, with ID as label.
        m["agent_types"] = [{"agent_type_id": t, "agent_type": t} for t in
                            sorted({r.get("agent_type_id") for r in observations if isinstance(r.get("agent_type_id"), str)})]
        m.setdefault("run_id", "historical-unlabelled")
    tables = {}
    for group in (m.get("tables") or {}, m.get("provenance") or {}):
        if not isinstance(group, dict):
            raise DataError("Measurement table groups must be objects.")
        for name, rows in group.items():
            if name in PROJECTION_TABLES:
                if name in tables and _digest(tables[name]) != _digest(rows):
                    raise IdentityError(f"Conflicting table aliases for {name}.")
                tables[name] = _rows(rows, name)
    reference = dict(reference or {})
    reference.update({k: m[k] for k in ("run_id", "measurement_sha256", "parent_dataset_sha256", "reporting_policy") if k in m})
    if compatibility != "canonical":
        reference["legacy_artifact_sha256"] = _digest(measurement)
    revision = revision or ("memory", _digest(measurement))
    metadata = {k: v for k, v in m.items() if k not in {"observations", "tables", "provenance", "identity_catalogues"}}
    available, errors = set(tables), {}
    if m.get("reporting_policy") == "scoped_reports.v2" and not tables.get("evidence_catalog_table"):
        available.discard("evidence_catalog_table")
        errors["evidence catalogue"] = ("This scoped report did not load evidence details. "
                                        "The host must hydrate selected evidence through its report reader.")
    return _validate(Snapshot(metadata, observations, tables, m.get("identity_catalogues") or {},
                              revision, reference, frozenset(available), errors, compatibility))


def snapshot(source, *, expected_revision=None):
    """Accept a path, a production dataset reference, or a frozen measurement."""
    if isinstance(source, Snapshot):
        if expected_revision is not None and tuple(expected_revision) != tuple(source.revision):
            raise SnapshotChangedError("The snapshot has a different verified revision.")
        guard(source.revision)
        return source
    try:
        if isinstance(source, Mapping):
            if "measurement" in source and source.get("schema") not in (None, "reflection_run_artifact"):
                raise DataError("Unsupported artifact schema.")
            if source.get("schema") == "reflection_measurement_dataset.v1":
                path = Path(source["dataset_path"])
                revision = stamp(path)
                if expected_revision and tuple(expected_revision) != revision:
                    raise SnapshotChangedError("Measurement revision changed before reading.")
                return _dataset(dict(source), revision)
            value = source.get("measurement", source)
            return _memory(value)
        path = Path(source)
        revision = stamp(path)
        if expected_revision and _file_revision(expected_revision) != revision:
            raise SnapshotChangedError("Measurement revision changed before reading.")
        if path.suffix == ".sqlite3":
            if expected_revision:
                revision = tuple(expected_revision)
            # Standalone discovery has no host reference. Read only the reference
            # header, then let the production reader verify content and identity.
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                raw = db.execute("SELECT payload FROM metadata WHERE name='measurement_sha256'").fetchone()
            if raw is None:
                raise IdentityError("Measurement dataset has no verified content digest.")
            result = _dataset(dict(schema="reflection_measurement_dataset.v1", dataset_path=str(path.resolve()),
                                   measurement_sha256=json.loads(raw[0])), revision)
        else:
            if path.stat().st_size > MAX_SNAPSHOT_BYTES:
                raise DataError("Measurement artifact exceeds the 64 MiB reader budget.")
            with path.open(encoding="utf-8") as f:
                artifact = json.load(f)
            if artifact.get("schema") not in (None, "reflection_run_artifact"):
                raise DataError("Unsupported artifact schema.")
            result = _memory(artifact.get("measurement", artifact), revision)
        guard(revision)
        return result
    except DataError:
        raise
    except (KeyError, TypeError, OSError, sqlite3.Error, ValueError, OverflowError) as exc:
        raise DataError(f"Cannot read measurement: {exc}") from exc


def _scope_filter(name, cohort, ids, tables):
    """Join indirect evidence by answer ID, never by sender or SQLite scope."""
    if cohort is None or name == "observations":
        return "", ()
    if name in {"hierarchy_node_table", "high_level_category_table", "low_level_inventory_table"}:
        return " AND json_extract(payload,'$.agent_type_id')=?", (cohort,)
    key = "answer_unit_id" if name in {"chain_step_table", "evidence_catalog_table"} else "observation_id"
    condition = f"json_extract(payload,'$.{key}') IN (SELECT value FROM json_each(?))"
    args = [ids]
    # Historical signals can lack observation IDs. Include referenced rows
    # even on conflicting IDs so validation still rejects crossing answers.
    if name in {"low_level_signal_table", "evidence_catalog_table"}:
        ref = "signal_id" if name == "low_level_signal_table" else "evidence_ref_id"
        refs = {r[ref] for t in ("low_to_high_mapping_table", "chain_step_table")
                for r in tables.get(t, ()) if r.get(ref)}
        condition += f" OR json_extract(payload,'$.{ref}') IN (SELECT value FROM json_each(?))"
        args.append(json.dumps(sorted(refs)))
    return " AND (" + condition + ")", args


def _dataset(reference, revision):
    dataset, _ = _engine()
    with dataset.open_measurement(reference) as reader:
        metadata = reader.metadata.get("measurement") or {}
        if metadata.get("schema") != dataset.SCHEMA or metadata.get("table_schema") != "reflection_symbolic_tables":
            raise DataError("Unsupported measurement dataset schema.")
        reference = {**reference, "run_id": metadata.get("run_id")}
        reader.connection.execute("BEGIN")
        names = set(reader.metadata.get("table_names", ())) | set(reader.metadata.get("provenance_names", ()))
        selected = names & PROJECTION_TABLES
        selected.add("observations")
        used, tables = 0, {}
        observations = []
        cohort = revision[5] if len(revision) == 6 else None
        ids, population = None, None
        if cohort is not None:
            types = _index(_rows(metadata.get("agent_types"), "agent_types"), "agent_type_id", "agent_types")
            if cohort not in types:
                raise IdentityError("The host-selected agent type is not part of this measurement revision.")
        # Resolve answer ownership first, then mappings before their evidence.
        order = ["observations", "low_to_high_mapping_table", "chain_step_table"]
        for name in [n for n in order if n in selected] + sorted(selected.difference(order)):
            params = ()
            if name == "observations":
                projection = "payload"
                if cohort is not None:
                    # Keep only identity fields for other types. The JSON arrow
                    # preserves typed IDs, including booleans, without coercion.
                    projection = """CASE WHEN json_extract(payload,'$.agent_type_id')=? THEN payload
                        ELSE json_object('observation_id',payload->'$.observation_id',
                                         'agent_type_id',payload->'$.agent_type_id',
                                         'agent_id',payload->'$.agent_id') END"""
                    params = (cohort,)
            else:
                fields = PROJECT_FIELDS[name].split()
                projection = "json_object(" + ",".join(
                    "'" + key + "',CASE json_type(payload,'$." + key + "') "
                    "WHEN 'true' THEN json('true') WHEN 'false' THEN json('false') "
                    "ELSE json_extract(payload,'$." + key + "') END" for key in fields) + ")"
            records = []
            where, args = _scope_filter(name, cohort, ids, tables)
            query = ("SELECT " + projection + ", (SELECT json_group_array(key) FROM json_each(rows.payload)) "
                     "FROM rows WHERE kind=?" + where + " ORDER BY ordinal")
            for payload, raw_keys in reader.connection.execute(query, (*params, name, *args)):
                used += len(payload.encode("utf-8"))
                if used > MAX_SNAPSHOT_BYTES:
                    raise DataError("Measurement projection exceeds the 64 MiB reader budget.")
                # Preserve explicit JSON null while omitting fields that did
                # not exist in a historical source row. Identity validation
                # must see the same values in SQLite and memory adapters.
                row = json.loads(payload)
                if name != "observations":
                    recorded_keys = set(json.loads(raw_keys))
                    row = {k: v for k, v in row.items() if k in recorded_keys}
                records.append(row)
            if name == "observations":
                observations = records
                if cohort is not None:
                    _index(records, "observation_id", "observations")
                    if any(r.get("agent_type_id") not in types for r in records):
                        raise IdentityError("Observation references an unknown agent type.")
                    # Sender classification needs all peers, including other types.
                    population = frozenset(typed_identity_token(r["agent_id"]) for r in records)
                    observations = [r for r in records if r["agent_type_id"] == cohort]
                    ids = json.dumps([r["observation_id"] for r in observations])
                    metadata = dict(metadata, agent_types=[types[cohort]])
            else: tables[name] = records
        result = _validate(Snapshot(dict(metadata), observations, tables,
                                    reader.metadata.get("identity_catalogues") or {}, revision,
                                    dict(reference), frozenset(names), population_agents=population))
    guard(revision)
    return result


def from_snapshot(saved):
    m, rows = saved.metadata, lambda k: saved.tables.get(k, [])
    types = {r["agent_type_id"]: r.get("agent_type") or r["agent_type_id"] for r in m["agent_types"]}
    statuses = {r["observation_id"]: r.get("profile_status") for r in rows("observation_profile_table")}
    obs = {}
    for row in saved.observations:
        ctx = row.get("context") or {}
        contacted = str(ctx.get("contacted_before_decision", "")).lower()
        obs[row["observation_id"]] = dict(agent=row["agent_id"], agent_token=typed_identity_token(row["agent_id"]),
            agent_label=display_identity(row["agent_id"]), type=row["agent_type_id"],
            answer=row.get("surfaced_response") or "", semantic_status=statuses.get(row["observation_id"]),
            semantic_status_available="observation_profile_table" in saved.available_tables,
            status_available="observation_profile_table" in saved.available_tables,
            step=(int(ctx.get("decision_point") or 0), int(ctx.get("tick") or 0)), phase=ctx.get("abm_colour") or "unspecified",
            task=ctx.get("task_title") or "Unspecified", contacted={"true":"Yes","false":"No",
            "1":"Yes","0":"No"}.get(contacted, "Unspecified"))
    tables = {}
    for name, fields in TABLES.items():
        keys = fields.split()
        records = []
        for row in rows(name):
            records.append({key: row.get(key) for key in keys})
        tables[name] = records
    ev = {r["evidence_ref_id"]: r for r in tables.pop("evidence_catalog_table")}
    notes = {r["signal_id"]: r["atomic_note"] for r in tables.pop("low_level_signal_table")}
    mentions, seen = [], set()
    for r in tables.pop("low_to_high_mapping_table"):
        if "labels" in saved.projection_errors:
            continue
        key = (r["observation_id"], r["signal_id"], r["highlevel_id"])
        if key in seen:
            continue
        seen.add(key)
        o = obs[r["observation_id"]]
        e = ev.get(r["evidence_ref_id"]) or {}
        mentions.append(dict(**o, obs=r["observation_id"], topic=r["highlevel_id"], inventory=r["inventory_id"],
            wording=r["low_level_label"], direction=r["direction"], source=e.get("source_type"),
            resolved=bool(e), sender=e.get("source_agent_id"), note=notes.get(r["signal_id"], ""),
            text=e.get("canonical_reflection_text") or ""))
    return Run(m["run_id"], types, obs, mentions, tables, saved.population_agents or frozenset(o["agent_token"] for o in obs.values()),
               saved.revision, saved.available_tables, dict(saved.projection_errors), dict(saved.reference))


def load(source):
    return from_snapshot(snapshot(source))
