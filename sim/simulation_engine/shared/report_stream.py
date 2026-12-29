"""Stream normalized report JSON and inspect only the fields used by finalization."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing, nullcontext
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

import networkx as nx
import ijson
from ijson.backends import python as strict_json

from .report_json import normalize_report_json


def value_events(value, path="$", seen=None, *, source_order=False):
    """Existing report normalization, with list/tuple/map contents visited lazily."""
    seen = set() if seen is None else seen
    graph = isinstance(value, nx.Graph)
    record = is_dataclass(value) and not isinstance(value, type)
    if not graph and not record and not isinstance(value, (Mapping, list, tuple, set, _Sequence)):
        normalized = normalize_report_json(value, _path=path, _seen=seen)
        if isinstance(normalized, (dict, list)):
            yield from value_events(normalized, path, seen, source_order=source_order)
        else:
            yield "scalar", normalized
        return
    identity = id(value)
    if identity in seen:
        raise ValueError(f"Cyclic report value at {path[:180]}")
    seen.add(identity)
    try:
        if graph:
            yield from value_events(_graph_fields(value), path, seen, source_order=source_order)
        elif record:
            yield from value_events({field.name: getattr(value, field.name) for field in fields(value)}, path, seen, source_order=source_order)
        elif source_order and isinstance(value, Mapping):
            # Diagnostics follow the processor's insertion order. Spill collision
            # tracking on wide objects so a rejected report stays affordable.
            with closing(sqlite3.connect("")) if len(value) > 512 else nullcontext(None) as disk:
                names = set()
                if disk is not None:
                    disk.execute("CREATE TABLE names (name BLOB PRIMARY KEY) WITHOUT ROWID")
                yield "start_map", None
                for index, (key, item) in enumerate(value.items()):
                    normalize_report_json(key, _path=(path + f".<key {index}>")[:180], _seen=seen)
                    name = str(key)
                    if disk is None:
                        duplicate = name in names
                        names.add(name)
                    else:
                        inserted = disk.execute("INSERT OR IGNORE INTO names VALUES(?)",
                                                (name.encode("utf8", "surrogatepass"),))
                        duplicate = inserted.rowcount == 0
                    if duplicate:
                        raise ValueError(f"Report key collision at {path[:180]} (key {index})")
                    yield "map_key", name
                    yield from value_events(item, (path + "." + name[:60])[:180], seen, source_order=True)
                yield "end_map", None
        elif isinstance(value, (Mapping, set)) and len(value) > 512:
            yield from _wide_events(value, path, seen)
        elif isinstance(value, Mapping):
            keys = {}
            for index, key in enumerate(value):
                normalize_report_json(key, _path=(path + f".<key {index}>")[:180], _seen=seen)
                name = str(key)
                if name in keys:
                    raise ValueError(f"Report key collision at {path[:180]} (key {index})")
                keys[name] = key
            yield "start_map", None
            for name in sorted(keys):
                yield "map_key", name
                yield from value_events(value[keys[name]], (path + "." + name[:60])[:180], seen)
            yield "end_map", None
        else:
            yield "start_array", None
            for index, item in enumerate(sorted(value, key=str) if isinstance(value, set) else value):
                yield from value_events(item, (path + f"[{index}]")[:180], seen, source_order=source_order)
            yield "end_array", None
    finally:
        seen.remove(identity)


class _Sequence:
    def __init__(self, items):
        self.items = items

    def __iter__(self):
        return iter(self.items)


def _graph_fields(graph):
    # Ask the installed NetworkX for the default node/edge collection names.
    # The graph class may be a user subclass with a required constructor.
    result = nx.node_link_data(nx.MultiDiGraph() if graph.is_multigraph() else nx.DiGraph())
    edge_key = next(key for key in result if key not in {"directed", "multigraph", "graph", "nodes"})
    result.update(graph=graph.graph, directed=graph.is_directed(),
                  nodes=_Sequence(({**graph.nodes[n], "id": n} for n in graph)))
    if graph.is_multigraph():
        rows = ({**attrs, "source": u, "target": v, "key": k}
                for u, v, k, attrs in graph.edges(keys=True, data=True))
    else:
        rows = ({**attrs, "source": u, "target": v} for u, v, attrs in graph.edges(data=True))
    result[edge_key] = _Sequence(rows)
    return result


class _RangeReader:
    def __init__(self, file, start, size):
        file.seek(start)
        self.file, self.remaining = file, size

    def read(self, count):
        data = self.file.read(self.remaining if count < 0 else min(count, self.remaining))
        self.remaining -= len(data)
        return data


def _wide_events(value, path, seen):
    """External stable sort with a bounded cache, even for mixed Python keys."""
    mapping = isinstance(value, Mapping)
    with tempfile.TemporaryDirectory(prefix="simulation-report-sort-") as folder, closing(
        sqlite3.connect(str(Path(folder) / "order.db"))
    ) as conn, tempfile.TemporaryFile(dir=folder) as spool:
        conn.execute("PRAGMA cache_size=-1024")
        conn.execute("CREATE TABLE fields (name TEXT, ordinal INTEGER, start INTEGER, size INTEGER)")
        if mapping:
            conn.execute("CREATE UNIQUE INDEX names ON fields(name)")
        for ordinal, key in enumerate(value):
            if mapping:
                normalize_report_json(key, _path=(path + f".<key {ordinal}>")[:180], _seen=seen)
            name = str(key)
            start = spool.tell()
            try:
                conn.execute("INSERT INTO fields VALUES (?,?,?,0)", (name, ordinal, start))
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Report key collision at {path[:180]} (key {ordinal})") from exc
            # String keys can look up the live value directly, without serializing it to disk.
            if mapping and type(key) is str:
                continue
            child_path = (path + ("." + name[:60] if mapping else f"[{ordinal}]"))[:180]
            events = value_events(value[key] if mapping else key, child_path, seen)
            _Writer(spool).value(events, next(events), None)
            # Exhaust the generator so its ancestor-cycle marker is released.
            if next(events, None) is not None:
                raise ValueError("Trailing report value")
            conn.execute("UPDATE fields SET size=? WHERE rowid=last_insert_rowid()", (spool.tell() - start,))
        yield ("start_map" if mapping else "start_array"), None
        for name, start, size in conn.execute("SELECT name,start,size FROM fields ORDER BY name,ordinal"):
            if mapping:
                yield "map_key", name
            if size:
                yield from strict_json.basic_parse(_RangeReader(spool, start, size))
            else:
                yield from value_events(value[name], (path + "." + name[:60])[:180], seen)
        yield ("end_map" if mapping else "end_array"), None


def _scalar_parts(value):
    if isinstance(value, str) and len(value) > 16384:
        yield b'"'
        for offset in range(0, len(value), 16384):
            yield json.dumps(value[offset:offset + 16384], ensure_ascii=False)[1:-1].encode()
        yield b'"'
    else:
        yield json.dumps(value, ensure_ascii=False, allow_nan=False).encode()


class _Unsorted(ValueError):
    pass


# Only declared report fields are retained in the validation projection.
_ANY = object()
_FAILURES = object()
_STEP = {"ok": True, "failures": _FAILURES}
_TICK = {"ok": True, "execution_failures": _FAILURES,
         "tick_summary": {"execution_failure_count": True}, "steps": {_ANY: _STEP}}
_DP = {"ok": True, "execution_failures": _FAILURES,
       "dp_summary": {"execution_failure_count": True}, "ticks": {_ANY: _TICK}}
_REPORT = {"status": True, "run_id": True, "decision_points": {_ANY: _DP},
           "run_summary": {"execution_failure_count": True, "execution_failures": _FAILURES,
                           "total_ticks_run": True, "reflection_ingestion": {
                               key: True for key in ("enabled", "saved_raw", "saved_canonical",
                                   "canonical_ready", "raw_sha256", "canonical_sha256",
                                   "raw_bytes", "canonical_bytes")}}}


class _FailureList(list):
    """Only the emptiness and exact length are used by the failure validator."""
    def __init__(self, count):
        super().__init__([None] if count else [])
        self.count = count

    def __len__(self):
        return self.count


@dataclass
class ReportAudit:
    projection: dict
    fingerprint: str
    pretty_hash: str


class _Writer:
    def __init__(self, target=None, *, base_indent=0):
        self.compact = hashlib.sha256()
        self.pretty = hashlib.sha256()
        self.target = target
        self.base_indent = base_indent

    def token(self, data):
        self.compact.update(data)
        self.layout(data)

    def layout(self, data):
        self.pretty.update(data)
        if self.target is not None:
            self.target.write(data)

    def line(self, depth):
        self.layout(b"\n" + b"  " * (depth + self.base_indent))

    def value(self, events, first, schema, depth=0):
        event, value = first
        mapping = event == "start_map"
        if not mapping and event != "start_array":
            if event not in {"scalar", "string", "number", "boolean", "null", "integer", "double"}:
                raise ValueError("Expected a JSON value")
            if isinstance(value, Decimal):
                value = float(value)
            for part in _scalar_parts(value):
                self.token(part)
            return value if schema is not None else None
        self.token(b"{" if mapping else b"[")
        result = {} if mapping and schema is not None else None
        count = 0
        previous = None
        end = "end_map" if mapping else "end_array"
        for child in events:
            if child[0] == end:
                break
            if count:
                self.token(b",")
            self.line(depth + 1)
            name = None
            subschema = None
            if mapping:
                if child[0] != "map_key":
                    raise ValueError("Expected a JSON object key")
                name = child[1]
                if previous is not None and previous >= name:
                    raise _Unsorted()
                previous = name
                for part in _scalar_parts(name):
                    self.token(part)
                self.token(b":")
                self.layout(b" ")
                child = next(events)
                if isinstance(schema, dict):
                    subschema = schema.get(name, schema.get(_ANY))
            selected = self.value(events, child, subschema, depth + 1)
            if mapping and subschema is not None:
                result[name] = selected
            count += 1
        else:
            raise ValueError("Truncated report JSON")
        if count:
            self.line(depth)
        self.token(b"}" if mapping else b"]")
        if not mapping and schema is not None:
            return _FailureList(count)
        return result


def audit_value(value, target=None):
    try:
        return audit_events(value_events(value), target)
    except (ValueError, TypeError):
        # Normalization historically reports the first invalid input in source
        # order, before the writer sorts keys and encodes UTF-8.
        for _ in value_events(value, source_order=True):
            pass
        raise


def audit_events(events, target=None, *, base_indent=0, embedded=False):
    writer = _Writer(target, base_indent=base_indent)
    events = iter(events)
    first = next(events)
    metadata = {}
    if embedded:
        if first[0] != "start_map":
            raise ValueError("Completed computation must be an object")
        projection = None
        previous = None
        for event, name in events:
            if event == "end_map":
                break
            if event != "map_key":
                raise ValueError("Invalid computation envelope")
            if previous is not None and name <= previous:
                raise _Unsorted()
            previous = name
            first = next(events)
            if name == "report":
                projection = writer.value(events, first, _REPORT)
            else:
                # Envelope metadata is scalar. Drain unknown extensions independently.
                metadata[name] = _Writer().value(events, first, True)
    else:
        projection = writer.value(events, first, _REPORT)
    if next(events, None) is not None or not isinstance(projection, dict):
        raise ValueError("Expected a single report object")
    writer.token(b"\n")
    return ReportAudit(projection, writer.compact.hexdigest(), writer.pretty.hexdigest()), metadata


class _DiskJSON:
    """Indexed values for unordered legacy files and exceptional mismatch diagnostics."""
    def __init__(self, conn):
        self.conn = conn
        conn.execute("PRAGMA cache_size=-2048")
        conn.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY, kind TEXT, scalar TEXT)")
        conn.execute("CREATE TABLE edges (parent INTEGER, name TEXT, ordinal INTEGER, child INTEGER,"
                     " UNIQUE(parent,name))")
        conn.execute("CREATE INDEX ordered_items ON edges(parent,ordinal)")

    def store(self, events):
        events = iter(events)
        def insert(first):
            event, value = first
            if event not in {"start_map", "start_array"}:
                scalar = float(value) if isinstance(value, Decimal) else value
                return self.conn.execute("INSERT INTO nodes(kind,scalar) VALUES ('scalar',?)",
                                         (json.dumps(scalar, allow_nan=False),)).lastrowid
            node = self.conn.execute("INSERT INTO nodes(kind) VALUES (?)", (event,)).lastrowid
            for index, child in enumerate(events):
                if child[0] in {"end_map", "end_array"}:
                    break
                key = child[1] if event == "start_map" else None
                target = insert(next(events) if event == "start_map" else child)
                self.conn.execute("INSERT INTO edges VALUES(?,?,?,?) ON CONFLICT(parent,name) "
                                  "DO UPDATE SET child=excluded.child", (node, key, index, target))
            return node
        root = insert(next(events))
        if next(events, None) is not None:
            raise ValueError("Trailing report content")
        return root

    def children(self, node, order):
        return self.conn.execute(f"SELECT name,child FROM edges WHERE parent=? ORDER BY {order}", (node,))

    def node(self, node):
        return self.conn.execute("SELECT kind,scalar FROM nodes WHERE id=?", (node,)).fetchone()

    def emit(self, node):
        event, data = self.node(node)
        if event == "scalar":
            yield event, json.loads(data)
            return
        yield event, None
        for name, child in self.children(node, "name" if event == "start_map" else "ordinal"):
            if event == "start_map":
                yield "map_key", name
            yield from self.emit(child)
        yield ("end_map" if event == "start_map" else "end_array"), None

    def difference(self, a, b, path="$"):
        left, left_data = self.node(a)
        right, right_data = self.node(b)
        def typename(kind, data):
            if kind == "scalar":
                return type(json.loads(data)).__name__
            return "list" if kind == "start_array" else "dict"
        lt, rt = typename(left, left_data), typename(right, right_data)
        if lt != rt:
            return f"{path} ({lt} != {rt})"
        if left == "scalar":
            if left_data != right_data:
                return f"{path} ({lt} values differ)"
            return None
        count = "SELECT COUNT(*) FROM edges WHERE parent=?"
        if self.conn.execute(count,(a,)).fetchone() != self.conn.execute(count,(b,)).fetchone():
            return path + (" (object keys differ)" if left == "start_map" else " (array lengths differ)")
        if left == "start_map":
            missing = self.conn.execute("SELECT name FROM edges WHERE parent=? EXCEPT "
                                        "SELECT name FROM edges WHERE parent=? LIMIT 1",(a,b)).fetchone()
            if missing:
                return f"{path} (object keys differ)"
        for index, (name, child) in enumerate(self.children(a, "ordinal")):
            if name is None:
                query, key, suffix = "ordinal", index, f"[{index}]"
            else:
                query, key, suffix = "name", name, "." + name[:60]
            other = self.conn.execute(f"SELECT child FROM edges WHERE parent=? AND {query}=?",
                                      (b,key)).fetchone()[0]
            result = self.difference(child, other, (path + suffix)[:180])
            if result:
                return result
        return None


def _ordered_events(handle):
    with tempfile.TemporaryDirectory(prefix="simulation-report-order-") as folder, closing(
        sqlite3.connect(str(Path(folder) / "fields.db"))
    ) as conn:
        tree = _DiskJSON(conn)
        yield from tree.emit(tree.store(strict_json.basic_parse(handle)))


class _CheckedInput:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.source.read(size)
        self.digest.update(data)
        return data


def scan_file(path, *, embedded=False, target=None, expected_checksum=None):
    with Path(path).open("rb") as source:
        handle = _CheckedInput(source)
        try:
            try:
                result = audit_events(strict_json.basic_parse(handle), target, embedded=embedded)
            except _Unsorted:
                source.seek(0)
                handle = _CheckedInput(source)
                if target is not None:
                    target.seek(0)
                    target.truncate()
                result = audit_events(_ordered_events(handle), target, embedded=embedded)
        except (ijson.JSONError, StopIteration, OverflowError) as exc:
            raise ValueError(f"Invalid report JSON: {path.name}") from exc
        if expected_checksum is not None and handle.digest.hexdigest() != expected_checksum:
            raise ValueError("Completed computation report fingerprint mismatch")
        return result


def differing_path(left, right):
    """Retain the first differing path and types without loading two trees."""
    with tempfile.TemporaryDirectory(prefix="simulation-report-diff-") as folder, closing(
        sqlite3.connect(str(Path(folder) / "fields.db"))
    ) as conn:
        tree = _DiskJSON(conn)
        return tree.difference(tree.store(left), tree.store(right)) or "$ (serialized values differ)"


def file_events(path, *, embedded=False):
    with Path(path).open("rb") as handle:
        if not embedded:
            yield from strict_json.basic_parse(handle)
            return
        # Only diagnostics take this path. Resolve repeated envelope keys using
        # the same last-value rule as the old JSON reader. Dots are literal keys.
        def report_events(*, occurrence):
            depth = 0
            count = 0
            selected = False
            for event, value in strict_json.basic_parse(handle):
                if depth == 1 and event == "map_key":
                    if value == "report":
                        count += 1
                        if occurrence is None:
                            yield count
                    selected = value == "report" and count == occurrence
                    continue
                if selected and (depth > 1 or event != "end_map"):
                    yield event, value
                if event in {"start_array", "start_map"}:
                    depth += 1
                elif event in {"end_array", "end_map"}:
                    depth -= 1
        last = max(report_events(occurrence=None), default=0)
        handle.seek(0)
        yield from report_events(occurrence=last)
