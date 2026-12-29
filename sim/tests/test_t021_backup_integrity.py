"""Differential backup integrity fixtures. All writes and fault injection target disposable stores."""
import numpy as np
import pytest

from simulation_engine.continuation.chunks import MAX_NODE_BYTES, Reader, node_hash
from simulation_engine.continuation.codecs import CODEC_SCHEMA_VERSION, canonical_json_bytes, digest_value, encode_value
from simulation_engine.continuation.provider import StateIntegrityError
from simulation_engine.continuation.store import ContinuationStore
from test_embedding_artifacts import accept, descriptor, reference_registry, registry_payload


@pytest.fixture(params=["chunked_v1", "chunked_v2"])
def store(tmp_path, request):
    with ContinuationStore(tmp_path / "continuation.db", checkpoint_format=request.param) as db:
        db.initialize_lineage("test-lineage", "test-run")
        db.begin_owner_session({"session_id": "test-owner"})
        db.bind_epoch(db.epoch())
        db.save_snapshot("point", kind="dp_barrier", state_payload={"run_cursor": {}})
        yield db


def put(db, kind, body):
    data = body if isinstance(body, bytes) else canonical_json_bytes(body)
    digest = node_hash(kind, data)
    db._conn.execute("INSERT OR IGNORE INTO checkpoint_nodes VALUES (?,?,?,?)",
                     (digest, kind, data, len(data)))
    return digest


def page(db, *children, level=0):
    return put(db, "refs", {"level": level, "refs": list(children)})


def sequence(db, tree, count, kind="array"):
    return put(db, kind, {"tree": tree, "count": count})


def install(db, child, expected, *, fmt=None, digest=None):
    key = "logical_state_digest" if db.checkpoint_format == "chunked_v1" else "descriptor_state_digest"
    root = put(db, "root", {"format": fmt or db.checkpoint_format, "codec": CODEC_SCHEMA_VERSION,
                            "value": child, key: digest if digest is not None else digest_value(expected)})
    db._conn.execute("UPDATE snapshots SET root_hash=?,state_sha256=? WHERE snapshot_id='point'", (root, root))


def backup(db):
    return db.create_verified_backup(db.path.parent / "backups")


@pytest.mark.parametrize(("damage", "message"), [
    ("oversize", "node checksum"), ("missing", "Missing checkpoint"), ("length", "node checksum"),
    ("root_row", "root metadata"), ("format", "Unsupported checkpoint graph format"),
    ("checksum", "logical-state checksum"), ("count", "Truncated checkpoint sequence"),
    ("level", "reference page level"), ("page_size", "reference page"),
    ("key_order", "key order"), ("key_count", "object fields"),
    ("escape", "node JSON"), ("child_kind", "kind mismatch"), ("depth", "over-deep"),
])
def test_reject_graph(store, damage, message):
    item = put(store, "value", 7)
    child = item
    if damage == "oversize":
        child = put(store, "value", b" " * MAX_NODE_BYTES + b"7")
    elif damage == "missing":
        child = "0" * 64
    elif damage == "length":
        store._conn.execute("UPDATE checkpoint_nodes SET byte_count=0 WHERE hash=?", (child,))
    elif damage == "count":
        child = sequence(store, page(store, item), 2)
    elif damage == "level":
        child = sequence(store, page(store, page(store, item), level=2), 1)
    elif damage == "page_size":
        child = sequence(store, page(store, *([item] * 17)), 17)
    elif damage in {"key_order", "key_count"}:
        keys = ["z", "a"] if damage == "key_order" else ["a"]
        child = put(store, "object", {"keys": keys, "refs": [item, item]})
    elif damage == "escape":
        child = sequence(store, page(store, put(store, "fragment", b"\\"),
                                     put(store, "fragment", b"q")), 2, "string")
    elif damage == "child_kind":
        # The item first passes on a value edge, then reappears as a string fragment.
        string = sequence(store, page(store, item), 1, "string")
        child = put(store, "object", {"keys": ["a", "b"], "refs": [item, string]})
    elif damage == "depth":
        for _ in range(202):
            child = put(store, "object", {"keys": ["x"], "refs": [child]})
    install(store, child, 7, fmt="future" if damage == "format" else None,
            digest="0" * 64 if damage == "checksum" else None)
    if damage == "root_row":
        store._conn.execute("UPDATE snapshots SET state_sha256=?", ("0" * 64,))
    with pytest.raises(StateIntegrityError, match=message):
        backup(store)
    assert list((store.path.parent / "backups").iterdir()) == []
    assert store.backup_records() == []
    with pytest.raises(StateIntegrityError, match=message):
        store.restore_snapshot("point")


@pytest.mark.parametrize("kind", ["root", "object", "string", "fragment", "array", "refs", "value"])
def test_each_kind_rejects_byte_flip(store, kind):
    value = put(store, "value", "ok")
    fragment = put(store, "fragment", b"text")
    string = sequence(store, page(store, fragment), 1, "string")
    array = sequence(store, page(store, value, string), 2)
    obj = put(store, "object", {"keys": ["a"], "refs": [array]})
    install(store, obj, {"a": ["ok", "text"]})
    assert backup(store).is_file()
    # Mutate one byte in every row of the specified kind, including the reachable row.
    for digest, data in store._conn.execute(
        "SELECT hash,canonical_payload FROM checkpoint_nodes WHERE kind=?", (kind,)
    ).fetchall():
        store._conn.execute("UPDATE checkpoint_nodes SET canonical_payload=? WHERE hash=?",
                            (bytes([data[0] ^ 1]) + data[1:], digest))
    with pytest.raises(StateIntegrityError, match="node checksum"):
        backup(store)


def test_valid_fragment_boundaries_and_repeated_subtree(store):
    # The JSON newline escape and a multi-byte UTF-8 codepoint both span fragments.
    pieces = (b"rain\\", b"n\xf0", b"\x9f\x8c\xa7")
    string = sequence(store, page(store, *(put(store, "fragment", part) for part in pieces)),
                      len(pieces), "string")
    array = sequence(store, page(store, string, string), 2)
    obj = put(store, "object", {"keys": ["history", "run_cursor"],
                                "refs": [array, put(store, "value", {})]})
    expected = {"history": ["rain\n🌧"] * 2, "run_cursor": {}}
    install(store, obj, expected)
    with ContinuationStore(backup(store), create=False) as cold:
        assert cold.snapshot("point")["payload"] == cold.restore_snapshot("point")["payload"] == expected


@pytest.mark.parametrize(("key", "bad", "message"), [
    ("lineage_id", "foreign", "lineage identity"), ("commit_sequence", "-1", "high-watermark"),
])
def test_wrong_copy_identity(store, monkeypatch, key, bad, message):
    original = store._conn.backup

    def altered_copy(target):
        original(target)
        with target:
            target.execute("UPDATE meta SET value=? WHERE key=?", (bad, key))

    monkeypatch.setattr(store._conn, "backup", altered_copy)
    with pytest.raises(StateIntegrityError, match=message):
        backup(store)


def test_cycle_guard_with_stub_reader(store, monkeypatch):
    leaf = put(store, "value", 1)
    obj = put(store, "object", {"keys": ["x"], "refs": [leaf]})
    install(store, obj, {"x": 1})
    original = Reader.parsed

    def cycle(reader, digest, expected=None):
        if digest == obj:
            return {"keys": ["x"], "refs": [obj]}
        return original(reader, digest, expected)

    monkeypatch.setattr(Reader, "parsed", cycle)
    with pytest.raises(StateIntegrityError, match="Cyclic"):
        backup(store)


def test_backup_and_continue_typed_decode_boundary(store):
    encoded = {"__t": "ndarray", "d": "not-a-real-dtype", "s": [1], "v": [7]}
    obj = {"run_cursor": {}, "typed": encoded}
    install(store, put(store, "value", obj), obj)
    with pytest.raises(StateIntegrityError, match="not-a-real-dtype"):
        store.snapshot("point")
    with pytest.raises(StateIntegrityError, match="not-a-real-dtype"):
        store.restore_snapshot("point")
    assert backup(store).is_file()


@pytest.mark.parametrize(("damage", "message"), [
    ("extra_owner", "ownership mismatch"), ("missing_owner", "ownership mismatch"),
    ("manifest", "missing manifest"), ("stage_only_chunk", "chunk extent mismatch"),
    ("descriptor", "manifest/descriptor mismatch"), ("conflict", "conflicting descriptors"),
    ("registry", "invalid retrieval registry"),
])
def test_reject_embedding_copy(tmp_path, damage, message):
    with ContinuationStore(tmp_path / "continuation.db", checkpoint_format="chunked_v2") as store:
        store.initialize_lineage("test-lineage", "test-run")
        store.begin_owner_session({"session_id": "owner"})
        store.bind_epoch(store.epoch())
        for i, name in enumerate(("shared", "stage_only")):
            accept(store, np.full((2, 4), i, dtype=np.float32), name)
        shared = descriptor(store, "shared")
        other = descriptor(store, "stage_only")
        payload = registry_payload(reference_registry(shared))
        store.save_snapshot("point", kind="dp_barrier", state_payload=payload)
        if damage == "extra_owner":
            store._conn.execute("INSERT INTO snapshot_embedding_refs VALUES (?,?)", ("point", other["artifact_id"]))
        elif damage == "missing_owner":
            store._conn.execute("DELETE FROM snapshot_embedding_refs")
        elif damage == "manifest":
            store._conn.execute("PRAGMA foreign_keys=OFF")
            store._conn.execute("DELETE FROM embedding_artifacts WHERE artifact_id=?", (shared["artifact_id"],))
        elif damage == "stage_only_chunk":
            store._conn.execute("DELETE FROM embedding_artifact_chunks WHERE artifact_id=?", (other["artifact_id"],))
        else:
            # Valid logical digest and valid node hashes isolate registry semantics.
            if damage == "registry":
                payload["elements"][0]["retrieval_registry"]["indexes"] = {}
            else:
                changed = {**shared, "shape": [4, 2]}
                element = {"retrieval_registry": reference_registry(changed)}
                if damage == "conflict":
                    payload["elements"].append(element)
                else:
                    payload["elements"] = [element]
            encoded = encode_value(payload)
            install(store, put(store, "value", encoded), encoded)
        with pytest.raises(StateIntegrityError, match=message):
            backup(store)


def test_fragment_canonical_equivalence():
    from simulation_engine.continuation.backup_verify import string_parts
    # Include noncanonical spellings, adjacent surrogate pairs, UTF-8, and escapes
    # split at every possible byte offset. Compare with the existing JSON codec.
    import json
    raw = br'rain\/\u0061\uD83C\uDF27\t\n\"\\' + "🌧".encode()
    expected = canonical_json_bytes(json.loads(b'"' + raw + b'"'))[1:-2]
    for width in range(1, len(raw) + 1):
        parts = (raw[i:i + width] for i in range(0, len(raw), width))
        assert b"".join(string_parts(parts)) == expected


def test_large_tagged_mapping_with_tuple_elements(tmp_path):
    with ContinuationStore(tmp_path / "store.db", checkpoint_format="chunked_v2") as db:
        db.initialize_lineage("t021", "run")
        db.begin_owner_session({"session_id": "owner"})
        db.bind_epoch(db.epoch())
        accept(db, np.ones((4, 2), dtype=np.float32))
        ref = descriptor(db)
        element = {f"key-{i}": {"embeddings_ref": "ordinary data"} for i in range(256)}
        element["retrieval_registry"] = reference_registry(ref)
        db.save_snapshot("point", kind="dp_barrier",
                         state_payload={"elements": (element,), "run_cursor": {}})
        assert backup(db).is_file()


def test_reachable_nodes_hashed_once_per_physical_copy(store, monkeypatch):
    from collections import Counter
    import json
    from simulation_engine.continuation import chunks

    for i in range(4):
        store.save_snapshot(f"shared-{i}", kind="dp_barrier" if i % 2 else "work_unit",
                            state_payload={"history": ["shared" * 20000] * 2, "run_cursor": {"i": i}})
    frontier = [r[0] for r in store._conn.execute("SELECT root_hash FROM snapshots")]
    reachable = set()
    while frontier:
        digest = frontier.pop()
        if digest in reachable:
            continue
        reachable.add(digest)
        kind, raw = store._conn.execute(
            "SELECT kind,canonical_payload FROM checkpoint_nodes WHERE hash=?", (digest,)).fetchone()
        if kind == "root":
            frontier.append(json.loads(raw)["value"])
        elif kind in {"refs", "object"}:
            frontier.extend(json.loads(raw)["refs"])
        elif kind in {"array", "string"} and json.loads(raw)["tree"]:
            frontier.append(json.loads(raw)["tree"])
    calls = Counter()
    def counted(kind, data):
        digest = node_hash(kind, data)
        calls[digest] += 1
        return digest
    monkeypatch.setattr(chunks, "node_hash", counted)
    for _ in range(2):
        calls.clear()
        assert backup(store).is_file()
        assert calls == dict.fromkeys(reachable, 1)


def test_registration_uses_verified_copy_sequence(store, monkeypatch):
    sync = store._sync_directory
    def concurrent_control_write(directory):
        sync(directory)
        store.record_control("after_copy", {})
    monkeypatch.setattr(store, "_sync_directory", concurrent_control_write)
    path = backup(store)
    with ContinuationStore(path, create=False) as copy:
        assert store.backup_records()[0]["commit_sequence"] == copy.commit_sequence()
        assert copy.commit_sequence() < store.commit_sequence()
