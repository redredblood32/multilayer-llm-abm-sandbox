"""String identity belongs to one chunked restore. All record containers are independent."""
import random

import numpy as np
import pytest

from simulation_engine.continuation.codecs import decode_value, encode_state
from simulation_engine.continuation.provider import StateIntegrityError
from simulation_engine.continuation.restore_reader import RestoreReader
from test_checkpoint_chunks import owned


@pytest.mark.parametrize("fmt", ["chunked_v1", "chunked_v2"])
def test_text_sharing_across_node_types_and_restores(tmp_path, fmt, monkeypatch):
    from simulation_engine.continuation import chunks

    # Force repeated references to be read even after their parser cache entry expires.
    monkeypatch.setattr(chunks, "CACHE_BYTES", 16 * 1024)
    text = "repeated field 🌊"
    long_text = ('🦉\0"\\\n' * 4000)
    rows = [{text: [long_text, text], "sequence": i} for i in (1, 2)]
    objects = np.empty(2, dtype=object)
    objects[:] = [{text: text}, {text: text}]
    rng = random.Random(12)
    rng.gauss(0, 1)
    payload = {
        "elements": [], "run_cursor": {"rows": rows},
        "reflection": {(1, text): [rows[0], rows[0]], text: objects},
        "tuple": (text, long_text), "set": {text}, "frozen": frozenset([text]),
        "numpy_text": np.array([text]), "rng": rng, "special": ["", "é", "e\u0301", -0.0],
    }
    with owned(tmp_path / "fixture.db", fmt) as store:
        store.save_snapshot("dp", kind="dp_barrier", state_payload=payload)
        oracle = store.snapshot("dp")["payload"]
        first, second = (store.restore_snapshot("dp")["payload"] for _ in range(2))
    assert encode_state(first) == encode_state(oracle) == encode_state(second)
    assert first["rng"].gauss(0, 1) == oracle["rng"].gauss(0, 1)
    for data in (first, second):
        key = data["tuple"][0]
        reflection = data["reflection"]
        tuple_key, str_key = reflection
        assert tuple_key[1] is str_key is key
        assert next(iter(data["set"])) is next(iter(data["frozen"])) is key
        for row in [*data["run_cursor"]["rows"], *reflection[tuple_key]]:
            assert next(iter(row)) is row[key][1] is key
            assert row[key][0] is data["tuple"][1]
        for row in reflection[key]:
            assert next(iter(row)) is row[key] is key
        reflection[key][0].clear()
        assert reflection[key][1]
        reflection[tuple_key][0][key].clear()
        assert reflection[tuple_key][1][key] and data["run_cursor"]["rows"][0][key]
    assert first["tuple"][0] is not second["tuple"][0]


def test_pool_release_on_integrity_stop(tmp_path, monkeypatch):
    pools = []

    def fail(self, digest, text_pool):
        text_pool["retained traceback"] = "retained traceback"
        pools.append(text_pool)
        raise StateIntegrityError("injected typed failure")

    with owned(tmp_path / "fixture.db") as store:
        store.save_snapshot("dp", kind="dp_barrier", state_payload={"run_cursor": {}})
        with monkeypatch.context() as patch:
            patch.setattr(RestoreReader, "typed", fail)
            with pytest.raises(StateIntegrityError, match="injected") as failure:
                store.restore_snapshot("dp")
        assert failure.traceback and pools == [{}]
        assert store.restore_snapshot("dp")["payload"] == {"run_cursor": {}}


def test_inline_key_identity_order_and_conversion_only_text():
    class Text(str):
        pass

    pool = {}
    text = "inline name with spaces"
    twin = text.encode().decode()
    inline = decode_value({text: [twin, Text(text)]}, pool)
    key = next(iter(inline))
    assert key is inline[key][0] and type(inline[key][1]) is Text
    typed = decode_value({"__t": "dict", "k": [True, 1, twin], "v": [1, 2, 3]}, pool)
    assert list(typed.items()) == [(True, 2), (text, 3)]
    assert list(typed)[-1] is key
    array = decode_value({"__t": "ndarray", "s": [1], "d": "U64", "v": ["temporary array value"]}, pool)
    assert array.tolist() == ["temporary array value"] and list(pool) == [text]


@pytest.mark.parametrize("fmt", ["chunked_v1", "chunked_v2"])
def test_untagged_field_and_inline_items_share_one_string(tmp_path, fmt):
    # Historical graphs can use an inline value sequence for either side of a tagged map.
    from test_t021_backup_integrity import install, put

    label = "historical field name"
    with owned(tmp_path / "fixture.db", fmt) as store:
        store.save_snapshot("point", kind="work_unit", state_payload={"run_cursor": {}})
        encoded_map = {"__t": "dict", "k": [label], "v": [label]}
        refs = [put(store, "value", value) for value in encoded_map.values()]
        mapping = put(store, "object", {"keys": list(encoded_map), "refs": refs})
        obj = put(store, "object", {"keys": [label, "run_cursor"],
                                    "refs": [mapping, put(store, "value", {})]})
        install(store, obj, {label: encoded_map, "run_cursor": {}})
        out = store.restore_snapshot("point")["payload"]
        assert out == store.snapshot("point")["payload"]
        key = next(iter(out))
        assert key is next(iter(out[key])) is out[key][key]


@pytest.mark.parametrize("fmt", ["chunked_v1", "chunked_v2"])
def test_installed_report_and_reflection_share_text(tmp_path, fmt):
    """Continue keeps one string per text in the live state, after every install step.

    Decoding once is not enough: an importer that JSON-copies its section would
    silently restore the duplicates. Memory and Generator still copy, so they are
    deliberately not asserted here.
    """
    from pathlib import Path
    from types import SimpleNamespace

    from simulation_engine.continuation import controller as control
    from simulation_engine.continuation.store import ContinuationStore
    from simulation_engine.llm.prepared_transport import StaticPreparedTransport
    from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
    from test_continuation_execution import _plan, base

    class ReachedNextBarrier(BaseException):
        pass

    def label(n):
        return f"shared text {n}, 'quoted' ’ with spaces"  # A new object on every call.

    def row(n):
        # Unsorted keys, a nested field name that is also a value, and non-text leaves.
        return {"z text": label(n), "a list": [label(n), 0.5, n, None, True], "nested": {label(n): label(n)}}

    def event(n):
        return {"capture_sequence": n, "envelope_status": "accepted", "accepted_envelope_index": n - 1,
                "tool_calls": [row(n)], "harness_steps": [row(n)], "note": row(n)}

    def accepted(n):
        return {"capture_sequence": n, "tool_rows": [row(n)], "harness_rows": [row(n)], "envelope": row(n)}

    def open_run(name):
        plan = _plan()
        plan["run_config"].update(checkpoint_format=fmt, reflection_ingestion={"enabled": True,
                                                                              "write_incremental": False})
        store = ContinuationStore(tmp_path / "store.db", checkpoint_format=fmt)
        store.initialize_lineage("lineage", "continuation-test")
        store.begin_owner_session({"session_id": name})
        store.bind_epoch(store.epoch())
        controller = control.ContinuationController(
            store, lineage_id="lineage", engine_root=Path(control.__file__).resolve().parents[1],
            backup_per_barrier=False)
        engine = processor(plan, llm=base(StaticPreparedTransport()), continuation=controller,
                           artifact_repo_root=tmp_path / name)
        return SimpleNamespace(store=store, controller=controller, engine=engine)

    first = open_run("first")
    with first.store:
        first.controller.verify_support(first.engine)
        first.engine.initialize()
        collector = first.engine.reflection_collector
        collector._capture_events = [event(n) for n in (1, 2)]
        collector._accepted = [accepted(n) for n in (1, 2)]
        # The repeated record is one stored node and must restore as two containers.
        collector._docking_rows = [row(n) for n in (1, 2, 1)]
        first.controller.commit_dp_barrier(1, first.engine, {1: {"fixture_rows": [row(n) for n in (1, 2, 1)]}})
        saved = first.store.snapshot("dp_barrier:1")["payload"]
        first.store.end_owner_session("first", reason="fixture")

    resumed = open_run("resumed")
    reports = []

    def stop_at_next_barrier(dp, engine, report):
        reports.append(report)
        raise ReachedNextBarrier()

    with resumed.store:
        resumed.engine._run_decision_point = lambda dp: {}
        resumed.controller.commit_dp_barrier = stop_at_next_barrier
        with pytest.raises(ReachedNextBarrier):
            resumed.engine.run()
    (report,) = reports
    collector = resumed.engine.reflection_collector
    sections = {
        "report": report[1]["fixture_rows"],
        "capture_events": collector._capture_events,
        "accepted": collector._accepted,
        "docking_rows": collector._docking_rows,
    }
    assert sections["report"] == saved["run_cursor"]["decision_points_report"]["1"]["fixture_rows"]
    for name in ("capture_events", "accepted", "docking_rows"):
        assert sections[name] == saved["reflection"][name], name

    def texts(value):
        if type(value) is str:
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from texts(item)
        elif isinstance(value, list):
            for item in value:
                yield from texts(item)

    # Each section must hold the same objects, for field names as well as values.
    kept = {}
    for name, section in sections.items():
        found = [text for text in texts(section) if " " in text]
        assert {label(1), label(2), "z text", "a list"} <= set(found), name
        for text in found:
            assert kept.setdefault(text, text) is text, (name, text)

    # Containers stay independent, apart from the existing accepted/event trace-row alias.
    events, rows = sections["capture_events"], sections["accepted"]
    assert events[0]["tool_calls"] is rows[0]["tool_rows"]
    assert events[0]["harness_steps"] is rows[0]["harness_rows"]
    events[0]["note"]["a list"].clear()
    rows[0]["envelope"]["nested"].clear()
    sections["docking_rows"][0]["a list"].clear()
    sections["report"][0]["nested"].clear()
    assert sections["docking_rows"][2] == sections["report"][2] == row(1) and rows[0]["tool_rows"] == [row(1)]
    assert rows[0]["envelope"]["a list"] and events[0]["note"]["nested"]
