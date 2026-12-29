"""Disposable sidecar keeps selected reads keyed and rejects stale pointers."""
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading

import pytest

from reflection_engine.Reflection_engine_main import dataset_lookup as lookup
from reflection_engine.Reflection_engine_main import dataset_reporting as reports
from reflection_engine.Reflection_engine_main.dataset_measurement import open_measurement
from reflection_engine.tests.test_dataset_reporting import report_fixture


def _selection(record, report):
    scoped = reports.load_report_scope(report, report.agent_types[0]['agent_type_id'])
    index = reports.report_scope_view(report, scoped).index
    return index, index.observations[0]['observation_id']


def test_sidecar_evidence_matches_source_rows_and_is_prepared_eagerly(tmp_path):
    record, _ = report_fixture(tmp_path)
    report = reports.prepare_dataset_report(record)
    ref = lookup.ensure_evidence_lookup(record)
    assert ref.path.is_file()
    index, observation_id = _selection(record, report)
    with lookup.open_evidence_lookup(ref) as db, open_measurement(record.measurement) as reader:
        ordinals = lookup.evidence_ordinals(db, observation_id)
        actual = [reader.connection.execute(
            'SELECT payload FROM rows WHERE ordinal=?', (ordinal,)).fetchone()[0]
                  for ordinal in ordinals]
        expected = [row[0] for row in reader.connection.execute(
            "SELECT payload FROM rows WHERE kind='evidence_catalog_table' AND "
            "json_extract(payload,'$.answer_unit_id')=? ORDER BY ordinal", (observation_id,))]
    assert actual == expected
    selected = reports.hydrate_report_evidence(report, index, [observation_id])
    assert len(selected.evidence_by_observation[observation_id]) == len(expected)


def test_stale_pointer_fails_closed_then_rebuilds(tmp_path):
    record, _ = report_fixture(tmp_path)
    report = reports.prepare_dataset_report(record)
    ref = lookup.ensure_evidence_lookup(record)
    index, observation_id = _selection(record, report)
    with sqlite3.connect(ref.path) as db:
        ordinal = db.execute('SELECT ordinal FROM evidence_lookup WHERE observation_id=? LIMIT 1',
                             (observation_id,)).fetchone()[0]
        db.execute('UPDATE evidence_lookup SET ordinal=? WHERE observation_id=? AND ordinal=?',
                   (ordinal + 1000000, observation_id, ordinal))
    with pytest.raises(reports.ReportIntegrityError, match='lookup is unavailable or changed'):
        reports.hydrate_report_evidence(report, index, [observation_id])
    assert not ref.path.exists()
    rebuilt = lookup.ensure_evidence_lookup(record)
    assert rebuilt.path.is_file()
    assert reports.hydrate_report_evidence(report, index, [observation_id]).evidence_by_id


def test_parallel_lookup_requests_publish_one_complete_file(tmp_path, monkeypatch):
    record, _ = report_fixture(tmp_path)
    report = reports.prepare_dataset_report(record)
    ref = lookup.ensure_evidence_lookup(record)
    ref.path.unlink()
    original = lookup._build
    calls = []
    guard = threading.Lock()

    def counted(*args, **kwargs):
        with guard:
            calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(lookup, '_build', counted)
    with ThreadPoolExecutor(max_workers=2) as pool:
        refs = list(pool.map(lambda _: lookup.ensure_evidence_lookup(record), range(2)))
    assert len(calls) == 1
    assert refs[0].path == refs[1].path
    with lookup.open_evidence_lookup(refs[0]):
        pass


def test_tampered_measurement_keeps_source_identity_error(tmp_path):
    record, _ = report_fixture(tmp_path)
    report = reports.prepare_dataset_report(record)
    index, observation_id = _selection(record, report)
    with sqlite3.connect(record.measurement['dataset_path']) as db:
        db.execute("UPDATE rows SET payload=json_set(payload, '$.tampered', 1) "
                   "WHERE ordinal=(SELECT min(ordinal) FROM rows)")
    with pytest.raises(ValueError, match='Measurement dataset identity mismatch'):
        reports.hydrate_report_evidence(report, index, [observation_id])
