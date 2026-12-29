"""Verified file identities save repeat hashing without weakening cold checks."""
import os
import sqlite3
from pathlib import Path

import pytest

from reflection_engine.Reflection_engine_main import dataset_measurement as measurements
from reflection_engine.Reflection_engine_main import dataset_reporting as reports
from reflection_engine.tests.test_dataset_reporting import report_fixture


def _touch(path):
    path = Path(path)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


def test_measurement_cache_hit_and_changed_identity(tmp_path, monkeypatch):
    record, _ = report_fixture(tmp_path)
    measurements.clear_verified_measurements()
    digest = measurements._content_digest
    calls = []

    def counted(*args):
        calls.append(None)
        return digest(*args)

    monkeypatch.setattr(measurements, '_content_digest', counted)
    for _ in range(2):
        with measurements.open_measurement(record.measurement):
            pass
    assert len(calls) == 1
    path = Path(record.measurement['dataset_path'])
    _touch(path)
    with measurements.open_measurement(record.measurement):
        pass
    assert len(calls) == 2


def test_measurement_cache_keeps_expected_hash_and_rejects_tampering(tmp_path):
    record, _ = report_fixture(tmp_path)
    measurements.clear_verified_measurements()
    with measurements.open_measurement(record.measurement):
        pass
    other = {**record.measurement, 'measurement_sha256': 'wrong'}
    with pytest.raises(ValueError, match='identity mismatch'):
        with measurements.open_measurement(other):
            pass
    path = Path(record.measurement['dataset_path'])
    with sqlite3.connect(path) as db:
        db.execute("UPDATE rows SET payload=json_set(payload, '$.tampered', 1) WHERE ordinal=(SELECT min(ordinal) FROM rows)")
    _touch(path)
    with pytest.raises(ValueError, match='identity mismatch'):
        with measurements.open_measurement(record.measurement):
            pass


def test_measurement_wal_and_mid_hash_change_are_not_cached(tmp_path, monkeypatch):
    record, _ = report_fixture(tmp_path)
    path = Path(record.measurement['dataset_path'])
    measurements.clear_verified_measurements()
    digest = measurements._content_digest
    calls = []

    def changed_during_hash(*args):
        calls.append(None)
        result = digest(*args)
        if len(calls) == 1:
            _touch(path)
        return result

    monkeypatch.setattr(measurements, '_content_digest', changed_during_hash)
    for _ in range(2):
        with measurements.open_measurement(record.measurement):
            pass
    assert len(calls) == 2
    wal = path.with_name(path.name + '-wal')
    wal.write_bytes(b'')
    with measurements.open_measurement(record.measurement):
        pass
    assert len(calls) == 3
    wal.unlink()


def test_report_cache_hit_changed_identity_and_tampering(tmp_path, monkeypatch):
    record, _ = report_fixture(tmp_path)
    report = reports.prepare_dataset_report(record)
    reports.clear_verified_reports()
    digest = reports._file_sha256
    calls = []

    def counted(path):
        calls.append(None)
        return digest(path)

    monkeypatch.setattr(reports, '_file_sha256', counted)
    reports.reopen_dataset_report(record)
    reports.reopen_dataset_report(record)
    assert len(calls) == 1
    _touch(report.database_path)
    reports.reopen_dataset_report(record)
    assert len(calls) == 2
    with sqlite3.connect(report.database_path) as db:
        db.execute("UPDATE report_rows SET payload='{}' WHERE rowid=(SELECT min(rowid) FROM report_rows)")
    with pytest.raises(reports.ReportIntegrityError, match='content hash'):
        reports.reopen_dataset_report(record)
    assert len(calls) == 3


def test_scoped_view_reuses_validated_objects_with_legacy_parity(tmp_path, monkeypatch):
    from reflection_engine.Reflection_engine_UI.components import measurement_view

    record, _ = report_fixture(tmp_path)
    report = reports.prepare_dataset_report(record)
    scoped = reports.load_report_scope(report, report.agent_types[0]['agent_type_id'])
    legacy = measurement_view.ActiveReflectionView.build(scoped.result, scoped.measurement)
    monkeypatch.setattr(measurement_view, 'validate_reflection_measurement',
                        lambda *_: pytest.fail('already validated scope was checked again'))
    view = reports.report_scope_view(report, scoped)
    assert view.measurement is scoped.measurement
    assert view.result is scoped.result
    assert view.index.observations_by_selection == legacy.index.observations_by_selection
    assert view.index.tables == legacy.index.tables
    assert view.result == legacy.result


@pytest.mark.parametrize("edit", ["scope='wrong'", "ordinal=-ordinal"])
def test_new_measurement_binds_row_location(tmp_path, edit):
    record, _ = report_fixture(tmp_path)
    with measurements.open_measurement(record.measurement) as reader:
        assert reader.metadata["digest_version"] == 2
    with sqlite3.connect(record.measurement["dataset_path"]) as db:
        db.execute(f"UPDATE rows SET {edit} WHERE ordinal=(SELECT min(ordinal) FROM rows WHERE kind='observations')")
    measurements.clear_verified_measurements()
    with pytest.raises(ValueError, match="identity mismatch"):
        with measurements.open_measurement(record.measurement):
            pass
