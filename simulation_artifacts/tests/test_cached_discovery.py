"""Opt-in display summaries never replace strict artifact validation."""
from copy import deepcopy
from dataclasses import fields
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from simulation_artifacts import ArtifactIntegrityError, ArtifactRepository
from simulation_artifacts import repository as module
from simulation_artifacts.tests.test_repository import _project_repository, _save, _snapshot


def test_initial_listing_matches_strict_and_warm_listing_reads_no_payloads(tmp_path):
    repo, project = _project_repository(tmp_path)
    for i in range(3):
        _save(repo, project, _snapshot(), name=f'Checkpoint {i}')
    expected = repo.discover(project)
    cache = {}
    assert repo.discover_cached(project, cache=cache) == expected
    with patch.object(repo, '_read_payload', side_effect=AssertionError('payload read')), \
            patch.object(module, 'validate_artifact_payload', side_effect=AssertionError('validation')):
        assert repo.discover_cached(project, cache=cache) == expected
    assert set(cache) == {'identity', 'entries'}
    for entry in cache['entries'].values():
        assert set(entry) == {'signature', 'result'}
        assert not {'topology', 'abm', 'payload', 'snapshot'} & {f.name for f in fields(entry['result'])}


def test_only_new_changed_files_are_read_and_names_are_fresh(tmp_path):
    repo, project = _project_repository(tmp_path)
    first = _save(repo, project, _snapshot(), name='First')
    cache = {}
    repo.discover_cached(project, cache=cache)
    repo.rename_artifact(first.artifact_id, 'Renamed')
    with patch.object(repo, '_read_payload', wraps=repo._read_payload) as reads:
        assert repo.discover_cached(project, cache=cache).records[0].name == 'Renamed'
        assert reads.call_count == 0
        second = _save(repo, project, _snapshot(), name='Second')
        result = repo.discover_cached(project, cache=cache)
        assert len(result.records) == 2 and reads.call_count == 1
        os.utime(first.path, ns=(first.path.stat().st_atime_ns, first.path.stat().st_mtime_ns + 10**9))
        repo.discover_cached(project, cache=cache)
        assert reads.call_count == 2
        repo.delete_artifact(second.artifact_id)
        repo.discover_cached(project, cache=cache)
        assert reads.call_count == 2
    assert set(cache['entries']) == {first.artifact_id}


def test_changed_corruption_and_missing_files_are_isolated_and_repaired(tmp_path):
    repo, project = _project_repository(tmp_path)
    first = _save(repo, project, _snapshot(), name='Good')
    broken = _save(repo, project, _snapshot(), name='Broken')
    original = broken.path.read_bytes()
    cache = {}
    repo.discover_cached(project, cache=cache)
    broken.path.write_text('{invalid')
    assert repo.discover_cached(project, cache=cache) == repo.discover(project)
    with patch.object(repo, '_read_payload', side_effect=AssertionError('unchanged broken file')):
        result = repo.discover_cached(project, cache=cache)
        assert [r.artifact_id for r in result.records] == [first.artifact_id]
        assert len(result.issues) == 1
    broken.path.unlink()
    assert repo.discover_cached(project, cache=cache) == repo.discover(project)
    assert broken.artifact_id not in cache['entries']
    broken.path.write_bytes(original)
    assert len(repo.discover_cached(project, cache=cache).records) == 2


def test_transient_os_read_failures_are_not_cached(tmp_path):
    repo, project = _project_repository(tmp_path)
    record = _save(repo, project, _snapshot())
    cache = {}
    # Exercise the production wrapper, including its OSError cause.
    original_read = Path.read_text
    def fail_artifact(path, *a, **k):
        if path == record.path:
            raise OSError('temporary hydration failure')
        return original_read(path, *a, **k)
    with patch.object(Path, 'read_text', fail_artifact):
        result = repo.discover_cached(project, cache=cache)
    assert len(result.issues) == 1 and not cache['entries']
    assert len(repo.discover_cached(project, cache=cache).records) == 1


def test_unstable_reads_are_not_cached(tmp_path):
    repo, project = _project_repository(tmp_path)
    record = _save(repo, project, _snapshot())
    read = repo._read_payload
    def change_after_read(path):
        payload = read(path)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        return payload
    cache = {}
    with patch.object(repo, '_read_payload', change_after_read):
        result = repo.discover_cached(project, cache=cache)
    assert not result.records and len(result.issues) == 1
    assert 'changed' in result.issues[0].reason.lower() and not cache['entries']
    assert len(repo.discover_cached(project, cache=cache).records) == 1


def test_force_refresh_and_strict_load_ignore_a_signature_cache_hit(tmp_path):
    repo, project = _project_repository(tmp_path)
    record = _save(repo, project, _snapshot())
    cache = {}
    # Deliberately simulate a filesystem fingerprint collision.
    with patch.object(repo, '_summary_file_signature', return_value=('unchanged',)):
        repo.discover_cached(project, cache=cache)
        payload = json.loads(record.path.read_text())
        payload['topology']['network_locked'] = not payload['topology']['network_locked']
        record.path.write_text(json.dumps(payload))
        assert len(repo.discover_cached(project, cache=cache).records) == 1
        with pytest.raises(ArtifactIntegrityError):
            repo.load(record.artifact_id)
        assert not repo.discover_cached(project, cache=cache, force_refresh=True).records
    assert repo.discover(project).issues


def test_project_and_repository_switches_discard_previous_summaries(tmp_path):
    repo, project = _project_repository(tmp_path/'one')
    first = _save(repo, project, _snapshot())
    other = repo.create_project('Other')
    second = _save(repo, other.project_id, _snapshot())
    cache = {}
    repo.discover_cached(project, cache=cache)
    repo.discover_cached(other.project_id, cache=cache)
    assert set(cache['entries']) == {second.artifact_id}
    assert first.artifact_id not in cache['entries']
    next_repo, next_project = _project_repository(tmp_path/'two')
    third = _save(next_repo, next_project, _snapshot())
    next_repo.discover_cached(next_project, cache=cache)
    assert set(cache['entries']) == {third.artifact_id}


def test_symlink_and_atomic_replacement_cannot_reuse_old_summary(tmp_path):
    repo, project = _project_repository(tmp_path/'repo')
    record = _save(repo, project, _snapshot())
    cache = {}
    repo.discover_cached(project, cache=cache)
    content = record.path.read_bytes()
    replacement = record.path.with_suffix('.replacement')
    replacement.write_bytes(content)
    os.replace(replacement, record.path)
    with patch.object(repo, '_read_payload', wraps=repo._read_payload) as reads:
        assert len(repo.discover_cached(project, cache=cache).records) == 1
        assert reads.call_count == 1
    outside = tmp_path/'outside.json'
    outside.write_bytes(content)
    record.path.unlink()
    record.path.symlink_to(outside)
    result = repo.discover_cached(project, cache=cache)
    assert not result.records and 'Symbolic-link' in result.issues[0].reason
    assert not cache['entries']
