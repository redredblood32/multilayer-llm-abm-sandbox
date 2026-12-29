"""Disposable publication metadata survives reader-module reloads safely."""
import importlib.util
import sys
from unittest.mock import patch

import pytest

from simulation_engine.shared import pre_simulation_project_reader as reader
from tests.test_pre_simulation_project_reader import _make_project

LISTINGS = (
    ('discover_network_publications_cached', '_inspect_publication_candidate'),
    ('list_network_publication_metadata', '_inspect_publication_metadata_candidate'),
)


@pytest.mark.parametrize('listing,inspector', LISTINGS)
def test_old_module_cache_reinspects_publications_and_genuine_issues(tmp_path, monkeypatch, listing, inspector):
    _make_project(tmp_path, 1)
    _make_project(tmp_path, 2, with_publication=False)
    cache = {}
    getattr(reader, listing)(tmp_path, cache=cache)
    old_results = [entry['result'] for entry in cache['entries'].values()]
    name = 'isolated_publication_reader_reload'
    spec = importlib.util.spec_from_file_location(name, reader.__file__)
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, fresh)
    spec.loader.exec_module(fresh)
    assert not isinstance(old_results[0], fresh.NetworkPublication)
    with patch.object(fresh, inspector, wraps=getattr(fresh, inspector)) as inspect:
        result = getattr(fresh, listing)(tmp_path, cache=cache)
        assert inspect.call_count == 2
        assert [p.project_id for p in result.publications] == ['1']
        assert [i.project_id for i in result.issues] == ['2']
        assert all(isinstance(i, fresh.ProjectPublicationIssue) for i in result.issues)
        assert all(i.project_label for i in result.issues)
        again = getattr(fresh, listing)(tmp_path, cache=cache)
        assert again == result and inspect.call_count == 2
        getattr(fresh, listing)(tmp_path, cache=cache, force_refresh=True)
        assert inspect.call_count == 4


@pytest.mark.parametrize('listing,inspector', LISTINGS)
@pytest.mark.parametrize('bad', [None, [], {}, {'dependencies': []},
    {'dependencies': {('bad',): ()}, 'result': object()},
    {'dependencies': {('bad\x00', '/'): ('missing', '')}}])
def test_malformed_entry_reinspects_only_that_project(tmp_path, listing, inspector, bad):
    for i in (1, 2, 3):
        _make_project(tmp_path, i, with_publication=i != 3)
    cache = {}
    getattr(reader, listing)(tmp_path, cache=cache)
    surviving = {i: cache['entries'][f'project_{i}'] for i in (2, 3)}
    if isinstance(bad, dict):
        bad = dict(bad)
        bad.setdefault('result', cache['entries']['project_1']['result'])
    cache['entries']['project_1'] = bad
    with patch.object(reader, inspector, wraps=getattr(reader, inspector)) as inspect:
        result = getattr(reader, listing)(tmp_path, cache=cache)
    assert inspect.call_count == 1
    assert [p.project_id for p in result.publications] == ['1', '2']
    assert [i.project_id for i in result.issues] == ['3']
    assert all(cache['entries'][f'project_{i}'] is entry for i, entry in surviving.items())


@pytest.mark.parametrize('listing,inspector', LISTINGS)
@pytest.mark.parametrize('entries', [None, [], 'bad'])
def test_malformed_entries_container_is_discarded(tmp_path, listing, inspector, entries):
    _make_project(tmp_path, 1)
    cache = {}
    getattr(reader, listing)(tmp_path, cache=cache)
    cache['entries'] = entries
    result = getattr(reader, listing)(tmp_path, cache=cache)
    assert [p.project_id for p in result.publications] == ['1']


@pytest.mark.parametrize('listing,inspector', LISTINGS)
def test_unexpected_fresh_result_becomes_a_logged_typed_issue(tmp_path, monkeypatch, caplog, listing, inspector):
    _make_project(tmp_path, 1)
    monkeypatch.setattr(reader, inspector, lambda *_: object())
    result = getattr(reader, listing)(tmp_path, cache={})
    assert not result.publications
    assert len(result.issues) == 1
    assert isinstance(result.issues[0], reader.ProjectPublicationIssue)
    assert result.issues[0].project_label == 'Project 1'
    assert 'Unexpected publication discovery result' in caplog.text
