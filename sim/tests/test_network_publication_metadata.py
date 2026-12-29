"""Metadata-only publication browse and selected-generation strict loading."""
import gzip
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

from simulation_engine.shared import pre_simulation_project_reader as reader
from tests.test_pre_simulation_project_reader import (
    _make_project, _republish, _write_json, _add_text_artifact,
    _compress_publication_artifacts,
)


def _builder(project):
    return project / f"network_builder_{project.name.split('_')[1]}"


def _no_output_io(monkeypatch):
    originals = {"stat": os.stat, "resolve": Path.resolve, "open": Path.open, "gzip": gzip.open}
    def allowed(path):
        assert "output" not in Path(path).parts, f"discovery accessed referenced output: {path}"
    def stat(path, *args, **kwargs):
        allowed(path)
        return originals["stat"](path, *args, **kwargs)
    def resolve(path, *args, **kwargs):
        allowed(path)
        return originals["resolve"](path, *args, **kwargs)
    def opened(path, *args, **kwargs):
        allowed(path)
        return originals["open"](path, *args, **kwargs)
    def uncompressed(path, *args, **kwargs):
        allowed(path)
        return originals["gzip"](path, *args, **kwargs)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(gzip, "open", uncompressed)
    monkeypatch.setattr(reader, "_sha256_path", lambda *_a: pytest.fail("discovery hashed an output file"))


def test_cold_warm_forced_listing_never_accesses_json_gzip_or_nonjson_outputs(tmp_path, monkeypatch):
    for project_id in (10, 2):
        project, publication = _make_project(tmp_path, project_id)
        _add_text_artifact(project, publication, b"report")
        _compress_publication_artifacts(project, publication, use_compressed_references=True)
    _no_output_io(monkeypatch)
    cache = {}
    with patch.object(reader, "_read_json_object", wraps=reader._read_json_object) as reads:
        cold = reader.list_network_publication_metadata(tmp_path, cache=cache)
        assert [p.project_id for p in cold.publications] == ["2", "10"]
        assert not cold.issues and reads.call_count == 4
        assert reader.list_network_publication_metadata(tmp_path, cache=cache) == cold
        assert reads.call_count == 4
        assert reader.list_network_publication_metadata(tmp_path, cache=cache, force_refresh=True) == cold
        assert reads.call_count == 8
    for entry in cache["entries"].values():
        assert set(entry) == {"result", "dependencies"}
        for path, _parent in entry["dependencies"]:
            assert "output" not in Path(path).parts


@pytest.mark.parametrize("damage", ["missing", "corrupt", "escaped_symlink"])
def test_valid_metadata_lists_damaged_output_while_strict_load_refuses(tmp_path, damage):
    project, _ = _make_project(tmp_path / "projects", 1)
    output = _builder(project) / "output/unified_network.json"
    if damage == "corrupt":
        output.write_text("corrupt")
    else:
        original = output.read_bytes()
        output.unlink()
        if damage == "escaped_symlink":
            external = tmp_path / "outside.json"
            external.write_bytes(original)
            output.symlink_to(external)
    listed = reader.list_network_publication_metadata(tmp_path / "projects")
    assert len(listed.publications) == 1 and not listed.issues
    with pytest.raises(reader.ProjectPublicationReadError):
        reader.load_network_publication(1, tmp_path / "projects")


def test_only_changed_metadata_is_reparsed_and_candidates_are_always_enumerated(tmp_path):
    one, publication = _make_project(tmp_path, 1)
    cache = {}
    reader.list_network_publication_metadata(tmp_path, cache=cache)
    (_builder(one) / "output/unrelated.txt").write_text("unrelated")
    with patch.object(reader, "_read_json_object", wraps=reader._read_json_object) as reads:
        reader.list_network_publication_metadata(tmp_path, cache=cache)
        assert reads.call_count == 0
        two, _ = _make_project(tmp_path, 2)
        assert len(reader.list_network_publication_metadata(tmp_path, cache=cache).publications) == 2
        assert reads.call_count == 2
        record = json.loads((one / "project.json").read_text())
        record["name"] = "Renamed"
        _write_json(one / "project.json", record)
        assert reader.list_network_publication_metadata(tmp_path, cache=cache).publications[0].project_name == "Renamed"
        assert reads.call_count == 4
        publication["revision"] += 1
        _republish(one, publication)
        assert reader.list_network_publication_metadata(tmp_path, cache=cache).publications[0].revision == 2
        assert reads.call_count == 6
        record["trashed"] = True
        _write_json(one / "project.json", record)
        result = reader.list_network_publication_metadata(tmp_path, cache=cache)
        assert [p.project_id for p in result.publications] == ["2"]
        assert len(result.issues) == 1
        shutil.rmtree(two)
        reader.list_network_publication_metadata(tmp_path, cache=cache)
        assert set(cache["entries"]) == {"project_1"}


def test_metadata_cache_rejects_old_contract_and_root_switch(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    _make_project(first, 1)
    _make_project(second, 2)
    cache = {"context": str(first.resolve()), "entries": {"project_1": "old strict cache"}}
    assert reader.list_network_publication_metadata(first, cache=cache).publications[0].project_id == "1"
    assert reader.list_network_publication_metadata(second, cache=cache).publications[0].project_id == "2"
    assert set(cache["entries"]) == {"project_2"}
    missing = tmp_path / "missing"
    assert not reader.list_network_publication_metadata(missing, cache=cache).publications
    assert not missing.exists() and not cache["entries"]


def test_stable_invalid_metadata_is_cached_but_transient_io_is_retried(tmp_path, monkeypatch):
    project, _ = _make_project(tmp_path, 1)
    manifest = _builder(project) / "publication.json"
    original = manifest.read_bytes()
    manifest.write_text("corrupt")
    cache = {}
    with patch.object(reader, "_read_json_object", wraps=reader._read_json_object) as reads:
        assert reader.list_network_publication_metadata(tmp_path, cache=cache).issues
        assert reads.call_count == 2
        assert reader.list_network_publication_metadata(tmp_path, cache=cache).issues
        assert reads.call_count == 2
    manifest.write_bytes(original)
    real = reader.load_json
    failed = []
    def transient(path, **kwargs):
        if Path(path).name == "publication.json" and not failed:
            failed.append(True)
            raise PermissionError("injected hydration failure")
        return real(path, **kwargs)
    monkeypatch.setattr(reader, "load_json", transient)
    assert reader.list_network_publication_metadata(tmp_path, cache=cache).issues
    assert "project_1" not in cache["entries"]
    assert reader.list_network_publication_metadata(tmp_path, cache=cache).publications


def test_changed_during_metadata_read_is_retryable_and_never_cached(tmp_path, monkeypatch):
    project, publication = _make_project(tmp_path, 1)
    real = reader._read_json_object
    changed = []
    def racing(path, **kwargs):
        value = real(path, **kwargs)
        if Path(path).name == "publication.json" and not changed:
            changed.append(True)
            publication["revision"] += 1
            _republish(project, publication)
        return value
    monkeypatch.setattr(reader, "_read_json_object", racing)
    cache = {}
    first = reader.list_network_publication_metadata(tmp_path, cache=cache)
    assert not first.publications and "changed" in first.issues[0].reason
    assert not cache["entries"]
    assert reader.list_network_publication_metadata(tmp_path, cache=cache).publications[0].revision == 2


def test_project_gzip_alternative_supported_but_gzip_only_manifest_still_rejected(tmp_path):
    project, _ = _make_project(tmp_path, 1)
    record = project / "project.json"
    record.with_suffix(".json.gz").write_bytes(gzip.compress(record.read_bytes(), mtime=0))
    record.unlink()
    cache = {}
    assert reader.list_network_publication_metadata(tmp_path, cache=cache).publications
    manifest = _builder(project) / "publication.json"
    contents = manifest.read_bytes()
    manifest.with_suffix(".json.gz").write_bytes(gzip.compress(contents, mtime=0))
    manifest.unlink()
    result = reader.list_network_publication_metadata(tmp_path, cache=cache)
    assert not result.publications and "No Network publication" in result.issues[0].reason
    manifest.with_suffix(".json.gz").unlink()
    manifest.write_bytes(contents)
    assert reader.list_network_publication_metadata(tmp_path, cache=cache).publications


@pytest.mark.parametrize("strict", [False, True])
def test_gzip_metadata_symlink_cannot_escape_project_before_open(tmp_path, monkeypatch, strict):
    root = tmp_path / "projects"
    project, _ = _make_project(root, 1)
    plain = project / "project.json"
    outside = tmp_path / "outside-project.json.gz"
    outside.write_bytes(gzip.compress(plain.read_bytes(), mtime=0))
    plain.unlink()
    plain.with_suffix(".json.gz").symlink_to(outside)
    original_open, original_gzip = Path.open, gzip.open
    def checked_open(path, *args, **kwargs):
        assert path.resolve() != outside, "opened metadata outside its project"
        return original_open(path, *args, **kwargs)
    def checked_gzip(path, *args, **kwargs):
        assert Path(path).resolve() != outside, "decompressed metadata outside its project"
        return original_gzip(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", checked_open)
    monkeypatch.setattr(gzip, "open", checked_gzip)
    if strict:
        with pytest.raises(reader.ProjectPublicationReadError, match="outside"):
            reader.load_network_publication(1, root)
    else:
        result = reader.list_network_publication_metadata(root)
        assert not result.publications and "outside" in result.issues[0].reason


@pytest.mark.parametrize("path", [".", "./", "", "output/file\x00.json", "../outside.json", "/outside.json"])
def test_unsafe_reference_syntax_isolated_without_following_outputs(tmp_path, monkeypatch, path):
    project, publication = _make_project(tmp_path, 1)
    publication["artifacts"]["run_report"]["path"] = path
    _republish(project, publication)
    _make_project(tmp_path, 2)
    _no_output_io(monkeypatch)
    result = reader.list_network_publication_metadata(tmp_path)
    assert [p.project_id for p in result.publications] == ["2"]
    assert result.issues[0].project_id == "1" and "Unsafe" in result.issues[0].reason


def test_required_unified_reference_and_manifest_fingerprint_checked_without_outputs(tmp_path, monkeypatch):
    project, publication = _make_project(tmp_path, 1)
    publication["artifacts"].pop("unified_network")
    _republish(project, publication)
    _no_output_io(monkeypatch)
    result = reader.list_network_publication_metadata(tmp_path)
    assert "unified_network" in result.issues[0].reason


@pytest.mark.parametrize("mismatch", ["revision", "fingerprint", "root"])
def test_selected_version_mismatch_refuses_before_any_output_access(tmp_path, monkeypatch, mismatch):
    project, publication = _make_project(tmp_path, 1)
    selected = reader.list_network_publication_metadata(tmp_path).publications[0]
    kwargs = dict(expected_revision=selected.revision, expected_fingerprint=selected.publication_fingerprint, expected_root=tmp_path)
    if mismatch == "revision":
        publication["revision"] += 1
        _republish(project, publication)
    elif mismatch == "fingerprint":
        publication["summary"]["agent_count"] = 999
        _republish(project, publication)
    else:
        kwargs["expected_root"] = tmp_path / "other"
    _no_output_io(monkeypatch)
    with pytest.raises(reader.ProjectPublicationReadError, match="changed"):
        reader.load_network_publication(1, tmp_path, **kwargs)


@pytest.mark.parametrize("moment", ["output_read", "detach"])
def test_republish_during_strict_load_never_returns_mixed_publication(tmp_path, monkeypatch, moment):
    project, publication = _make_project(tmp_path, 1)
    selected = reader.list_network_publication_metadata(tmp_path).publications[0]
    changed = []
    def republish():
        if not changed:
            changed.append(True)
            publication["revision"] += 1
            _republish(project, publication)
    if moment == "output_read":
        original = reader.load_json
        def racing(path, **kwargs):
            result = original(path, **kwargs)
            if Path(path).name == "unified_network.json":
                republish()
            return result
        monkeypatch.setattr(reader, "load_json", racing)
    else:
        original = reader._json_copy
        def detach(value, *, label):
            result = original(value, label=label)
            if label == "Unified network artifact":
                republish()
            return result
        monkeypatch.setattr(reader, "_json_copy", detach)
    with pytest.raises(reader.ProjectPublicationReadError, match="changed"):
        reader.load_network_publication(1, tmp_path, expected_revision=selected.revision, expected_fingerprint=selected.publication_fingerprint)


def test_selected_resolved_root_is_not_reresolved_after_symlink_switch(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    _make_project(first, 1)
    _make_project(second, 1)
    displayed = reader.list_network_publication_metadata(first)
    selected = displayed.publications[0]
    immutable_root = str(displayed.project_root)
    first.rename(tmp_path / "original-first")
    first.symlink_to(second, target_is_directory=True)
    _no_output_io(monkeypatch)
    with pytest.raises(reader.ProjectPublicationReadError, match="root changed"):
        reader.load_network_publication(1, first, expected_revision=selected.revision,
            expected_fingerprint=selected.publication_fingerprint, expected_root=immutable_root)


def test_selected_root_token_must_be_absolute(tmp_path, monkeypatch):
    _make_project(tmp_path, 1)
    _no_output_io(monkeypatch)
    with pytest.raises(reader.ProjectPublicationReadError, match="absolute"):
        reader.load_network_publication(1, tmp_path, expected_root="relative-root")


def test_contained_gzip_metadata_symlink_keeps_logical_alternative_contract(tmp_path):
    project, _ = _make_project(tmp_path, 1)
    plain = project / "project.json"
    contents = plain.read_bytes()
    target = project / "control.json.gz"
    target.write_bytes(gzip.compress(contents, mtime=0))
    plain.unlink()
    plain.with_suffix(".json.gz").symlink_to(target)
    cache = {}
    initial = reader.list_network_publication_metadata(tmp_path, cache=cache)
    assert initial.publications and not initial.issues
    (project / "control.json").write_bytes(contents)
    cached = reader.list_network_publication_metadata(tmp_path, cache=cache)
    forced = reader.list_network_publication_metadata(tmp_path, cache=cache, force_refresh=True)
    assert cached == forced == initial


@pytest.mark.parametrize("record", ["project", "publication"])
def test_contained_plain_metadata_symlink_keeps_logical_alternative_contract(tmp_path, record):
    project, _ = _make_project(tmp_path, 1)
    logical = project / "project.json" if record == "project" else _builder(project) / "publication.json"
    contents = logical.read_bytes()
    target = logical.with_name("control.json")
    target.write_bytes(contents)
    logical.unlink()
    logical.symlink_to(target)
    cache = {}
    initial = reader.list_network_publication_metadata(tmp_path, cache=cache)
    assert initial.publications and not initial.issues
    target.with_suffix(".json.gz").write_bytes(gzip.compress(contents, mtime=0))
    cached = reader.list_network_publication_metadata(tmp_path, cache=cache)
    forced = reader.list_network_publication_metadata(tmp_path, cache=cache, force_refresh=True)
    assert cached == forced == initial


def test_unchanged_selected_load_still_checks_all_artifacts_and_detaches(tmp_path):
    project, publication = _make_project(tmp_path, 1)
    text = _add_text_artifact(project, publication, b"report")
    selected = reader.list_network_publication_metadata(tmp_path).publications[0]
    loaded = reader.load_network_publication(1, tmp_path, expected_revision=selected.revision, expected_fingerprint=selected.publication_fingerprint, expected_root=tmp_path)
    assert loaded.payload["meta"]["kind"] == "unified_network"
    loaded.payload["mutated"] = True
    assert "mutated" not in json.loads((_builder(project) / "output/unified_network.json").read_text())
    text.write_text("corrupt")
    with pytest.raises(reader.ProjectPublicationReadError, match="checksum"):
        reader.load_network_publication(1, tmp_path, expected_revision=selected.revision, expected_fingerprint=selected.publication_fingerprint)


def _invalid_deflate_gzip_bytes():
    import zlib

    damaged = bytes.fromhex("1f8b08000000000002ff") + b"\x07" + b"\x00" * 8
    with pytest.raises(zlib.error, match="invalid block type"):
        gzip.decompress(damaged)
    return damaged


def test_invalid_deflate_project_metadata_is_isolated_cached_and_repaired(tmp_path, monkeypatch):
    import zlib
    from shared_json_io import JsonValidationError

    project, _ = _make_project(tmp_path, 1)
    _make_project(tmp_path, 2)
    plain = project / "project.json"
    original = plain.read_bytes()
    compressed = plain.with_suffix(".json.gz")
    compressed.write_bytes(_invalid_deflate_gzip_bytes())
    plain.unlink()
    _no_output_io(monkeypatch)
    cache = {}
    with patch.object(reader, "_read_json_object", wraps=reader._read_json_object) as reads:
        for kwargs, cumulative in (({}, 3), ({"cache": cache}, 6), ({"cache": cache}, 6), ({"cache": cache, "force_refresh": True}, 9)):
            result = reader.list_network_publication_metadata(tmp_path, **kwargs)
            assert [p.project_id for p in result.publications] == ["2"]
            assert len(result.issues) == 1 and result.issues[0].project_id == "1"
            assert "invalid block type" in result.issues[0].reason
            assert reads.call_count == cumulative
        assert "project_1" in cache["entries"]  # Stable corrupt content is cacheable.
        with pytest.raises(reader.ProjectPublicationReadError, match="invalid block type") as caught:
            reader.load_network_publication(1, tmp_path)
        assert isinstance(caught.value.__cause__, JsonValidationError)
        assert isinstance(caught.value.__cause__.__cause__, zlib.error)
        strict_reads = reads.call_count
        compressed.write_bytes(gzip.compress(original, mtime=0))
        repaired = reader.list_network_publication_metadata(tmp_path, cache=cache)
        assert [p.project_id for p in repaired.publications] == ["1", "2"]
        assert not repaired.issues
        assert reads.call_count == strict_reads + 2  # Only repaired candidate reparses.
        assert reader.list_network_publication_metadata(tmp_path, cache=cache) == repaired
        assert reads.call_count == strict_reads + 2


def test_invalid_deflate_publication_gzip_is_typed_by_reader_boundary(tmp_path, monkeypatch):
    import zlib
    from shared_json_io import JsonValidationError

    project, _ = _make_project(tmp_path, 1)
    plain = _builder(project) / "publication.json"
    compressed = plain.with_suffix(".json.gz")
    compressed.write_bytes(_invalid_deflate_gzip_bytes())
    plain.unlink()
    _no_output_io(monkeypatch)
    # Direct reader boundary coverage: public discovery intentionally retains its
    # separate plain publication.json gate, tested below without broadening it.
    with pytest.raises(reader.ProjectPublicationReadError, match="invalid block type") as caught:
        reader._read_json_object(compressed, label="Network publication", parent=_builder(project))
    assert isinstance(caught.value.__cause__, JsonValidationError)
    assert isinstance(caught.value.__cause__.__cause__, zlib.error)


def test_gzip_only_corrupt_publication_retains_gate_and_sibling_isolation(tmp_path, monkeypatch):
    project, _ = _make_project(tmp_path, 1)
    _make_project(tmp_path, 2)
    plain = _builder(project) / "publication.json"
    original = plain.read_bytes()
    compressed = plain.with_suffix(".json.gz")
    compressed.write_bytes(_invalid_deflate_gzip_bytes())
    plain.unlink()
    _no_output_io(monkeypatch)
    cache = {}
    for kwargs in ({}, {"cache": cache}, {"cache": cache}, {"cache": cache, "force_refresh": True}):
        result = reader.list_network_publication_metadata(tmp_path, **kwargs)
        assert [p.project_id for p in result.publications] == ["2"]
        assert len(result.issues) == 1 and result.issues[0].project_id == "1"
        assert "No Network publication" in result.issues[0].reason
    with pytest.raises(reader.ProjectPublicationReadError, match="No Network publication"):
        reader.load_network_publication(1, tmp_path)
    # Restore the already-supported representation; do not change gzip-only
    # manifest acceptance as part of a decoder error-normalization fix.
    compressed.unlink()
    plain.write_bytes(original)
    repaired = reader.list_network_publication_metadata(tmp_path, cache=cache)
    assert [p.project_id for p in repaired.publications] == ["1", "2"]
    assert not repaired.issues
