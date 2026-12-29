from __future__ import annotations

import gzip
import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simulation_engine.shared import pre_simulation_project_reader as reader
from simulation_engine.shared.pre_simulation_project_reader import (
    PROJECT_ROOT_ENV,
    NetworkPublication,
    ProjectPublicationReadError,
    discover_network_publications,
    discover_network_publications_cached,
    load_network_publication,
    resolve_project_root,
)


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, value: object) -> bytes:
    content = _json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return content


def _make_project(
    root: Path,
    project_id: int,
    *,
    name: str | None = None,
    trashed: bool = False,
    with_publication: bool = True,
    standalone_nodes: list[dict[str, object]] | None = None,
    isolated_layers: list[dict[str, object]] | None = None,
    publication_agent_count: int | None = None,
) -> tuple[Path, dict[str, object] | None]:
    project_dir = root / f"project_{project_id}"
    _write_json(
        project_dir / "project.json",
        {
            "schema_version": "pre_simulation_project.v1",
            "project_id": str(project_id),
            "name": name or f"Project {project_id}",
            "created_at": "2026-07-24T00:00:00+00:00",
            "updated_at": "2026-07-24T00:00:00+00:00",
            "trashed": trashed,
            "execution_lock": None,
        },
    )
    if not with_publication:
        return project_dir, None

    builder_dir = project_dir / f"network_builder_{project_id}"
    default_isolated_layers = [
        {
            "meta": {
                "kind": "isolated_layer_network",
                "layer_key": f"layer-{project_id}",
            },
            "network": {
                "clusters": [],
                "standalone_nodes": list(standalone_nodes or []),
                "edges": [],
            },
        }
    ]
    unified_payload = {
        "meta": {
            "kind": "unified_network",
            "schema_version": "simulation_network_handoff.v2",
        },
        "isolated_layers": list(
            isolated_layers
            if isolated_layers is not None
            else default_isolated_layers
        ),
        "cross_layers": [],
    }
    unified_bytes = _write_json(
        builder_dir / "output" / "unified_network.json",
        unified_payload,
    )
    run_report_bytes = _write_json(
        builder_dir / "output" / "run_report.json",
        {"status": "completed"},
    )
    body: dict[str, object] = {
        "schema_version": "pre_simulation_publication.v1",
        "project_id": str(project_id),
        "builder_id": str(project_id),
        "subsystem": "network_builder",
        "revision": project_id,
        "status": "completed",
        "published_at": "2026-07-24T01:00:00+00:00",
        "source": None,
        "artifacts": {
            "run_report": {
                "artifact_type": "network_run_report",
                "path": "output/run_report.json",
                "sha256": hashlib.sha256(run_report_bytes).hexdigest(),
            },
            "unified_network": {
                "artifact_type": "simulation_network_handoff",
                "path": "output/unified_network.json",
                "sha256": hashlib.sha256(unified_bytes).hexdigest(),
            },
        },
        "summary": {
            "agent_count": (
                project_id
                if publication_agent_count is None
                else int(publication_agent_count)
            ),
            "pathways_included": project_id % 2 == 0,
        },
    }
    publication = {
        **body,
        "publication_fingerprint": _fingerprint(body),
    }
    _write_json(builder_dir / "publication.json", publication)
    return project_dir, publication


def _compress_publication_artifacts(
    project_dir: Path,
    publication: dict[str, object],
    *,
    use_compressed_references: bool,
) -> None:
    builder_dir = project_dir / f"network_builder_{publication['project_id']}"
    artifacts = publication["artifacts"]
    assert isinstance(artifacts, dict)
    for reference in artifacts.values():
        assert isinstance(reference, dict)
        logical_path = builder_dir / str(reference["path"])
        raw = logical_path.read_bytes()
        compressed_path = Path(str(logical_path) + ".gz")
        compressed = gzip.compress(raw, compresslevel=6, mtime=0)
        compressed_path.write_bytes(compressed)
        logical_path.unlink()
        if use_compressed_references:
            reference["path"] = str(reference["path"]) + ".gz"
            reference["sha256"] = hashlib.sha256(compressed).hexdigest()
    if use_compressed_references:
        body = dict(publication)
        body.pop("publication_fingerprint", None)
        publication["publication_fingerprint"] = _fingerprint(body)
        _write_json(builder_dir / "publication.json", publication)


class ProjectPublicationReaderTests(unittest.TestCase):
    def test_missing_root_is_empty_and_is_not_created(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing"
            catalog = discover_network_publications(missing)
            self.assertEqual(catalog.publications, ())
            self.assertEqual(catalog.issues, ())
            self.assertFalse(missing.exists())

    def test_environment_root_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with patch.dict(os.environ, {PROJECT_ROOT_ENV: str(root)}):
                self.assertEqual(resolve_project_root(), root.resolve())

    def test_discovery_sorts_ready_projects_and_isolates_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _make_project(root, 10)
            _make_project(root, 2)
            _make_project(root, 3, with_publication=False)
            _make_project(root, 4, trashed=True)

            catalog = discover_network_publications(root)

            self.assertEqual(
                [item.project_id for item in catalog.publications],
                ["2", "10"],
            )
            self.assertEqual(
                {issue.project_id for issue in catalog.issues},
                {"3", "4"},
            )

    def test_load_returns_validated_metadata_and_detached_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _make_project(root, 2, name="Study Network")

            loaded = load_network_publication("2", root)

            self.assertEqual(loaded.publication.project_name, "Study Network")
            self.assertEqual(loaded.publication.revision, 2)
            self.assertEqual(loaded.publication.agent_count, 2)
            self.assertTrue(loaded.publication.pathways_included)
            self.assertEqual(loaded.payload["meta"]["kind"], "unified_network")

    def test_legacy_and_new_compressed_publications_are_compatible(self) -> None:
        for use_compressed_references in (False, True):
            with self.subTest(new_references=use_compressed_references):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    project_dir, publication = _make_project(root, 1)
                    assert publication is not None
                    _compress_publication_artifacts(
                        project_dir,
                        publication,
                        use_compressed_references=use_compressed_references,
                    )

                    loaded = load_network_publication("1", root)

                    self.assertEqual(
                        loaded.payload["meta"]["kind"],
                        "unified_network",
                    )
                    self.assertEqual(loaded.publication.artifact_path.suffix, ".gz")

    def test_compressed_conflicts_and_corruption_fail_closed(self) -> None:
        for failure in ("conflict", "corruption"):
            with self.subTest(failure=failure):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    project_dir, publication = _make_project(root, 1)
                    assert publication is not None
                    builder_dir = project_dir / "network_builder_1"
                    unified = builder_dir / "output" / "unified_network.json"
                    if failure == "conflict":
                        Path(str(unified) + ".gz").write_bytes(
                            gzip.compress(unified.read_bytes(), mtime=0)
                        )
                    else:
                        _compress_publication_artifacts(
                            project_dir,
                            publication,
                            use_compressed_references=True,
                        )
                        (builder_dir / "output" / "unified_network.json.gz").write_bytes(
                            b"not-a-gzip-stream"
                        )

                    with self.assertRaises(ProjectPublicationReadError):
                        load_network_publication("1", root)

    def test_invalid_schema_fingerprint_checksum_and_path_are_rejected(self) -> None:
        mutations = ("schema", "fingerprint", "checksum", "path")
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    project_dir, publication = _make_project(root, 1)
                    assert publication is not None
                    publication_path = (
                        project_dir / "network_builder_1" / "publication.json"
                    )
                    if mutation == "schema":
                        publication["schema_version"] = "unsupported"
                    elif mutation == "fingerprint":
                        publication["publication_fingerprint"] = "0" * 64
                    elif mutation == "checksum":
                        artifact_path = (
                            project_dir
                            / "network_builder_1"
                            / "output"
                            / "unified_network.json"
                        )
                        artifact_path.write_bytes(artifact_path.read_bytes() + b" ")
                    elif mutation == "path":
                        artifacts = publication["artifacts"]
                        assert isinstance(artifacts, dict)
                        unified = artifacts["unified_network"]
                        assert isinstance(unified, dict)
                        unified["path"] = "../escape.json"
                        body = dict(publication)
                        body.pop("publication_fingerprint")
                        publication["publication_fingerprint"] = _fingerprint(body)
                    if mutation != "checksum":
                        _write_json(publication_path, publication)

                    with self.assertRaises(ProjectPublicationReadError):
                        load_network_publication("1", root)

    def test_every_declared_artifact_checksum_is_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_dir, _ = _make_project(root, 1)
            run_report = (
                project_dir
                / "network_builder_1"
                / "output"
                / "run_report.json"
            )
            run_report.write_bytes(run_report.read_bytes() + b" ")

            with self.assertRaisesRegex(
                ProjectPublicationReadError,
                "run_report",
            ):
                load_network_publication("1", root)

    def test_loading_does_not_modify_a_read_only_project_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _make_project(root, 1)

            def snapshot() -> list[tuple[str, int, int, int]]:
                return sorted(
                    (
                        str(path.relative_to(root)),
                        stat.S_IMODE(path.stat().st_mode),
                        path.stat().st_size,
                        path.stat().st_mtime_ns,
                    )
                    for path in root.rglob("*")
                )

            for path in sorted(root.rglob("*"), reverse=True):
                path.chmod(0o555 if path.is_dir() else 0o444)
            root.chmod(0o555)
            before = snapshot()
            try:
                loaded = load_network_publication("1", root)
                self.assertEqual(
                    loaded.payload["meta"]["kind"],
                    "unified_network",
                )
                self.assertEqual(snapshot(), before)
            finally:
                root.chmod(0o755)
                for path in root.rglob("*"):
                    path.chmod(0o755 if path.is_dir() else 0o644)



def _republish(project_dir: Path, publication: dict[str, object]) -> None:
    body = dict(publication)
    body.pop("publication_fingerprint", None)
    publication["publication_fingerprint"] = _fingerprint(body)
    _write_json(
        project_dir / f"network_builder_{publication['project_id']}" / "publication.json",
        publication,
    )


def _add_text_artifact(
    project_dir: Path, publication: dict[str, object], content: bytes
) -> Path:
    """Declare a non-JSON report so the plain file checksum path is covered."""

    path = project_dir / f"network_builder_{publication['project_id']}" / "output" / "report.txt"
    path.write_bytes(content)
    artifacts = publication["artifacts"]
    assert isinstance(artifacts, dict)
    artifacts["report"] = {
        "artifact_type": "network_report",
        "path": "output/report.txt",
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    _republish(project_dir, publication)
    return path


class _ReadCounter:
    """Counts payload reads, hashes and JSON copies inside the reader."""

    def __init__(self, test: unittest.TestCase) -> None:
        self.counts = {"reads": 0, "file_hashes": 0, "fingerprints": 0,
                       "copies": 0, "validations": []}
        for name, counter in (("load_json", "reads"), ("_sha256_path", "file_hashes"),
                              ("_fingerprint", "fingerprints"), ("_json_copy", "copies")):
            original = getattr(reader, name)

            def counted(*args, _original=original, _counter=counter, **kwargs):
                self.counts[_counter] += 1
                return _original(*args, **kwargs)

            patcher = patch.object(reader, name, counted)
            patcher.start()
            test.addCleanup(patcher.stop)
        original_validate = reader._validate_network_publication_directory

        def validate(project_root, project_dir, **kwargs):
            self.counts["validations"].append(Path(project_dir).name)
            return original_validate(project_root, project_dir, **kwargs)

        patcher = patch.object(reader, "_validate_network_publication_directory", validate)
        patcher.start()
        test.addCleanup(patcher.stop)

    def reset(self) -> None:
        for key in ("reads", "file_hashes", "fingerprints", "copies"):
            self.counts[key] = 0
        self.counts["validations"] = []

    def payload_work(self) -> int:
        return sum(self.counts[key] for key in ("reads", "file_hashes", "fingerprints", "copies"))


class CachedPublicationDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "projects"
        self.cache: dict[str, object] = {}

    def discover(self, **kwargs):
        return discover_network_publications_cached(self.root, cache=self.cache, **kwargs)

    def ids(self, catalog) -> list[str]:
        return [item.project_id for item in catalog.publications]

    def test_cold_discovery_matches_strict_summaries_ordering_and_issues(self) -> None:
        _make_project(self.root, 10)
        _make_project(self.root, 2, name="Second")
        _make_project(self.root, 3, with_publication=False)
        _make_project(self.root, 4, trashed=True)
        project_dir, publication = _make_project(self.root, 5)
        assert publication is not None
        (project_dir / "network_builder_5" / "output" / "run_report.json").write_bytes(b"{}")

        cached = self.discover()

        self.assertEqual(cached, discover_network_publications(self.root))
        self.assertEqual(self.ids(cached), ["2", "10"])
        self.assertEqual([issue.project_id for issue in cached.issues], ["3", "4", "5"])
        self.assertEqual(self.discover(), cached)

    def test_unchanged_discovery_reads_hashes_and_copies_nothing(self) -> None:
        for project_id in (1, 2):
            project_dir, publication = _make_project(self.root, project_id)
            assert publication is not None
            _add_text_artifact(project_dir, publication, b"report")
        _make_project(self.root, 3, with_publication=False)
        counter = _ReadCounter(self)
        first = self.discover()
        self.assertGreater(counter.counts["reads"], 0)
        self.assertEqual(counter.counts["file_hashes"], 2)
        counter.reset()

        for _ in range(3):
            self.assertEqual(self.discover(), first)

        self.assertEqual(counter.payload_work(), 0)
        self.assertEqual(counter.counts["validations"], [])

    def test_cached_validation_never_copies_the_network_payload(self) -> None:
        _make_project(self.root, 1)
        labels: list[str] = []
        original = reader._json_copy

        def copy(value, *, label):
            labels.append(label)
            return original(value, label=label)

        with patch.object(reader, "_json_copy", copy):
            self.discover()
        self.assertNotIn("Unified network artifact", labels)

    def test_changes_invalidate_only_the_affected_entries(self) -> None:
        project_one, publication_one = _make_project(self.root, 1)
        project_two, publication_two = _make_project(self.root, 2)
        assert publication_one is not None and publication_two is not None
        report = _add_text_artifact(project_two, publication_two, b"report")
        counter = _ReadCounter(self)
        self.discover()

        def revalidated(mutate) -> list[str]:
            counter.reset()
            mutate()
            catalog = self.discover()
            validations = list(counter.counts["validations"])
            self.assertEqual(catalog, discover_network_publications(self.root))
            return validations

        def rename_project() -> None:
            record = json.loads((project_one / "project.json").read_text())
            record["name"] = "Renamed"
            _write_json(project_one / "project.json", record)

        self.assertEqual(revalidated(rename_project), ["project_1"])
        self.assertEqual(self.discover().publications[0].project_name, "Renamed")

        def change_manifest() -> None:
            publication_one["revision"] = 7
            _republish(project_one, publication_one)

        self.assertEqual(revalidated(change_manifest), ["project_1"])
        self.assertEqual(self.discover().publications[0].revision, 7)

        # A referenced non-network artifact invalidates its entry too.
        self.assertEqual(revalidated(lambda: report.write_bytes(b"changed")), ["project_2"])
        self.assertEqual(self.ids(self.discover()), ["1"])
        self.assertEqual(revalidated(lambda: report.write_bytes(b"report")), ["project_2"])
        self.assertEqual(self.ids(self.discover()), ["1", "2"])

        def run_report_changed() -> None:
            path = project_one / "network_builder_1" / "output" / "run_report.json"
            path.write_bytes(path.read_bytes() + b" ")

        self.assertEqual(revalidated(run_report_changed), ["project_1"])
        self.assertEqual(self.ids(self.discover()), ["2"])

        self.assertEqual(revalidated(lambda: _make_project(self.root, 3)), ["project_3"])
        self.assertEqual(self.ids(self.discover()), ["2", "3"])

        def trash_project() -> None:
            record = json.loads((project_two / "project.json").read_text())
            record["trashed"] = True
            _write_json(project_two / "project.json", record)

        self.assertEqual(revalidated(trash_project), ["project_2"])
        self.assertEqual(self.ids(self.discover()), ["3"])

        def delete_project() -> None:
            for path in sorted((self.root / "project_3").rglob("*"), reverse=True):
                path.rmdir() if path.is_dir() else path.unlink()
            (self.root / "project_3").rmdir()

        self.assertEqual(revalidated(delete_project), [])
        self.assertEqual(self.ids(self.discover()), [])
        self.assertNotIn("project_3", self.cache["entries"])

    def test_atomic_replacement_with_identical_size_and_times_is_detected(self) -> None:
        project_dir, _ = _make_project(self.root, 1)
        self.discover()
        unified = project_dir / "network_builder_1" / "output" / "unified_network.json"
        status = unified.stat()
        replacement = unified.with_name("replacement.tmp")
        data = bytearray(unified.read_bytes())
        data[data.index(b"isolated_layer_network")] = ord("X")  # same size, bad checksum
        replacement.write_bytes(bytes(data))
        os.utime(replacement, ns=(status.st_atime_ns, status.st_mtime_ns))
        os.replace(replacement, unified)

        catalog = self.discover()

        self.assertEqual(catalog.publications, ())
        self.assertIn("unified_network", catalog.issues[0].reason)

    def test_plain_and_compressed_alternatives_are_tracked(self) -> None:
        for use_compressed_references in (False, True):
            with self.subTest(new_references=use_compressed_references):
                self.cache.clear()
                for path in sorted(self.root.rglob("*"), reverse=True) if self.root.exists() else ():
                    path.rmdir() if path.is_dir() else path.unlink()
                project_dir, publication = _make_project(self.root, 1)
                assert publication is not None
                _compress_publication_artifacts(
                    project_dir, publication,
                    use_compressed_references=use_compressed_references,
                )
                output = project_dir / "network_builder_1" / "output"
                self.assertEqual(self.ids(self.discover()), ["1"])
                self.assertEqual(self.discover().publications[0].artifact_path.suffix, ".gz")

                # Creating the sibling makes the logical path ambiguous.
                plain = output / "unified_network.json"
                plain.write_bytes(gzip.decompress((output / "unified_network.json.gz").read_bytes()))
                conflicted = self.discover()
                self.assertEqual(conflicted, discover_network_publications(self.root))
                self.assertEqual(conflicted.publications, ())
                self.assertIn("Both plain and compressed", conflicted.issues[0].reason)

                plain.unlink()
                self.assertEqual(self.ids(self.discover()), ["1"])

        # A sibling of the project record or manifest is tracked as well.
        record = project_dir / "project.json"
        Path(str(record) + ".gz").write_bytes(gzip.compress(record.read_bytes(), mtime=0))
        self.assertEqual(self.discover().publications, ())
        Path(str(record) + ".gz").unlink()
        self.assertEqual(self.ids(self.discover()), ["1"])

    def test_stable_failures_are_reused_and_recover_when_dependencies_change(self) -> None:
        project_dir, _ = _make_project(self.root, 1)
        run_report = project_dir / "network_builder_1" / "output" / "run_report.json"
        original = run_report.read_bytes()
        cases = {
            "checksum": lambda: run_report.write_bytes(original + b" "),
            "missing": run_report.unlink,
        }
        counter = _ReadCounter(self)
        for name, break_file in cases.items():
            with self.subTest(failure=name):
                break_file()
                failed = self.discover()
                self.assertEqual(failed, discover_network_publications(self.root))
                self.assertEqual(failed.publications, ())
                counter.reset()
                self.assertEqual(self.discover(), failed)
                self.assertEqual(counter.payload_work(), 0)
                run_report.write_bytes(original)
                self.assertEqual(self.ids(self.discover()), ["1"])

        # A missing manifest that appears later is picked up.
        _make_project(self.root, 2, with_publication=False)
        self.assertEqual(self.discover().issues[0].project_id, "2")
        _make_project(self.root, 2)
        self.assertEqual(self.ids(self.discover()), ["1", "2"])

    def test_unsafe_artifact_paths_are_rejected_and_tracked(self) -> None:
        outside = self.root.parent / "outside.json"
        project_dir, publication = _make_project(self.root, 1)
        assert publication is not None
        run_report = project_dir / "network_builder_1" / "output" / "run_report.json"
        outside.write_bytes(run_report.read_bytes())
        run_report.unlink()
        run_report.symlink_to(outside)
        escaped = self.discover()
        self.assertEqual(escaped, discover_network_publications(self.root))
        self.assertIn("outside", escaped.issues[0].reason)
        self.assertEqual(self.discover(), escaped)

        run_report.unlink()
        run_report.write_bytes(outside.read_bytes())
        self.assertEqual(self.ids(self.discover()), ["1"])

        artifacts = publication["artifacts"]
        assert isinstance(artifacts, dict)
        artifacts["run_report"]["path"] = "../escape.json"
        _republish(project_dir, publication)
        self.assertIn("Unsafe publication artifact path", self.discover().issues[0].reason)

    def test_transient_read_failures_are_retried(self) -> None:
        _make_project(self.root, 1)
        original = reader.load_json
        failures = iter([PermissionError(13, "Permission denied")])

        def flaky(path, **kwargs):
            if Path(path).name == "unified_network.json":
                error = next(failures, None)
                if error is not None:
                    raise error
            return original(path, **kwargs)

        with patch.object(reader, "load_json", flaky):
            failed = self.discover()
            self.assertEqual(failed.publications, ())
            self.assertNotIn("project_1", self.cache["entries"])
            self.assertEqual(self.ids(self.discover()), ["1"])

    def test_a_file_changed_during_discovery_is_not_reused(self) -> None:
        project_dir, _ = _make_project(self.root, 1)
        run_report = project_dir / "network_builder_1" / "output" / "run_report.json"
        original = reader.load_json
        touched: list[int] = []

        def racing(path, **kwargs):
            payload = original(path, **kwargs)
            if Path(path).name == "unified_network.json" and not touched:
                touched.append(1)
                status = run_report.stat()
                os.utime(run_report, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000))
            return payload

        counter = _ReadCounter(self)
        with patch.object(reader, "load_json", racing):
            self.assertEqual(self.ids(self.discover()), ["1"])
        self.assertNotIn("project_1", self.cache["entries"])
        counter.reset()
        self.assertEqual(self.ids(self.discover()), ["1"])
        self.assertEqual(counter.counts["validations"], ["project_1"])
        counter.reset()
        self.discover()
        self.assertEqual(counter.counts["validations"], [])

    def test_force_refresh_revalidates_every_candidate_once(self) -> None:
        _make_project(self.root, 1)
        _make_project(self.root, 2)
        counter = _ReadCounter(self)
        first = self.discover()
        counter.reset()
        self.assertEqual(self.discover(force_refresh=True), first)
        self.assertEqual(counter.counts["validations"], ["project_1", "project_2"])
        counter.reset()
        self.discover()
        self.assertEqual(counter.counts["validations"], [])

    def test_a_changed_root_context_never_shows_previous_entries(self) -> None:
        _make_project(self.root, 1)
        other = self.root.parent / "other"
        _make_project(other, 2)
        self.assertEqual(self.ids(self.discover()), ["1"])
        catalog = discover_network_publications_cached(other, cache=self.cache)
        self.assertEqual(self.ids(catalog), ["2"])
        self.assertEqual(self.cache["context"], str(other.resolve()))
        self.assertEqual(set(self.cache["entries"]), {"project_2"})
        missing = discover_network_publications_cached(
            self.root.parent / "missing", cache=self.cache
        )
        self.assertEqual((missing.publications, missing.issues), ((), ()))
        self.assertEqual(self.cache["entries"], {})

    def test_cache_holds_summaries_and_signatures_never_payloads(self) -> None:
        _make_project(self.root, 1)
        _make_project(self.root, 2, with_publication=False)
        self.discover()
        for entry in self.cache["entries"].values():
            self.assertEqual(set(entry), {"dependencies", "result"})
            self.assertIsInstance(
                entry["result"], (NetworkPublication, reader.ProjectPublicationIssue)
            )
            for signature in entry["dependencies"].values():
                self.assertTrue(all(isinstance(part, (int, str)) for part in signature))

    def test_strict_load_ignores_a_cache_hit(self) -> None:
        project_dir, _ = _make_project(self.root, 1)
        self.assertEqual(self.ids(self.discover()), ["1"])
        unified = project_dir / "network_builder_1" / "output" / "unified_network.json"
        status = unified.stat()
        data = bytearray(unified.read_bytes())
        data[data.index(b"isolated_layer_network")] = ord("X")
        unified.write_bytes(bytes(data))
        os.utime(unified, ns=(status.st_atime_ns, status.st_mtime_ns))
        with self.assertRaises(ProjectPublicationReadError):
            load_network_publication("1", self.root)


if __name__ == "__main__":
    unittest.main()
