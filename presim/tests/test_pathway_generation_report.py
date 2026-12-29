import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from docx import Document
from shared_json_io import atomic_write_json_gzip

from pre_simulation.pathway_builder.algorithms.variable_graph import connection_density
from pre_simulation.pathway_builder.checkpoints.models import ProjectStatus
from pre_simulation.pathway_builder.checkpoints.runtime import MemoryPathwayRunRepository, build_chat_profile_artifact_writes
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.project_manager.pathway_adapter import UnifiedPathwayProjectStore
from pre_simulation.pathway_builder.reporting import api
from pre_simulation.pathway_builder.reporting.archive import build_archive, copy_json
from pre_simulation.pathway_builder.reporting.source import discover, selected_values
from pre_simulation.pathway_builder.reporting.data import build_model, csv_rows


def edge(a="a", b="b"):
    return {"kind": "edge", "source_var": a, "target_var": b, "mechanism": "Recorded mechanism"}


@pytest.mark.parametrize("items,variables,expected", [
    ([], ["a", "b", "c"], 0), ([edge()], ["a", "b", "c"], 100 / 3),
    ([edge(), edge(), edge("b", "a")], ["a", "b", "c"], 100 / 3),
    ([{"kind": "pathway", "variables": ["a", "b", "c"], "entries": [{"mechanism": "M"}]}], ["a", "b", "c"], 100),
    ([edge("a", "id"), edge("a", "a")], ["a", "b"], 0),
    ([], [], None), ([], ["a"], None),
])
def test_density_contract(items, variables, expected):
    value = connection_density(items, variables)
    assert value["density_percent"] == expected
    assert value["variable_count"] == len(variables)


def complete(repository, pid, rows, bundle, frozen=None):
    run = repository.start_run(pid, frozen_input=frozen or {}, controller={}, cursor={})
    rid = run.checkpoint.run_id
    paths = repository.store.run_paths(pid, rid)
    paths.outputs_dir.mkdir(exist_ok=True)
    with paths.pathways_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    paths.simulation_ready_csv.parent.mkdir(parents=True, exist_ok=True)
    paths.simulation_ready_csv.write_text("id,profile\n0,retained\n")
    stored = atomic_write_json_gzip(paths.bundle_json, {"schema_version": "memory_pathway_bundle.v1", "chat_rows": rows, **bundle})
    references = {key: repository.register_plain_file(pid, rid, relative_path=paths.relative(path), artifact_type="json" if path.suffix == ".gz" else "csv")
                  for key, path in (("output.pathways_csv", paths.pathways_csv), ("output.simulation_ready_csv", paths.simulation_ready_csv), ("output.bundle_json", stored.path))}
    repository.commit(pid, phase="complete", cursor={}, controller={}, status=ProjectStatus.COMPLETED.value,
                      artifact_writes=build_chat_profile_artifact_writes(rows), artifact_references=references)
    return rid


@pytest.fixture
def completed_batch(tmp_path):
    store = PreSimulationProjectStore(tmp_path / "projects")
    project = store.create_project("Density research")
    pid = project.project_id
    repository = MemoryPathwayRunRepository(UnifiedPathwayProjectStore(store, pid))
    rows, summaries, definitions = [], [], []
    for number, kind in enumerate(("Citizen", "Agency"), 1):
        aid, oid = str(number), f"O{number}"
        pathways = [edge()] if number == 1 else [edge(), edge("b", "c")]
        row = {"id": aid, "agent_type": kind, "vars_and_values": json.dumps({"a": 1, "b": 2, "c": 3}), "pathways": json.dumps(pathways)}
        rows.append(row)
        records = [{"record_id": f"P{i}", "agent_id": aid, "depth": 2, "mechanism": "Retained", "group": ["a", "b"]} for i in range(len(pathways))]
        removed = {"record_id": "removed", "agent_id": aid, "depth": 3, "mechanism": "Removed", "group": ["a", "b", "c"], "removal_stage": "same_depth"}
        metrics = {"raw_count": len(records) + 1, "removed_count": 1, "retained_count": len(records), "same_depth_removed": 1}
        agent = {"agent_id": aid, "metrics": metrics, "raw_records": records + [removed], "retained_records": records, "removed_records": [removed],
                 "pair_scores": [{"left_id": "P0", "right_id": "removed", "similarity_score": .95, "llm_error": None}]}
        requirements = {"focus_lens": "Research focus", "sample_budget": number * 10, "max_depth_ceiling": 3, "calibration_fraction": .1,
                        "pathway_combination_batch_size": 2, "algo2_settings": {"theta_mu": .7, "theta_mu_upper": .9, "max_reasonings_per_group": 1}}
        frozen = {"task": "Research focus", "sample_budget": number * 10, "var_depth": 3, "calibration_fraction": .1,
                  "algo2_settings": requirements["algo2_settings"], "llm_task_descriptors_memory_pathway": {"pathway_builder": {"provider": "local", "model": "recorded-model"}}}
        bundle = {"algo2_settings": requirements["algo2_settings"], "final_flat_full_audit": {"aggregate_metrics": metrics, "agents": [agent]},
                  "pathway_order": {"order_id": oid, "agent_type": kind},
                  "calibration": {"selected_count": 1, "selected_agent_ids": [aid], "calibrated_depth": 3, "stop_reason": "maximum_depth"}}
        child = complete(repository, pid, [row], bundle, frozen)
        definitions.append({"order_id": oid, "agent_type": kind, "agent_count": 1, "requirements": requirements})
        summaries.append({"order_id": oid, "agent_type": kind, "child_run_id": child, "requested_count": 1, "produced_count": 1, "status": "completed"})
    parent = complete(repository, pid, rows, {"pathway_order": {"batch_result": {"batch_run_id": "batch1", "orders": summaries}, "order_definitions": definitions}}, {"batch_run_id": "batch1", "orders": definitions})
    builder = store.builder_paths(pid, "pathway_builder").builder_dir
    return store, pid, parent, builder


def test_complete_package_reconciles_and_is_cached(completed_batch, tmp_path):
    store, pid, rid, builder = completed_batch
    report = tmp_path / "report"; report.mkdir()
    result = build_archive(builder, pid, rid, "Density research", report)
    with ZipFile(result["archive_path"]) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for member in manifest["files"]:
            assert hashlib.sha256(archive.read(member["path"])).hexdigest() == member["sha256"]
        rows = list(csv.DictReader(io.StringIO(archive.read("agent_density.csv").decode("utf-8-sig"))))
        assert list(rows[0]) == ["Agent ID", "Agent type", "Connection density (%)", "Parameters used for that agent type"]
        assert [r["Agent type"] for r in rows] == ["Agency", "Citizen"]
        assert float(rows[0]["Connection density (%)"]) == pytest.approx(200 / 3)
        assert "Sampling budget: 20" in rows[0]["Parameters used for that agent type"]
        assert "Sampling budget: 10" in rows[1]["Parameters used for that agent type"]
        assert "removed" in archive.read("audit/O1/pathway_records.csv").decode()
        document = Document(io.BytesIO(archive.read("pathway_generation_report.docx")))
        density_table = next(table for table in document.tables if table.cell(0, 0).text == "Agent ID")
        assert len(density_table.columns) == 4 and len(density_table.rows) == 3
        assert density_table.cell(1, 2).text == "66.67%"
        assert any(name.startswith("charts/density_agents") for name in archive.namelist())
    before = Path(result["archive_path"]).stat().st_mtime_ns
    again = build_archive(builder, pid, rid, "Density research", report)
    assert again["fingerprint"] == result["fingerprint"]
    assert Path(again["archive_path"]).stat().st_mtime_ns == before


def test_corrupt_required_source_blocks_export(completed_batch):
    _, pid, rid, builder = completed_batch
    path = builder / "runs" / rid / "outputs/pathways.csv"
    path.write_text(path.read_text() + "tamper")
    with pytest.raises(ValueError, match="checksum"):
        discover(builder, pid, rid)


def test_streaming_json_redacts_credentials_and_preserves_clean_bytes(tmp_path):
    source, target = tmp_path / "source.json.gz", tmp_path / "target.json.gz"
    payload = {"a": [1, {"api_key": "secret-value", "nested": {"execution_token": "other", "safe": 7}}],
               "authorization": {"x": [1, 2]}, "text": "Bearer private-value", "z": True}
    source.write_bytes(gzip.compress(json.dumps(payload).encode()))
    assert copy_json(source, target)
    result = json.loads(gzip.decompress(target.read_bytes()))
    assert result == {"a": [1, {"nested": {"safe": 7}}], "text": "[REDACTED]", "z": True}
    source.write_bytes(gzip.compress(b'{"safe": true}'))
    assert not copy_json(source, target)
    assert source.read_bytes() == target.read_bytes()


def test_duplicate_click_launches_only_one_worker(completed_batch, monkeypatch):
    store, pid, rid, _ = completed_batch
    import os
    from types import SimpleNamespace
    launches = []
    monkeypatch.setattr(api, "launch_detached_worker", lambda **kwargs: launches.append(kwargs) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(api, "worker_liveness", lambda *a, **k: SimpleNamespace(status="alive"))
    first = api.prepare_report(store, pid, rid)
    second = api.prepare_report(store, pid, rid)
    assert first["attempt_id"] == second["attempt_id"]
    assert len(launches) == 1


def test_large_pathway_csv_and_large_candidate_integers(tmp_path):
    path = tmp_path / "large.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["id", "pathways"]); writer.writerow(["1", "x" * 300_000])
    assert len(next(csv_rows(path))["pathways"]) == 300_000
    source = tmp_path / "large.json"
    source.write_text(json.dumps({"candidate_count": 10**40, "ratio": .25}))
    values = dict(selected_values(source, lambda prefix: prefix in {"candidate_count", "ratio"}))
    assert values == {"candidate_count": 10**40, "ratio": .25}
    target = tmp_path / "copy.json"
    assert not copy_json(source, target)
    assert target.read_bytes() == source.read_bytes()


def test_missing_historical_child_keeps_density_and_requested_parameters(completed_batch, tmp_path):
    _, pid, rid, builder = completed_batch
    catalog = discover(builder, pid, rid)
    child = catalog["orders"][0]["directory"]
    child.rename(child.with_name(child.name + "_unavailable"))
    catalog = discover(builder, pid, rid)
    model = build_model(catalog, tmp_path / "partial", pid, "Historical")
    assert len(model["density"]) == 2
    assert any("historical child-run diagnostics" in gap for gap in model["gaps"])
    citizen = next(row for row in model["density"] if row["agent_type"] == "Citizen")
    assert citizen["density_percent"] == pytest.approx(100 / 3)
    assert "Sampling budget: 10" in citizen["parameters"]


def test_stale_sources_and_interrupted_report_can_be_retried(completed_batch, monkeypatch):
    from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
    from pre_simulation.pathway_builder.reporting import REPORT_VERSION
    from pre_simulation.pathway_builder.reporting.source import stamp
    from types import SimpleNamespace
    store, pid, rid, builder = completed_batch
    directory = api.report_directory(store, pid, rid); directory.mkdir(parents=True)
    source = builder / "runs" / rid / "events.jsonl"
    archive = directory / "test.zip"; archive.write_bytes(b"test")
    state = {"status": "completed", "version": REPORT_VERSION, "archive_path": str(archive),
             "sources": [{"path": str(source), "stamp": stamp(source)}]}
    atomic_write_json(directory / "state.json", state)
    assert api.report_status(store, pid, rid)["status"] == "completed"
    with source.open("a") as output:
        output.write('{}\n')
    assert api.report_status(store, pid, rid)["status"] == "stale"
    state.update(status="running", attempt_id="attempt", worker_identity={"run_id": rid, "worker_instance_id": "a", "pid": 99999,
                                                                          "process_create_time": 1, "host_boot_time": 1})
    atomic_write_json(directory / "state.json", state)
    monkeypatch.setattr(api, "worker_liveness", lambda *a, **k: SimpleNamespace(status="dead"))
    assert api.report_status(store, pid, rid)["status"] == "failed"


def test_download_marks_same_size_source_change_stale(completed_batch):
    import os
    from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
    from pre_simulation.pathway_builder.reporting import REPORT_VERSION
    from pre_simulation.pathway_builder.reporting.source import stamp, file_hash
    store, pid, rid, builder = completed_batch
    directory = api.report_directory(store, pid, rid); directory.mkdir(parents=True)
    source = builder / 'fingerprint_probe.json'; source.write_text('{"value":1}')
    archive = directory / 'test.zip'; archive.write_bytes(b'zip')
    original_stat = source.stat()
    state = {'status': 'completed', 'version': REPORT_VERSION, 'fingerprint': 'test',
             'archive_path': str(archive), 'archive_sha256': file_hash(archive),
             'sources': [{'path': str(source), 'stamp': stamp(source), 'sha256': file_hash(source)}]}
    atomic_write_json(directory / 'state.json', state)
    source.write_text('{"value":2}')
    os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    with pytest.raises(ValueError, match='saved source changed'):
        api.read_archive(store, pid, rid, 'test')
    assert api.report_status(store, pid, rid)['status'] == 'stale'


def test_projection_keeps_order_and_excludes_profile_metadata():
    from pre_simulation.pathway_builder.algorithms.variable_graph import build_variable_projection
    from pre_simulation.shared.contracts.profile_variable_contract import flattened_profile_variable_names
    variables = flattened_profile_variable_names(dict.fromkeys(['b', 'id', 'a', 'agent_type', 'isolated']))
    graph = build_variable_projection([edge('id', 'b'), edge('a', 'b')], variables)
    assert list(graph.nodes) == ['b', 'a', 'isolated']
    assert connection_density([edge('id', 'b'), edge('a', 'b')], list(graph.nodes))['density_percent'] == pytest.approx(100 / 3)


def test_approximate_boot_clock_does_not_abandon_matching_worker(completed_batch, monkeypatch):
    from types import SimpleNamespace
    from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
    store, pid, rid, _ = completed_batch
    directory = api.report_directory(store, pid, rid); directory.mkdir(parents=True)
    state = {'status': 'running', 'attempt_id': 'live', 'worker_identity': {
        'run_id': rid, 'worker_instance_id': 'live', 'pid': 12345,
        'process_create_time': 100, 'host_boot_time': 10}}
    atomic_write_json(directory / 'state.json', state)
    monkeypatch.setattr(api, 'worker_liveness', lambda *a, **k: SimpleNamespace(status='dead', reason='host_boot_time_mismatch'))
    process = SimpleNamespace(cmdline=lambda: ['python', '-m', api.MODULE, '--run-dir', str(directory)],
                              create_time=lambda: 100, is_running=lambda: True, status=lambda: 'running')
    monkeypatch.setattr(api.psutil, 'Process', lambda pid: process)
    assert api.report_status(store, pid, rid)['status'] == 'running'
