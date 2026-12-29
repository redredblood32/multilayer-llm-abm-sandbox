"""Published result downloads preserve bytes and project/run identity."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from pre_simulation.profile_builder.storage import result_download as downloads
from pre_simulation.shared.project_manager import ArtifactInput, PreSimulationProjectStore


RUN_ID = "run_download_test"


def publish(store, project_id, *, run_id=RUN_ID, mmr=False, omit=None, batch_status="completed"):
    artifacts = {}
    for key in downloads.ARTIFACT_DESCRIPTIONS:
        if key == omit or (key == "stage1_mmr_comparison_csv" and not mmr):
            continue
        if key in {"batch_result", "agent_grounding_manifest"}:
            value = {"batch_run_id": run_id, "status": batch_status} if key == "batch_result" else {"run_id": run_id}
            artifacts[key] = ArtifactInput.json(f"output/{key}.json", value, artifact_type="json")
        else:
            name = "profile_builder_report.docx" if key == "profile_builder_report" else f"{key.removesuffix('_csv')}.csv"
            data = b"step,weight_age_young\n1,0.75\n2,1.25\n" if key == "parameter_history_csv" else f"{key},{run_id}\n".encode()
            artifacts[key] = ArtifactInput(f"output/{name}", artifact_type="docx" if key == "profile_builder_report" else "csv", content=data)
    return store.publish(project_id, "profile_builder", artifacts, source={"run_id": run_id})


@pytest.fixture
def completed(tmp_path):
    store = PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    project = store.create_project("Bushfire Warning Study – Δ")
    publication = publish(store, project.project_id)
    return store, project, publication


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("mmr", [False, True])
def test_archive_includes_exact_published_bytes_and_project_readme(completed, mmr):
    store, project, _ = completed
    publication = publish(store, project.project_id, mmr=mmr)
    paths = store.builder_paths(project.project_id, "profile_builder")
    (paths.output_dir / "stale.csv").write_text("not part of this run")
    (paths.output_dir / "stage1_mmr_comparison.csv").write_text("stale MMR") if not mmr else None
    before = snapshot(store.root_dir)
    info = downloads.prepare_profile_result_download(store, project.project_id, run_id=RUN_ID)
    name, data = downloads.build_profile_result_archive(store, project.project_id, RUN_ID, publication.publication_fingerprint)
    assert name == f"{RUN_ID}_profile_builder_results.zip"
    with ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {f"{RUN_ID}/README.txt", *(f"{RUN_ID}/{item.path.name}" for item in info.artifacts)}
        for item in info.artifacts:
            content = archive.read(f"{RUN_ID}/{item.path.name}")
            assert content == item.path.read_bytes()
            assert hashlib.sha256(content).hexdigest() == item.checksum
        readme = archive.read(f"{RUN_ID}/README.txt").decode("utf-8")
        for text in (project.name, project.project_id, RUN_ID, "weight_*", "parameter_history.csv", "order_id", "agent_type"):
            assert text in readme
        assert (f"{RUN_ID}/stage1_mmr_comparison.csv" in archive.namelist()) is mmr
        metadata = gzip.decompress(archive.read(f"{RUN_ID}/batch_result.json.gz"))
        assert json.loads(metadata)["batch_run_id"] == RUN_ID
    assert snapshot(store.root_dir) == before


def test_preparation_is_lazy_and_reads_no_large_artifact_bytes(completed, monkeypatch):
    store, project, _ = completed
    monkeypatch.setattr(downloads, "_read_verified_artifact", lambda *args: pytest.fail("Preparation read result content"))
    assert downloads.prepare_profile_result_download(store, project.project_id).run_id == RUN_ID


@pytest.mark.parametrize("failure", ["missing", "changed", "incomplete", "wrong_run", "wrong_fingerprint", "failed_metadata"])
def test_invalid_or_incomplete_downloads_are_rejected(completed, failure):
    store, project, publication = completed
    paths = store.builder_paths(project.project_id, "profile_builder")
    run_id, fingerprint = RUN_ID, publication.publication_fingerprint
    if failure == "missing":
        (paths.output_dir / "profiles.csv").unlink()
    elif failure == "changed":
        (paths.output_dir / "parameter_history.csv").write_text("corrupted")
    elif failure == "incomplete":
        publication = publish(store, project.project_id, omit="profile_builder_report")
        fingerprint = publication.publication_fingerprint
    elif failure == "wrong_run":
        run_id = "run_another"
    elif failure == "wrong_fingerprint":
        fingerprint = "0" * 64
    else:
        publication = publish(store, project.project_id, batch_status="failed")
        fingerprint = publication.publication_fingerprint
    with pytest.raises(downloads.ProfileResultDownloadError):
        downloads.build_profile_result_archive(store, project.project_id, run_id, fingerprint)


@pytest.mark.parametrize("status", ["queued", "starting", "running", "waiting", "failed", "cancelled"])
def test_active_noncompleted_run_never_downloads_a_previous_publication(completed, status):
    store, project, publication = completed
    paths = store.builder_paths(project.project_id, "profile_builder")
    active = paths.builder_dir / "runtime" / "active_run.json"
    active.parent.mkdir(exist_ok=True)
    active.write_text(json.dumps({"run_id": RUN_ID}))
    state = paths.runs_dir / RUN_ID / "state.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"status": status}))
    with pytest.raises(downloads.ProfileResultNotReadyError):
        downloads.build_profile_result_archive(store, project.project_id, RUN_ID, publication.publication_fingerprint)


def test_new_project_or_run_cannot_reuse_old_download_identity(completed):
    store, project, publication = completed
    other = store.create_project("Another study")
    publish(store, other.project_id, run_id="run_another_project")
    with pytest.raises(downloads.ProfileResultNotReadyError):
        downloads.build_profile_result_archive(store, other.project_id, RUN_ID, publication.publication_fingerprint)
    publish(store, project.project_id, run_id="run_new")
    with pytest.raises(downloads.ProfileResultNotReadyError):
        downloads.build_profile_result_archive(store, project.project_id, RUN_ID, publication.publication_fingerprint)


def test_publication_changed_during_archive_construction_is_rejected(completed, monkeypatch):
    store, project, publication = completed
    read = downloads._read_verified_artifact
    final_key = downloads.prepare_profile_result_download(store, project.project_id).artifacts[-1].key
    def replace_after_read(item):
        content = read(item)
        if item.key == final_key:
            publish(store, project.project_id, run_id="run_new")
        return content
    monkeypatch.setattr(downloads, "_read_verified_artifact", replace_after_read)
    with pytest.raises(downloads.ProfileResultNotReadyError):
        downloads.build_profile_result_archive(store, project.project_id, RUN_ID, publication.publication_fingerprint)


def test_no_publication_has_no_download(completed):
    store, _, _ = completed
    project = store.create_project("No completed run")
    assert downloads.prepare_profile_result_download(store, project.project_id) is None


def test_edited_report_uses_only_exact_hash_original_without_rewriting_files(completed, monkeypatch, tmp_path):
    store, project, publication = completed
    paths = store.builder_paths(project.project_id, "profile_builder")
    original = (paths.output_dir / "profile_builder_report.docx").read_bytes()
    module = tmp_path / "storage" / "result_download.py"
    monkeypatch.setattr(downloads, "__file__", str(module))
    saved = module.parent / f"{RUN_ID}_output" / "profile_builder_report.docx"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(original)
    result_path = paths.runs_dir / RUN_ID / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps({
        "run_id": RUN_ID, "status": "completed",
        "publication": {"fingerprint": publication.publication_fingerprint},
        "paths": {"profile_builder_report_docx": str(saved)},
    }))
    (paths.output_dir / "profile_builder_report.docx").write_bytes(b"edited report")
    before = snapshot(store.root_dir)
    _, content = downloads.build_profile_result_archive(store, project.project_id, RUN_ID, publication.publication_fingerprint)
    assert ZipFile(io.BytesIO(content)).read(f"{RUN_ID}/profile_builder_report.docx") == original
    assert snapshot(store.root_dir) == before
    saved.write_bytes(b"also changed")
    with pytest.raises(downloads.ProfileResultDownloadError):
        downloads.build_profile_result_archive(store, project.project_id, RUN_ID, publication.publication_fingerprint)


def test_legacy_json_reference_preserves_gzip_bytes_and_verifies_logical_checksum(completed):
    from pre_simulation.shared.project_manager.models import _fingerprint
    store, project, _ = completed
    paths = store.builder_paths(project.project_id, "profile_builder")
    payload = json.loads(paths.publication_file.read_text())
    reference = payload["artifacts"]["batch_result"]
    content = (paths.builder_dir / reference["path"]).read_bytes()
    reference["path"] = "output/batch_result.json"
    reference["sha256"] = hashlib.sha256(gzip.decompress(content)).hexdigest()
    payload.pop("publication_fingerprint")
    payload["publication_fingerprint"] = _fingerprint(payload)
    paths.publication_file.write_text(json.dumps(payload))
    name, data = downloads.build_profile_result_archive(store, project.project_id, RUN_ID, payload["publication_fingerprint"])
    assert ZipFile(io.BytesIO(data)).read(f"{RUN_ID}/batch_result.json.gz") == content


def test_missing_json_file_produces_a_download_error(completed):
    store, project, _ = completed
    (store.builder_paths(project.project_id, "profile_builder").output_dir / "batch_result.json.gz").unlink()
    with pytest.raises(downloads.ProfileResultDownloadError):
        downloads.prepare_profile_result_download(store, project.project_id)


def test_starting_another_run_invalidates_previously_prepared_download(completed):
    store, project, publication = completed
    paths = store.builder_paths(project.project_id, "profile_builder")
    active = paths.builder_dir / "runtime" / "active_run.json"
    active.parent.mkdir(exist_ok=True)
    active.write_text(json.dumps({"run_id": "run_new"}))
    with pytest.raises(downloads.ProfileResultNotReadyError):
        downloads.build_profile_result_archive(store, project.project_id, RUN_ID, publication.publication_fingerprint)


def test_invalid_publication_metadata_shows_a_concise_error(completed):
    store, project, _ = completed
    store.builder_paths(project.project_id, "profile_builder").publication_file.write_text("[]")
    with pytest.raises(downloads.ProfileResultDownloadError, match="could not be read"):
        downloads.prepare_profile_result_download(store, project.project_id)


def app_for(store, project, *, layout="batch", status="complete"):
    from streamlit.testing.v1 import AppTest
    source = f'''
import streamlit as st
from pre_simulation.profile_builder import ui
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.project_manager.session import STORE_KEY, ACTIVE_PROJECT_ID_KEY
st.session_state[STORE_KEY] = PreSimulationProjectStore({str(store.root_dir)!r})
selected = st.selectbox("Fixture project", {list(p.project_id for p in store.list_projects())!r}, index={list(p.project_id for p in store.list_projects()).index(project.project_id)})
st.session_state[ACTIVE_PROJECT_ID_KEY] = selected
st.session_state.profile_run_status = {status!r}
st.session_state.run_in_progress = {status == 'running'!r}
if {layout!r} == "batch":
    st.session_state.run_result_payload = {{"schema_version": "profile_headless_result.v1", "run_id": {RUN_ID!r}, "status": "completed", "batch": {{"schema_version": "profile_sampler_batch_result.v1", "status": "completed", "canonical_ready": True, "orders": []}}}}
    st.session_state.batch_result_paths = {{"published": True}}
elif {layout!r} == "single":
    st.session_state.run_result_payload = {{"run_id": {RUN_ID!r}, "profiles": [], "fit_metrics": {{"e_inf": 0, "e_1": 0}}}}
else:
    st.session_state.run_result_payload = None
ui.render_final_result_section()
'''
    return AppTest.from_string(source).run(timeout=30)


def publish_pool(store, project_id):
    from pre_simulation.profile_builder.storage.stage1_results import candidate_records, candidate_csv_bytes, pool_payload
    publication = store.load_publication(project_id, "profile_builder")
    paths = store.builder_paths(project_id, "profile_builder")
    artifacts = {key: ArtifactInput.file(ref["path"], paths.builder_dir / ref["path"], artifact_type=ref["artifact_type"])
                 for key, ref in publication.artifacts.items()}
    candidates = []
    for index, (order, agent_type) in enumerate((("O1", "citizen"), ("O2", "worker"))):
        candidates.extend(candidate_records(
            [{"path": [value], "narrative": {}, "raw_response": "original", "step_accepted": i} for i, value in enumerate(("young", "old"))],
            ["age"], [0], batch_run_id=RUN_ID, child_run_id=RUN_ID + "__" + order.lower(), order_id=order, agent_type=agent_type,
            first_profile_id=index,
        ))
    artifacts["stage1_profiles_csv"] = ArtifactInput("output/stage1_profiles.csv", artifact_type="csv", content=candidate_csv_bytes(candidates))
    artifacts["stage1_profiles_json"] = ArtifactInput.json("output/stage1_profiles.json", pool_payload(RUN_ID, candidates))
    return store.publish(project_id, "profile_builder", artifacts, source={"run_id": RUN_ID}, summary={"stage1_pool_available": True})


@pytest.mark.parametrize("layout", ["batch", "single", "reopened"])
def test_stage1_pool_in_every_completed_layout_filters_without_changing_results(completed, layout):
    store, project, _ = completed
    publish_pool(store, project.project_id)
    before = snapshot(store.root_dir)
    app = app_for(store, project, layout=layout)
    assert not app.exception
    assert any(heading.value == "Stage 1 candidate pool" for heading in app.subheader)
    assert not any("Stage 1 candidate pool" in expander.label for expander in app.expander)
    assert not any(widget.label == "Candidate details" for widget in app.selectbox)
    assert not app.json and not app.code
    assert not any(any(text in caption.value for text in (
        "All accepted candidates before", "Recovered categorical pool", "Showing ",
    )) for caption in app.caption)
    table = lambda: next(frame.value for frame in app.dataframe if "candidate_id" in frame.value.columns)
    assert len(table()) == 4
    next(widget for widget in app.selectbox if widget.label == "Final selection").set_value("Not selected").run()
    assert not app.exception and len(table()) == 2
    next(widget for widget in app.multiselect if widget.label == "Order").set_value(["O1"]).run()
    assert not app.exception and len(table()) == 1
    next(widget for widget in app.multiselect if widget.label == "Agent type").set_value(["worker"]).run()
    assert not app.exception and len(table()) == 0
    next(widget for widget in app.multiselect if widget.label == "Order").set_value([]).run()
    next(widget for widget in app.multiselect if widget.label == "Agent type").set_value([]).run()
    next(widget for widget in app.selectbox if widget.label == "Final selection").set_value("All candidates").run()
    assert not app.exception and len(table()) == 4
    assert len(app.get("download_button")) == 1
    assert snapshot(store.root_dir) == before


@pytest.mark.parametrize("status", ["running", "waiting", "failed", "cancelled"])
def test_stage1_pool_hidden_until_whole_run_is_completed(completed, status):
    store, project, _ = completed
    publish_pool(store, project.project_id)
    app = app_for(store, project, status=status)
    assert not app.exception
    assert not any(heading.value == "Stage 1 candidate pool" for heading in app.subheader)


def test_stage1_filter_state_is_isolated_by_project(completed):
    store, project, _ = completed
    publish_pool(store, project.project_id)
    other = store.create_project("Other pool")
    publish(store, other.project_id)
    publish_pool(store, other.project_id)
    app = app_for(store, project, layout="reopened")
    selection = next(widget for widget in app.selectbox if widget.label == "Final selection")
    first_key = selection.key
    selection.set_value("Not selected").run()
    app.selectbox[0].set_value(other.project_id).run()
    selected = next(widget for widget in app.selectbox if widget.label == "Final selection")
    assert selected.key != first_key and selected.value == "All candidates"


@pytest.mark.parametrize("layout", ["batch", "single", "reopened"])
def test_completed_layouts_display_one_real_download_at_the_bottom(completed, layout):
    store, project, _ = completed
    app = app_for(store, project, layout=layout)
    assert not app.exception
    buttons = app.get("download_button")
    assert len(buttons) == 1
    assert buttons[0].label == "Download result"
    assert buttons[0].proto.deferred_file_id
    assert not [button for button in app.button if button.label == "Export result package"]
    assert "profile_result_download:" in buttons[0].proto.id
    app.run()
    assert not app.exception and len(app.get("download_button")) == 1


@pytest.mark.parametrize("status", ["running", "waiting", "queued", "starting", "failed", "cancelled"])
def test_incomplete_layouts_hide_download_despite_older_published_results(completed, status):
    store, project, _ = completed
    app = app_for(store, project, status=status)
    assert not app.exception
    assert not app.get("download_button")


def test_missing_artifact_shows_concise_error_instead_of_download(completed):
    store, project, _ = completed
    (store.builder_paths(project.project_id, "profile_builder").output_dir / "profiles.csv").unlink()
    app = app_for(store, project)
    assert not app.exception and not app.get("download_button")
    assert any("Result download unavailable" in error.value for error in app.error)


def test_project_switch_uses_a_different_publication_key(completed):
    store, project, _ = completed
    other = store.create_project("A different study")
    publish(store, other.project_id, run_id=RUN_ID)
    app = app_for(store, project, layout="reopened")
    key = app.get("download_button")[0].proto.id
    app.selectbox[0].set_value(other.project_id).run()
    assert not app.exception
    assert app.get("download_button")[0].proto.id != key
    app.selectbox[0].set_value("1").run()
    assert not app.get("download_button")


def test_button_builds_lazily_without_using_session_state_at_download_time(completed, monkeypatch):
    from pre_simulation.profile_builder import ui
    store, project, publication = completed
    result = downloads.prepare_profile_result_download(store, project.project_id)
    captured = {}
    calls = []
    real_build = downloads.build_profile_result_archive
    def build(*args):
        calls.append(args)
        return real_build(*args)
    monkeypatch.setattr(ui, "get_pre_simulation_project_store", lambda state: store)
    monkeypatch.setattr(ui, "build_profile_result_archive", build)
    monkeypatch.setattr(ui.st, "download_button", lambda label, **kwargs: captured.update(label=label, **kwargs))
    ui._render_profile_result_download(result, None)
    assert not calls and callable(captured["data"])
    assert captured["file_name"] == result.file_name and captured["on_click"] == "ignore"
    assert captured["mime"] == "application/zip"
    before = snapshot(store.root_dir)
    content = captured["data"]()
    assert calls == [(store, project.project_id, RUN_ID, publication.publication_fingerprint, "")]
    assert ZipFile(io.BytesIO(content)).testzip() is None
    assert snapshot(store.root_dir) == before
