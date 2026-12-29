from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest

from pre_simulation.shared.project_manager import sidebar
from pre_simulation.shared.project_manager.models import (
    ArtifactInput,
    PreSimulationProjectError,
    PreSimulationProjectStore,
)
from shared_json_io import load_json as load_stored_json
import pre_simulation.shared.project_manager.models as project_models


class _FakeStreamlit:
    def __init__(self, *, confirmation: str = "", click_key: str = "") -> None:
        self.confirmation = confirmation
        self.click_key = click_key
        self.session_state: dict[str, object] = {}
        self.buttons: list[dict[str, object]] = []
        self.captions: list[str] = []
        self.errors: list[str] = []
        self.expanders: list[str] = []
        self.rerun_count = 0

    def error(self, value) -> None:
        self.errors.append(str(value))

    def text_input(self, _label, **_kwargs) -> str:
        return self.confirmation

    def columns(self, count):
        return [nullcontext() for _ in range(count)]

    def button(self, label, **kwargs) -> bool:
        record = {"label": label, **kwargs}
        self.buttons.append(record)
        return bool(
            kwargs.get("key") == self.click_key and not kwargs.get("disabled", False)
        )

    def expander(self, label, **_kwargs):
        self.expanders.append(str(label))
        return nullcontext()

    def caption(self, value) -> None:
        self.captions.append(str(value))

    def rerun(self) -> None:
        self.rerun_count += 1


def _trashed_project(tmp_path):
    store = PreSimulationProjectStore(tmp_path / "projects")
    store.ensure_default_project()
    project = store.create_project("Disposable project")
    sentinel = (
        store.builder_paths(project.project_id, "pathway_builder").diagnostics_dir
        / "nested"
        / "sentinel.txt"
    )
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("remove me", encoding="utf-8")
    store.trash_project(project.project_id)
    return store, store.load_project(project.project_id, trashed=True)


def test_purge_removes_the_complete_trashed_project_and_never_recycles_default(
    tmp_path,
) -> None:
    store, project = _trashed_project(tmp_path)
    trashed_dir = store.project_dir(project.project_id, trashed=True)
    assert (trashed_dir / "pathway_builder_2" / "diagnostics" / "nested" / "sentinel.txt").is_file()

    store.purge_project(project.project_id)

    assert not trashed_dir.exists()
    assert project.project_id not in {
        item.project_id for item in store.list_projects(include_trashed=True)
    }
    assert store.create_project("Replacement project").project_id == "3"
    with pytest.raises(PreSimulationProjectError, match="cannot be deleted"):
        store.purge_project("1")


def test_trash_renders_restore_and_delete_forever_actions(tmp_path, monkeypatch) -> None:
    store, project = _trashed_project(tmp_path)
    fake_st = _FakeStreamlit(click_key=f"pre_simulation:purge:{project.project_id}")
    selected: list[str] = []
    monkeypatch.setattr(sidebar, "st", fake_st)
    monkeypatch.setattr(
        sidebar,
        "_purge_project",
        lambda _store, selected_project: selected.append(selected_project.project_id),
    )

    sidebar._render_trash(store, execution_locked=False)

    assert fake_st.expanders == ["Trash (1)"]
    assert [button["label"] for button in fake_st.buttons] == [
        "Restore",
        "Delete forever",
    ]
    assert selected == [project.project_id]

    selected.clear()
    locked_st = _FakeStreamlit(click_key=f"pre_simulation:purge:{project.project_id}")
    monkeypatch.setattr(sidebar, "st", locked_st)
    sidebar._render_trash(store, execution_locked=True)
    assert all(button["disabled"] for button in locked_st.buttons)
    assert selected == []


@pytest.mark.parametrize("wrong_confirmation", ["delete", " DELETE "])
def test_permanent_delete_requires_exact_confirmation(
    tmp_path, monkeypatch, wrong_confirmation
) -> None:
    store, project = _trashed_project(tmp_path)
    wrapped_dialog = sidebar._purge_project.__wrapped__

    unconfirmed = _FakeStreamlit(
        confirmation=wrong_confirmation,
        click_key=f"pre_simulation:purge_confirm:{project.project_id}",
    )
    monkeypatch.setattr(sidebar, "st", unconfirmed)
    wrapped_dialog(store, project)
    confirm_button = next(
        button for button in unconfirmed.buttons if button["label"] == "Delete forever"
    )
    assert confirm_button["disabled"] is True
    assert store.project_dir(project.project_id, trashed=True).is_dir()

    confirmed = _FakeStreamlit(
        confirmation="DELETE",
        click_key=f"pre_simulation:purge_confirm:{project.project_id}",
    )
    monkeypatch.setattr(sidebar, "st", confirmed)
    wrapped_dialog(store, project)

    assert not store.project_dir(project.project_id, trashed=True).exists()
    assert confirmed.session_state[sidebar.NOTICE_KEY] == (
        "Permanently deleted Disposable project."
    )
    assert confirmed.rerun_count == 1


def test_permanent_delete_error_keeps_project_in_trash(tmp_path, monkeypatch) -> None:
    store, project = _trashed_project(tmp_path)

    def fail(_project_id: str) -> None:
        raise PreSimulationProjectError("Injected purge failure")

    monkeypatch.setattr(store, "purge_project", fail)
    fake_st = _FakeStreamlit(
        confirmation="DELETE",
        click_key=f"pre_simulation:purge_confirm:{project.project_id}",
    )
    monkeypatch.setattr(sidebar, "st", fake_st)

    sidebar._purge_project.__wrapped__(store, project)

    assert store.project_dir(project.project_id, trashed=True).is_dir()
    assert fake_st.errors[-1] == "Injected purge failure"
    assert sidebar.NOTICE_KEY not in fake_st.session_state
    assert fake_st.rerun_count == 0


def test_publication_streams_json_file_to_gzip_and_keeps_control_plain(
    tmp_path, monkeypatch
) -> None:
    store = PreSimulationProjectStore(tmp_path / "projects")
    project = store.ensure_default_project()
    source = tmp_path / "large-result.json"
    source.write_text('{"values":[' + ",".join(["1"] * 10_000) + "]}\n")

    def forbid_read_bytes(_path):
        raise AssertionError("publication must not buffer source files with read_bytes")

    monkeypatch.setattr(type(source), "read_bytes", forbid_read_bytes)
    publication = store.publish(
        project.project_id,
        "profile_builder",
        {
            "result": ArtifactInput.file(
                "output/result.json", source, artifact_type="profile_result"
            )
        },
    )

    reference = publication.artifacts["result"]
    assert reference["path"] == "output/result.json.gz"
    stored_path = store.publication_artifact_path(
        project.project_id, "profile_builder", "result"
    )
    assert stored_path.name == "result.json.gz"
    assert load_stored_json(stored_path, expected_type=dict)["values"][:2] == [1, 1]
    paths = store.builder_paths(project.project_id, "profile_builder")
    assert paths.publication_file.is_file()
    assert paths.checkpoint_file.is_file()
    assert not Path(str(paths.publication_file) + ".gz").exists()


def test_failed_publication_restores_prior_artifact_from_disk(
    tmp_path, monkeypatch
) -> None:
    store = PreSimulationProjectStore(tmp_path / "projects")
    project = store.ensure_default_project()
    store.publish(
        project.project_id,
        "profile_builder",
        {"result": ArtifactInput.json("output/result.json", {"revision": 1})},
    )
    original_write = project_models._atomic_write

    def fail_manifest(path, content):
        if path.name == "publication.json":
            raise OSError("injected manifest failure")
        return original_write(path, content)

    monkeypatch.setattr(project_models, "_atomic_write", fail_manifest)
    with pytest.raises(OSError, match="injected manifest failure"):
        store.publish(
            project.project_id,
            "profile_builder",
            {"result": ArtifactInput.json("output/result.json", {"revision": 2})},
        )

    restored = store.load_publication(
        project.project_id, "profile_builder", validate_artifacts=True
    )
    assert restored is not None and restored.revision == 1
    assert load_stored_json(
        store.publication_artifact_path(
            project.project_id, "profile_builder", "result"
        )
    ) == {"revision": 1}
