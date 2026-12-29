from __future__ import annotations

import gzip
import json
from pathlib import Path

from types import SimpleNamespace
from pre_simulation.profile_builder.storage.store import FileStore
from shared_json_io import load_json as load_stored_json


def test_profile_cache_is_gzip_backed_and_loaded_after_file_close(tmp_path: Path) -> None:
    store = FileStore(root_dir=tmp_path / "profile-store")

    stored_path = store.save_cache({})

    assert stored_path.name == "eval_cache.json.gz"
    assert not store.default_cache_path.exists()
    assert store.load_cache() == {}
    # A successful read leaves no expanded plaintext sibling behind.
    assert not store.default_cache_path.exists()


def test_profile_cache_migrates_valid_legacy_json_on_read(tmp_path: Path) -> None:
    store = FileStore(root_dir=tmp_path / "profile-store")
    store.default_cache_path.write_text('{"entries":[]}\n', encoding="utf-8")

    assert store.load_cache() == {}
    assert not store.default_cache_path.exists()
    assert Path(str(store.default_cache_path) + ".gz").is_file()


def test_profile_cache_save_replaces_legacy_plain_representation(tmp_path: Path) -> None:
    store = FileStore(root_dir=tmp_path / "profile-store")
    store.default_cache_path.write_text('{"entries":[]}\n', encoding="utf-8")

    stored_path = store.save_cache({})

    assert stored_path.is_file()
    assert not store.default_cache_path.exists()
    assert store.load_cache() == {}


def test_completed_profile_run_is_compressed(tmp_path: Path) -> None:
    # The active FileStore stores the full result in run.json.gz. The small
    # history summary is deliberately readable without decompressing the run.
    store = FileStore(root_dir=tmp_path / "profile-store")
    state = SimpleNamespace(
        run_id="run-1",
        config={"population": {"N": 1}},
        stage1_output=SimpleNamespace(profiles=[]),
    )
    run_id = store.save_run(state)
    run = store.runs_dir / run_id / "run.json.gz"
    assert run.is_file() and not run.with_suffix("").exists()
    assert load_stored_json(run, expected_type=dict)["run_id"] == "run-1"
    assert json.loads(gzip.decompress(run.read_bytes()))["config"] == state.config
    summary = json.loads((run.parent / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == run_id
    assert Path(summary["filepath"]) == run.resolve()
