"""Packaging invariants and offline smoke checks."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "launcher"))
from common import APPS, environment, interpreter


def test_manifest_is_complete_and_matches():
    names = set()
    for line in (ROOT / "launcher/files.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert path not in names and (ROOT / path).resolve().is_relative_to(ROOT)
        names.add(path)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    for app, (_, entry, _) in APPS.items():
        assert f"{app}/{entry}" in names
        assert f"{app}/requirements.txt" in names
    assert "reflection_engine/emergence_mock/dashboard/views/evidence_navigation.js" in names
    assert "sim/simulation_engine/interface_designs/interface_v0.0004_1.py" in names


def test_local_runtime_paths_are_isolated(tmp_path):
    build = tmp_path / "Test build"
    data = tmp_path / "Test data"
    for app in APPS:
        env = environment(build, data, app)
        assert interpreter(build, app).is_relative_to(build)
        for name in ["PRE_SIMULATION_PROJECT_ROOT", "SIMULATION_ARTIFACT_RUNTIME_ROOT",
                     "SIMULATION_CONTINUATION_STORE_ROOT"]:
            assert Path(env[name]).is_relative_to(data)


def test_signal_contracts_match():
    contracts = ROOT / "sim/simulation_engine/contracts/reflection_signals_v2"
    copies = ROOT / "reflection_engine/contracts/reflection_signals_v2"
    assert len(list(contracts.glob("*.json"))) >= 6
    assert {p.name for p in contracts.glob("*.json")} == {p.name for p in copies.glob("*.json")}
    for p in contracts.glob("*.json"):
        assert json.loads(p.read_bytes()) == json.loads((copies / p.name).read_bytes())
