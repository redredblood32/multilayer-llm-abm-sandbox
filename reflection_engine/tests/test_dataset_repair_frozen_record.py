"""Continue uses the original frozen execution and coalesces duplicate clicks."""
from reflection_engine.tests.test_accepted_atomic_reuse import fixture


def test_continue_preserves_frozen_contract(tmp_path, monkeypatch):
    api, _, _, _ = fixture(tmp_path, monkeypatch)
    before = api.execution_store.load_frozen_input("donor")
    sequence = before["record"].payload["checkpoint_sequence"]
    handle = api.continue_execution("donor", expected_sequence=sequence)
    assert handle.execution_id == "donor"
    assert api.continue_execution("donor", expected_sequence=sequence) == handle
    assert api.execution_store.load_frozen_input("donor")["frozen"] == before["frozen"]
    assert len(list(api.base_dir.glob("run_*"))) == 1
