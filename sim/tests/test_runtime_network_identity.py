"""Runtime-only identity validation; graph builders may still stage placeholders."""
from copy import deepcopy

import pytest

from simulation_engine.runtime.simulation_engine_v1_active_dev import (
    RuntimeNetworkIdentityError, network, processor,
)
from test_network_lifecycle_visibility import _SnapshotElement, _add_edge, _connected_ids
from test_lifecycle_execution_budget_finalization import (
    _minimal_plan, _managed_runtime, _valid_action_result,
    _flat_dispatch, _conditional_dispatch,
)


def _runtime_network():
    owner = processor(_minimal_plan("identity-test"), llm=lambda _: {})
    owner._materialize_network()
    return owner, owner.network_obj


@pytest.mark.parametrize("defect", ["missing", "placeholder", "typed", "object_id", "numeric_alias"])
def test_invalid_graph_identity_rejects_entire_publication(defect):
    owner, net = _runtime_network()
    a = _SnapshotElement("a", active=True)
    b = _SnapshotElement("b", active=True)
    owner.elements = {"a": a, "b": b}
    owner._register_elements_to_network()
    _add_edge(net, layer_id=1, source_id="a", target_id="b")
    net.update_network_snapshot()
    before = deepcopy((net.network_snapshot, net.snapshot_index, net.routing_index,
                       net.snapshot_version, a.network_updates, b.network_updates))
    target = "2" if defect == "typed" else 2 if defect == "numeric_alias" else "bad"
    _add_edge(net, layer_id=7, source_id="b", target_id=target)
    if defect == "missing":
        del net.elements_container[target]
    elif defect == "typed":
        owner.elements[2] = _SnapshotElement(2, active=False)
        owner._register_elements_to_network()
        assert net.elements_container["2"] is None
    elif defect == "object_id":
        net.elements_container[target] = _SnapshotElement("different", active=False)
    elif defect == "numeric_alias":
        del net.elements_container[target]
        net.elements_container[2.0] = _SnapshotElement(2, active=False)
    with pytest.raises(RuntimeNetworkIdentityError) as error:
        net.update_network_snapshot()
    assert f"{target!r} ({type(target).__name__})" in str(error.value)
    assert "layer 7" in str(error.value)
    assert (net.network_snapshot, net.snapshot_index, net.routing_index,
            net.snapshot_version, a.network_updates, b.network_updates) == before


def test_exact_integer_and_string_identities_remain_distinct():
    owner, net = _runtime_network()
    owner.elements = {key: _SnapshotElement(key, active=key != 2) for key in ("a", 2, "2")}
    owner._register_elements_to_network()
    for target in (2, "2"):
        _add_edge(net, layer_id=1, source_id="a", target_id=target)
    net.update_network_snapshot()
    assert _connected_ids(net.snapshot_index["a"]) == ["2"]
    assert net.routing_index["a"] == ("2",)
    owner.elements[2].element_active = True
    net.update_network_snapshot()
    assert {(type(value), value) for value in net.routing_index["a"]} == {(int, 2), (str, "2")}


def test_standalone_graph_preview_still_accepts_placeholders():
    net = network()
    _add_edge(net, layer_id=1, source_id="a", target_id="b")
    net.update_network_snapshot()
    assert _connected_ids(net.snapshot_index["a"]) == ["b"]


@pytest.mark.parametrize("dispatch", [_flat_dispatch, _conditional_dispatch])
@pytest.mark.parametrize("action_fails", [False, True])
def test_identity_failure_during_finalization_is_fatal_and_consumes_once(dispatch, action_fails):
    def action():
        if action_fails:
            raise RuntimeError("ordinary action failure")
        return _valid_action_result()
    owner, agent, lifecycle, remaining = _managed_runtime(
        run_id="fatal-finalization", budget=1, action=action,
    )
    owner._materialize_network()
    owner._register_elements_to_network()
    _add_edge(owner.network_obj, layer_id=1, source_id=agent.id, target_id="missing")
    with pytest.raises(RuntimeNetworkIdentityError):
        dispatch(owner, agent.id)
    assert remaining == [0]
    assert lifecycle.remaining_executions == 0
    assert agent.element_active is False


def test_snapshot_step_cannot_downgrade_identity_error_to_recoverable_failure():
    owner, net = _runtime_network()
    _add_edge(net, layer_id=1, source_id="a", target_id="missing")
    with pytest.raises(RuntimeNetworkIdentityError):
        owner._execute_step({"type": "network_snapshot", "step_id": "refresh"}, dp=1, tick=1, step_index=0)


@pytest.mark.parametrize("dispatch", [_flat_dispatch, _conditional_dispatch])
@pytest.mark.parametrize("source", ["action", "descendant"])
def test_fatal_identity_error_is_not_swallowed_or_finalized_twice(dispatch, source):
    def fail(**kwargs):
        raise RuntimeNetworkIdentityError("invalid descendant identity")
    owner, agent, lifecycle, remaining = _managed_runtime(
        run_id="fatal-dispatch", budget=2,
        action=fail if source == "action" else _valid_action_result,
    )
    if source == "descendant":
        owner._run_conditional_execution_after_element = fail
    with pytest.raises(RuntimeNetworkIdentityError):
        dispatch(owner, agent.id)
    assert remaining == [1]
    assert lifecycle.remaining_executions == 1


def test_valid_runtime_publication_matches_preview_with_directed_exposure():
    from test_exposure_runtime import _serialized_exposure

    results = []
    for strict in (False, True):
        _, net = _runtime_network()
        net._require_registered_elements = strict
        net.elements_container = {
            key: _SnapshotElement(key, active=True)
            for key in ("agent-1", "agent-2", "isolated")
        }
        for layer in (1, 2):
            net.network_object_landing({
                "layer_id": layer, "element_id": "agent-1", "element_type": "Agent",
                "element_connections": [{"element_id": "agent-2", "element_type": "Agent",
                                         "target_exposure": _serialized_exposure()}],
            })
        results.append(net.update_network_snapshot())
        assert _connected_ids(net.snapshot_index["agent-1"]) == ["agent-2"]
        assert net.snapshot_index["agent-1"]["connected_elements"][0]["attributes"]["age"] == 72
        assert net.routing_index["agent-2"] == ()
        assert net.snapshot_index["isolated"]["connected_elements"] == []
    assert results[0] == results[1]
