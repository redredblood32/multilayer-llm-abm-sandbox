"""Bootstrap barriers and network-lock commits preserve unrelated work."""
from copy import deepcopy

import pytest

from simulation_engine.interface_designs import workspace_session_state as workspace
from simulation_engine.interface_designs.artifact_adapter import clear_project_workspace


class RerunRequested(BaseException):
    pass


def rerun():
    raise RerunRequested()


def state():
    result = dict.fromkeys(workspace.REQUIRED_KEYS)
    result.update(is_network_locked=True, layer_=[{'nodes': ['agent']}],
        signaling_payload_batch=[{'old': 1}], llm_role_editor_drafts={'planner': {'tokens': 8192}},
        locked_abm_payload={'positions': [1, 2]}, locked_execution_plan={'flow': ['planner']},
        simulation_dashboard_view='LLM Models', preview_llm_role='agent.task_planner')
    workspace.finish_initialization(result)
    return result


def test_partial_fragment_promotes_once_then_gates_until_revalidation():
    current = state()
    del current['is_network_locked']
    before = deepcopy(current)
    with pytest.raises(RerunRequested):
        workspace.ensure_ready(current, rerun)
    # Simulate a full bootstrap preserving the uncertain lock.
    workspace.finish_initialization(current)
    assert workspace.ensure_ready(current, rerun) is False
    assert workspace.ensure_ready(current, rerun) is False
    assert all(current[key] == value for key, value in before.items())
    assert 'is_network_locked' not in current


@pytest.mark.parametrize('pending', workspace.PENDING_KEYS)
def test_pending_replacement_is_promoted_before_readiness(pending):
    current = state()
    current[pending] = {'intent': 1}
    with pytest.raises(RerunRequested):
        workspace.ensure_ready(current, rerun)
    assert current[pending] == {'intent': 1}
    assert workspace.ensure_ready(current, rerun) is False
    current.pop(pending)
    workspace.finish_initialization(current)
    assert workspace.ensure_ready(current, rerun) is True


def test_revalidation_changes_only_lock_and_signaling_payload():
    current = state()
    del current['is_network_locked']
    before = deepcopy(current)
    checks = []
    batch = [{'rebuilt': True}]
    assert workspace.recover_network_lock(current, require_idle=lambda: checks.append('idle'), build_payload=lambda: batch) == 1
    assert checks == ['idle', 'idle']
    assert current['is_network_locked'] is True
    assert current['signaling_payload_batch'] is batch
    assert {k: current[k] for k in before if k != 'signaling_payload_batch'} == {
        k: v for k, v in before.items() if k != 'signaling_payload_batch'}


@pytest.mark.parametrize('failure', ['active', 'unavailable', 'validation', 'ownership_changed'])
def test_failed_revalidation_has_no_configuration_mutation(failure):
    current = state()
    del current['is_network_locked']
    before = deepcopy(current)
    calls = []
    def idle():
        calls.append('idle')
        if failure in ('active', 'unavailable') or (failure == 'ownership_changed' and calls.count('idle') == 2):
            raise ValueError(failure)
    def build():
        calls.append('build')
        if failure == 'validation':
            raise ValueError(failure)
        return [{'new': 1}]
    with pytest.raises(ValueError):
        workspace.recover_network_lock(current, require_idle=idle, build_payload=build)
    assert current == before
    if failure in ('active', 'unavailable'):
        assert calls == ['idle']


def test_atomic_commit_rolls_back_if_state_write_fails():
    class FailingState(dict):
        fail = True
        def __setitem__(self, key, value):
            if key == 'is_network_locked' and self.fail:
                self.fail = False
                raise RuntimeError('write failed')
            super().__setitem__(key, value)
    current = FailingState(state())
    del current['is_network_locked']
    before = deepcopy(dict(current))
    with pytest.raises(RuntimeError):
        workspace.recover_network_lock(current, require_idle=lambda: None, build_payload=lambda: [{'new': 1}])
    assert current == before


def test_project_clear_discards_recovery_metadata_and_drafts():
    current = state()
    current[workspace.RECOVERY_ATTEMPT_KEY] = ('old',)
    current[workspace.RECOVERY_ERROR_KEY] = 'old error'
    clear_project_workspace(current)
    assert not any(k.startswith(workspace.PREFIX) for k in current)
    assert 'is_network_locked' not in current
    assert not workspace.has_existing_design(current)
