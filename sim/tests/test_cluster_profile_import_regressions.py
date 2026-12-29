"""Regression cases for interrupted imports and drafts across panel remounts."""
from __future__ import annotations

import ast
from copy import deepcopy
from io import BytesIO
import logging
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import cluster_profile_csv as cpc
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from tests.test_element_settings_card_editor import AGENT_CARD_APP


@pytest.mark.parametrize('body,expected', [
    (b'a,b\n,\n', [{'a': None, 'b': None}]),
    (b'a\n""\n', [{'a': None}]),
    (b'a,b\n\n,\n1,2\n', [{'a': None, 'b': None}, {'a': 1, 'b': 2}]),
])
def test_explicit_empty_records_are_profiles(body, expected):
    assert cpc.parse_cluster_profile_csv(body) == expected


def test_empty_ragged_record_is_not_silently_skipped():
    with pytest.raises(cpc.ClusterProfileCsvError):
        cpc.parse_cluster_profile_csv(b'a,b,c\n,\n1,2,3\n')


def test_nested_nonfinite_error_identifies_column():
    with pytest.raises(cpc.ClusterProfileCsvError) as error:
        cpc.parse_cluster_profile_csv(b'value\n[1e999]\n')
    assert error.value.column == 'value'
    assert error.value.line == 2


def _interface_functions(session):
    """Exercise the real transaction functions without starting an app server."""
    source = Path(__file__).parents[1] / 'simulation_engine/interface_designs/interface_v0.0004_1.py'
    tree = ast.parse(source.read_text())
    names = {
        '_commit_topology_state_transaction', '_import_cluster_profiles_transaction',
        '_cluster_profile_import_blocker', '_simulation_worker_active',
        '_cluster_profile_import_receipts', '_cluster_profile_import_events',
        '_cluster_profile_uploader_key', '_on_cluster_profile_upload_change',
        '_ensure_active_run_id', '_process_pending_cluster_profile_import_events',
        '_queue_element_setup_feedback',
    }
    constants = {
        'PLOTLY_TOPOLOGY_STATE_KEY', 'ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY',
        'ELEMENT_SETTINGS_SAVE_RECEIPTS_KEY', 'ELEMENT_IDENTITY_SAVE_RECEIPTS_KEY',
        'ELEMENT_IDENTITY_DRAFTS_KEY',
        'CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY',
        'CLUSTER_PROFILE_IMPORT_EVENTS_KEY', 'ELEMENT_SETUP_FEEDBACK_QUEUE_KEY',
    }
    nodes = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in names
    ) or (
        isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants for target in node.targets
        )
    )]
    ns = dict(Any=Any, deepcopy=deepcopy, pte=pte, esc=esc, cpc=cpc,
              _rng=random, uuid4=uuid4, logger=logging.getLogger(__name__),
              st=SimpleNamespace(session_state=session))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), ns)
    return ns


def _session():
    topology = pte.TopologyEditorState()
    pte.add_layer(topology)
    cluster = pte.add_cluster(topology, agent_count=3)
    session = {
        'active_run_id': 'test-run',
        'interface_plotly_topology_state': topology,
        'agent_descriptors': deepcopy(topology.agent_descriptors),
        'layer_': deepcopy(topology.layer_),
        'element_settings_selected_element_id': cluster.id,
        'element_settings_selected_layer_idx': 0,
        'contract_editor_active_element_id': 'original-editor',
        esc.CARD_STATE_REGISTRY_KEY: {},
    }
    return session, cluster.id


def test_failed_synchronizer_restores_without_calling_it_again():
    session, cluster = _session()
    ns = _interface_functions(session)
    before = deepcopy(session)

    def broken_sync(*args, **kwargs):
        session['agent_descriptors'].clear()
        session['layer_'].clear()
        session['element_settings_selected_element_id'] = 'wrong'
        session['contract_editor_active_element_id'] = None
        session[esc.CARD_STATE_REGISTRY_KEY]['junk'] = {'dirty': True}
        raise RuntimeError('injected mirror synchronization failure')

    sync = Mock(side_effect=broken_sync)
    ns['_commit_plotly_topology_to_interface_state'] = sync
    with pytest.raises(RuntimeError, match='mirror synchronization'):
        ns['_import_cluster_profiles_transaction'](cluster, b'age\n34\n', filename='x.csv', event_id='x')
    assert sync.call_count == 1
    assert session == before


def test_receipt_failure_restores_all_committed_state(monkeypatch):
    session, cluster = _session()
    ns = _interface_functions(session)
    before = deepcopy(session)

    def sync(candidate, **kwargs):
        session['agent_descriptors'] = deepcopy(candidate.agent_descriptors)
        session['layer_'] = deepcopy(candidate.layer_)
        session['element_settings_selected_element_id'] = 'changed-during-sync'

    ns['_commit_plotly_topology_to_interface_state'] = sync
    monkeypatch.setattr(cpc, 'build_cluster_profile_import_receipt', Mock(side_effect=RuntimeError('receipt failed')))
    with pytest.raises(RuntimeError, match='receipt failed'):
        ns['_import_cluster_profiles_transaction'](cluster, b'age\n34\n', filename='x.csv', event_id='x')
    assert session == before


def test_callback_removal_and_stale_run_events():
    session, cluster = _session()
    ns = _interface_functions(session)
    key = ns['_cluster_profile_uploader_key'](cluster)
    upload = BytesIO(b'age\n34\n')
    upload.name = 'profiles.csv'
    session[key] = upload
    ns['_on_cluster_profile_upload_change'](cluster)
    ns['_on_cluster_profile_upload_change'](cluster)
    events = session[ns['CLUSTER_PROFILE_IMPORT_EVENTS_KEY']]
    assert len(events) == 1  # latest attachment supersedes unprocessed input
    assert next(iter(events.values()))['run_id'] == 'test-run'
    session['active_run_id'] = 'replacement-run'
    transaction = Mock()
    ns['_import_cluster_profiles_transaction'] = transaction
    assert not ns['_process_pending_cluster_profile_import_events']()
    transaction.assert_not_called()
    assert not events
    session[ns['_cluster_profile_uploader_key'](cluster)] = None
    session[ns['CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY']] = {cluster: {'ok': False}}
    ns['_on_cluster_profile_upload_change'](cluster)
    assert not session[ns['CLUSTER_PROFILE_IMPORT_RECEIPTS_KEY']]


def test_advanced_relationship_draft_survives_profile_rebase_and_remount():
    app = AppTest.from_string(AGENT_CARD_APP).run()
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['agent-1']
    state['expanded_section'] = esc.AGENT_SECTION_PATHWAYS
    app.run()
    app.toggle[0].set_value(True).run()
    next(area for area in app.text_area if area.label == 'Relationships JSON').set_value('[unfinished draft').run()
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['agent-1']
    assert state['dirty']
    esc.rebase_agent_profile_state(
        {esc.CARD_STATE_REGISTRY_KEY: app.session_state[esc.CARD_STATE_REGISTRY_KEY]},
        'agent-1', profile={'age': 34}, pathways=[],
        prompt_design=None, self_termination_access=False,
    )
    app.run()
    assert not list(app.exception)
    assert app.toggle[0].value is True
    assert next(area for area in app.text_area if area.label == 'Relationships JSON').value == '[unfinished draft'
    assert state['dirty']
    assert esc.profile_from_cards(state['profile_rows']) == {'age': 34}


def test_advanced_apply_and_move_feedback_are_one_shot():
    app = AppTest.from_string(AGENT_CARD_APP).run()
    app.toggle[0].set_value(True).run()
    next(area for area in app.text_area if area.label == 'Profile JSON').set_value('{"age": 34}').run()
    next(button for button in app.button if button.label == 'Apply validated JSON').click().run()
    assert [toast.value for toast in app.toast] == ['Profile JSON applied to the draft']
    app.run()
    assert not list(app.toast)
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['agent-1']
    state['expanded_section'] = esc.AGENT_SECTION_PATHWAYS
    app.run()
    for _ in range(2):
        next(button for button in app.button if button.label == 'Add direct relationship').click().run()
    next(button for button in app.button if button.label == 'Move earlier').click().run()
    assert [toast.value for toast in app.toast] == ['Relationship moved up']
    app.run()
    assert not list(app.toast)


def test_large_imported_integer_remains_exact_and_editable():
    app = AppTest.from_string(AGENT_CARD_APP.replace('profile={},', 'profile={"large": 100000000000000000001},')).run()
    assert not list(app.exception)
    field = next(item for item in app.text_input if item.label == 'Integer value')
    assert field.value == '100000000000000000001'
    field.set_value('100000000000000000003').run()
    assert not list(app.exception)
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['agent-1']
    assert esc.profile_from_cards(state['profile_rows']) == {'large': 100000000000000000003}
