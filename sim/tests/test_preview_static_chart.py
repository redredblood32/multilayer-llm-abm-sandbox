"""Static image cache and production Preview interaction regression tests."""
from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import dashboard_preview
from simulation_engine.interface_designs import preview_static_chart as static
from simulation_engine.interface_designs.artifact_adapter import (
    clear_project_workspace, is_artifact_managed_session_key,
    replace_session_state_transactionally,
)
from tests.fragment_app_test import FragmentAppTest
from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot

INTERFACE = Path(__file__).resolve().parents[1] / 'simulation_engine/interface_designs/interface_v0.0004_1.py'


def png_bytes():
    data = BytesIO()
    Image.new('RGB', (2, 2), 'white').save(data, format='PNG')
    return data.getvalue()


def state():
    result = pte.build_default_state()
    pte.add_cluster(result, agent_count=3)
    layer = pte.add_layer(result)
    pte.add_node(result, kind=pte.NODE_AGENT, layer_id=layer.layer_id)
    result.selected_element_id = next(iter(result.agent_descriptors), None)
    return result


@pytest.fixture
def exports(monkeypatch):
    figures = []
    monkeypatch.setattr(static, 'export_png', lambda fig: figures.append(fig.to_json()) or png_bytes())
    return figures


def test_cache_hits_do_not_build_figures_export_or_mount_plotly(exports, monkeypatch):
    scene, store = state(), {}
    reference = pte.build_topology_figure(deepcopy(scene)).to_json()
    first, hit = static.get_static_chart(scene, store, identity=('p', 'r'))
    assert not hit and first.png == png_bytes()
    assert exports == [reference]
    monkeypatch.setattr(pte, 'build_topology_figure', lambda *a, **k: pytest.fail('cache rebuilt figure'))
    monkeypatch.setattr(pte, '_mount_camera_persistent_plotly_html', lambda *a: pytest.fail('mounted HTML'))
    images = []
    fake = SimpleNamespace(session_state=store, image=lambda data, **kw: images.append(data))
    static.render_static_chart(fake, scene, identity=('p', 'r'))
    assert images == [first.png] and len(exports) == 1
    assert list(store) == [static.CACHE_KEY]


@pytest.mark.parametrize('change', ['project', 'run', 'selection', 'visibility', 'label', 'active', 'position', 'collapse', 'renderer'])
def test_changed_chart_inputs_replace_single_entry(exports, monkeypatch, change):
    scene, store = state(), {}
    static.get_static_chart(scene, store, identity=('p', 'r'))
    identity = ('p', 'r')
    if change == 'project':
        identity = ('other', 'r')
    elif change == 'run':
        identity = ('p', 'other')
    elif change == 'selection':
        scene.selected_element_id = next(node.id for layer in scene.layer_ for node in layer.nodes
                                         if node.id != scene.selected_element_id)
    elif change == 'visibility':
        scene.visible_layer_ids = {scene.layer_[0].layer_id}
    elif change == 'label':
        pte.set_node_label(scene.layer_[0].nodes[0], 'Changed label')
    elif change == 'active':
        selected = next(iter(scene.agent_descriptors))
        pte.save_node_settings(scene, selected, label=selected, settings={'element_active': False})
    elif change == 'position':
        pte.set_node_xy(scene.layer_[0].nodes[0], 100.0, 50.0)
    elif change == 'collapse':
        layer = next(layer for layer in scene.layer_ if layer.cluster_membership)
        scene.collapsed_by_layer[layer.layer_id] = set(layer.cluster_membership)
    else:
        monkeypatch.setattr(static, 'RENDERER_VERSION', 999)
    entry, hit = static.get_static_chart(scene, store, identity=identity)
    assert not hit and entry.png is not None
    assert len(exports) == 2 and list(store) == [static.CACHE_KEY]


def test_failed_export_is_cached_until_retry_or_changed_inputs(exports, monkeypatch):
    scene, store = state(), {}
    static.get_static_chart(scene, store, identity=('p', 'r'))
    attempts = []
    def fail(fig):
        attempts.append(1)
        raise RuntimeError('export failed')
    monkeypatch.setattr(static, 'export_png', fail)
    first, _ = static.get_static_chart(scene, store, identity=('new-project', 'r'))
    assert first.png is None and first.error == 'RuntimeError'
    again, hit = static.get_static_chart(scene, store, identity=('new-project', 'r'))
    assert hit and again == first and len(attempts) == 1
    warnings, buttons = [], []
    fake = SimpleNamespace(session_state=store, warning=warnings.append,
        button=lambda *a, **kw: buttons.append(kw), image=lambda *a, **kw: pytest.fail('stale image'))
    static.render_static_chart(fake, scene, identity=('new-project', 'r'))
    assert warnings and len(attempts) == 1
    buttons[0]['on_click'](*buttons[0]['args'])
    monkeypatch.setattr(static, 'export_png', lambda fig: png_bytes())
    entry, hit = static.get_static_chart(scene, store, identity=('new-project', 'r'))
    assert not hit and entry.png is not None


def test_project_replacement_clears_images_but_preserves_preference():
    session = {static.PREFERENCE_KEY: False, static.CACHE_KEY: 'image', static.TOGGLE_KEY: False}
    assert not is_artifact_managed_session_key(static.PREFERENCE_KEY)
    assert not is_artifact_managed_session_key(static.CACHE_KEY)
    clear_project_workspace(session)
    assert session == {static.PREFERENCE_KEY: False}
    session[static.CACHE_KEY] = 'image'
    replace_session_state_transactionally(session, {}, finalize=lambda: None)
    assert session == {static.PREFERENCE_KEY: False}
    session.update(active_simulation_project_id='p', active_run_id='r')
    dashboard_preview.reconcile_draft_generation(session)
    session[static.CACHE_KEY] = 'image'
    session['active_run_id'] = 'r2'
    dashboard_preview.reconcile_draft_generation(session)
    assert static.CACHE_KEY not in session and session[static.PREFERENCE_KEY] is False


def test_stale_toggle_callback_after_unmount_is_a_no_op(monkeypatch):
    # A tab click queued while leaving Layer view replays the toggle's old
    # browser value after the widget (and its key) is gone.
    import streamlit as st
    session = {static.PREFERENCE_KEY: False}
    monkeypatch.setattr(st, 'session_state', session)
    monkeypatch.setattr(st, 'rerun', lambda *a, **k: pytest.fail('stale toggle rerun'))
    monkeypatch.setattr(dashboard_preview, 'retain_editor_values',
                        lambda: pytest.fail('stale toggle retained drafts'))
    static._toggle_changed()
    assert session == {static.PREFERENCE_KEY: False}


def test_toggle_mount_reseeds_a_lingering_replayed_value_from_preference():
    mounted = []
    fake = SimpleNamespace(session_state={static.PREFERENCE_KEY: False, static.TOGGLE_KEY: True},
                           toggle=lambda *a, **k: mounted.append(k['key']))
    static.render_toggle(fake)
    assert fake.session_state[static.TOGGLE_KEY] is False and mounted == [static.TOGGLE_KEY]


@pytest.fixture
def page(tmp_path, monkeypatch, exports):
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path / 'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path / 'artifacts'))
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    app.run()
    assert not app.exception
    return app


def button(app, label):
    return next(item for item in app.button if item.label == label)


def test_optional_toggle_slot_precedes_add_layer(monkeypatch):
    order = []
    fake = SimpleNamespace(subheader=lambda title: order.append(title))
    monkeypatch.setattr(pte, '_render_add_layer_tools', lambda *a, **k: order.append('Add Layer'))
    pte._render_layer_tools(fake, state(),
        before_add_layer=lambda: order.append('Static chart'),
        layer_action_renderer=lambda *a: None)
    assert order == ['Layer view', 'Static chart', 'Add Layer']


def test_production_toggle_defaults_off_and_switches_without_topology_mutation(page, exports, monkeypatch):
    app = page
    assert app.toggle(key=static.TOGGLE_KEY).value is False
    assert not exports  # Empty scene has no image to generate.
    for label in ('Add Layer', 'Add Agent Node'):
        button(app, label).click().run()
        assert not app.exception
    assert not exports  # Interactive default must never export.
    app.toggle(key=static.TOGGLE_KEY).set_value(True).run()
    assert exports
    snapshot = canonical_toolbox_snapshot(deepcopy(app.session_state['interface_plotly_topology_state']))
    count = len(exports)
    interactive = []
    monkeypatch.setattr(pte, '_mount_camera_persistent_plotly_html', interactive.append)
    app.toggle(key=static.TOGGLE_KEY).set_value(False).run()
    assert not app.exception and interactive and len(exports) == count
    assert app.session_state[static.PREFERENCE_KEY] is False
    app.toggle(key=static.TOGGLE_KEY).set_value(True).run()
    assert not app.exception and len(exports) == count
    assert canonical_toolbox_snapshot(app.session_state['interface_plotly_topology_state']) == snapshot
    assert all(not key.endswith('scene_camera') for key in app.session_state.filtered_state)


def test_sequence_and_design_close_do_not_export_unchanged_image(page, exports, monkeypatch):
    from simulation_engine.interface_designs import preview_element_workspace as pew
    app = page
    button(app, 'Add Layer').click().run()
    button(app, 'Add Agent Node').click().run()
    app.toggle(key=static.TOGGLE_KEY).set_value(True).run()
    count = len(exports)
    sequence = next(t for t in app.toggle if t.label == 'Sequence diagram view')
    sequence.set_value(True).run()
    assert not app.exception and len(exports) == count
    next(t for t in app.toggle if t.label == 'Sequence diagram view').set_value(False).run()
    assert not app.exception and len(exports) == count
    def close_window(*, context, render_content, on_close):
        on_close()
    monkeypatch.setattr(pew, 'element_window', close_window)
    agent = next(iter(app.session_state['interface_plotly_topology_state'].agent_descriptors))
    # Branches start closed: open the agent's layer so its row mounts.
    from tests.test_preview_element_workspace import open_layer
    open_layer(app)
    button_row = next(b for b in app.button if b.key == 'preview_element_select_' + agent)
    button_row.click().run()
    assert not app.exception and not pew.window_requested(app.session_state)
    # Selecting an Agent may change highlight once; subsequent full reruns reuse.
    count = len(exports)
    app.run()
    assert not app.exception and len(exports) == count


def test_preference_survives_navigation_and_original_has_no_toggle(page):
    app = page
    app.toggle(key=static.TOGGLE_KEY).set_value(False).run()
    app.session_state['_simulation_dashboard_layout_override'] = 'Original'
    app.run()
    assert not app.exception
    assert all(t.key != static.TOGGLE_KEY for t in app.toggle)
    del app.session_state['_simulation_dashboard_layout_override']
    app.run()
    assert not app.exception and app.toggle(key=static.TOGGLE_KEY).value is False
