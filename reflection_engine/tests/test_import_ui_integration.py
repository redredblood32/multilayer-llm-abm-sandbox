"""Exercise native local-import and paged result widgets without model calls."""
import ast
import json
from pathlib import Path
import pytest

from streamlit.testing.v1 import AppTest
from reflection_engine.tests.test_reflection_execution_resume import _payload


def test_local_import_preview_bad_path_and_clear(tmp_path):
    source = tmp_path / 'smoke.json'
    source.write_text(json.dumps(_payload()))
    app = AppTest.from_string(f'''
import streamlit as st
from reflection_engine.Reflection_engine_UI.dataset_ui import render_local_import
st.session_state['selected'] = render_local_import({str(tmp_path / 'reflection')!r})
''').run()
    button = lambda name: next(w for w in app.button if w.label == name)
    assert not app.exception and button('Import local file').disabled
    app.text_input[0].set_value(str(tmp_path / 'absent.json')).run()
    button('Import local file').click().run()
    assert app.session_state['reflection_import_progress']['state'] == 'error'
    assert any('Simulation import stopped' in w.value for w in app.markdown)
    assert app.session_state['selected'] is None
    app.text_input[0].set_value(' ' + str(source) + ' ').run()
    button('Import local file').click().run()
    assert not app.exception and not app.error
    selected = app.session_state['selected']
    assert selected['source_size'] == source.stat().st_size
    assert selected['run_id'] == _payload()['run_id']
    assert any('smoke.json' in w.value for w in app.markdown)
    assert Path(selected['source_path']).exists()
    assert 'agents' not in selected
    button('Clear local selection').click().run()
    assert app.session_state['selected'] is None
    assert Path(selected['source_path']).exists()  # Clearing UI does not erase durable execution input.
    button('Import local file').click().run()
    assert app.session_state['selected']['run_id'] == selected['run_id']
    app.text_input[0].set_value(str(tmp_path / 'missing-replacement.json')).run()
    assert app.session_state['selected'] is None
    button('Import local file').click().run()
    assert app.session_state['reflection_import_progress']['state'] == 'error'
    assert app.session_state['selected'] is None


@pytest.mark.parametrize('wrapper', [' {} ', '\t{}\n', '"{}"', "'{}'", '  "{}"  '])
def test_import_accepts_pasted_paths_with_spaces_and_quotes(tmp_path, wrapper):
    from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
    source = tmp_path / 'run with spaces.json'
    source.write_text(json.dumps(_payload()))
    imported = import_local_file(wrapper.format(source), tmp_path / 'imports')
    assert imported.source_filename == source.name
    assert imported.source_size == source.stat().st_size
    assert Path(imported.source_path).read_bytes() == source.read_bytes()


def test_explicit_path_preserves_literal_filename_whitespace(tmp_path):
    from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
    source = tmp_path / 'run.json '
    source.write_text(json.dumps(_payload()))
    imported = import_local_file(source, tmp_path / 'imports')
    assert imported.source_filename == source.name


def test_result_widget_reads_only_its_current_page(tmp_path, monkeypatch):
    from reflection_engine.Reflection_engine_main import dataset_measurement
    # Register restoration before the AppTest script replaces the reader.
    monkeypatch.setattr(dataset_measurement, "open_measurement", dataset_measurement.open_measurement)
    # Use a reader double to check the actual UI page request, including a table
    # switch from a high page to a shorter result table. No full result list exists.
    app = AppTest.from_string('''
import streamlit as st
from types import SimpleNamespace
from contextlib import contextmanager
import reflection_engine.Reflection_engine_main.dataset_measurement as measurement
from reflection_engine.Reflection_engine_UI.dataset_ui import render_dataset_results
class Reader:
    def table_names(self): return ['long', 'short']
    def count_rows(self,table): return 250 if table == 'long' else 3
    def iter_rows(self,table,*,offset,limit):
        st.session_state['page_request'] = (table,offset,limit)
        yield from ({'index':n} for n in range(offset,min(self.count_rows(table),offset+limit)))
@contextmanager
def opened(reference): yield Reader()
measurement.open_measurement=opened
render_dataset_results(SimpleNamespace(run_id='fixture',measurement={'counts':{},'agent_types':[]},run_dir=__import__('pathlib').Path('/tmp')))
''').run()
    assert not app.exception and app.session_state['page_request'] == ('long',0,100)
    app.number_input[0].set_value(3).run()
    assert not app.exception and app.session_state['page_request'] == ('long',200,100)
    app.selectbox[0].set_value('short').run()
    assert not app.exception and app.session_state['page_request'] == ('short',0,100)
    assert len(app.dataframe[0].value) == 3


def test_legacy_picker_remains_json_and_routes_through_existing_parser():
    from reflection_engine.Reflection_engine_UI import dataset_ui
    landing = Path(dataset_ui.__file__).with_name('reflection_landing.py').read_text()
    tree = ast.parse(landing)
    calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call)]
    uploader = next(n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='file_uploader')
    assert next(ast.literal_eval(k.value) for k in uploader.keywords if k.arg=='type') == ['json']
    assert 'parse=_cached_parse_reflection_upload' in landing
    assert 'Use Import local file for inputs up to 40 GiB' in landing


def test_real_dataset_controls_and_export_widgets(tmp_path):
    from reflection_engine.Reflection_engine_main.dataset_measurement import run_dataset_measurement
    from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
    from reflection_engine.tests.test_reflection_execution_resume import _atomic_batch, _highlevel
    from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings
    source = tmp_path / 'source.json'
    source.write_text(json.dumps(_payload()))
    reference = import_local_file(source, tmp_path / 'imports')
    measured = run_dataset_measurement(reference, output_dir=tmp_path / 'measurement',
        llm_options={'atomic_batch_labeler':_atomic_batch,'hierarchical_llm':_highlevel,
                     'semantic_embedding_callable':distinct_label_embeddings})
    descriptor = tmp_path / 'measurement.json'
    descriptor.write_text(json.dumps(measured))
    run_dir = tmp_path / 'run'; run_dir.mkdir()
    exports = tmp_path / 'exports'; exports.mkdir()
    app = AppTest.from_string(f'''
from pathlib import Path
from types import SimpleNamespace
import json
from reflection_engine.Reflection_engine_UI.dataset_ui import render_dataset_results, render_dataset_controls
record = SimpleNamespace(run_id='real-fixture',
    measurement=json.loads(Path({str(descriptor)!r}).read_text()),run_dir=Path({str(run_dir)!r}))
import streamlit as st
if st.checkbox("Show builder", value=True, key="show_builder"):
    render_dataset_controls(record)
render_dataset_results(record)
''').run()
    button = lambda name: next(w for w in app.button if w.label == name)
    assert not app.exception and not app.error
    button('Apply cohort controls').click().run()
    assert not app.exception and not app.error
    paths = list((run_dir / 'dataset_cohorts').glob('*-cohorts.json'))
    assert len(paths) == 1
    cohort = json.loads(paths[0].read_text())
    assert cohort['counts']['assigned_observation_count'] == 3
    # Leaving and remounting the indexed editor retains pending criteria in the
    # session, and never changes the published file until Apply is clicked.
    saved = paths[0].read_bytes()
    criterion = next(w for w in app.checkbox if w.label != "Show builder")
    field = criterion.label
    edited = not criterion.value
    criterion.set_value(edited).run()
    app.checkbox(key="show_builder").uncheck().run()
    app.checkbox(key="show_builder").check().run()
    assert next(w for w in app.checkbox if w.label == field).value == edited
    assert paths[0].read_bytes() == saved
    next(w for w in app.text_input if w.label == 'Export folder').set_value(str(exports)).run()
    button('Export workbooks').click().run()
    assert not app.exception and not app.error
    progress_key=f'dataset_export_progress_real-fixture_{exports}'
    assert app.session_state[progress_key]['state']=='success'
    assert any('Result workbooks are saved' in item.value for item in app.markdown)
    app.run()
    assert app.session_state[progress_key]['state']=='success'
    workbooks = list(exports.glob('reflection_dataset_*/*.xlsx'))
    assert len(workbooks) == 4
    from openpyxl import load_workbook
    for path in workbooks:
        book = load_workbook(path,read_only=True)
        assert 'Guide' in book.sheetnames
        book.close()
