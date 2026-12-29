"""The indexed route retains ordinary analytical report meanings and values."""
from dataclasses import asdict
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from reflection_engine.Reflection_engine_main import reflection_measurement as core
from reflection_engine.Reflection_engine_main.dataset_measurement import run_dataset_measurement,build_dataset_cohorts
from reflection_engine.Reflection_engine_main.dataset_reporting import build_dataset_report,reporting_source
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.Reflection_engine_main.reflection_run_store import ReflectionRunStore
from reflection_engine.Reflection_engine_main.result_export import build_export_tables,export_reflection_results
from reflection_engine.Reflection_engine_UI.components.measurement_view import ActiveReflectionView
from reflection_engine.tests.test_reflection_execution_resume import _payload,_atomic_batch,_highlevel
from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings


def report_fixture(tmp_path, *, deep=False, agent_types=None, payload=None):
    from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import build_fixture
    if payload is None:
        payload=build_fixture('deep') if deep else _payload()
    if agent_types is not None:
        for agent, label in zip(payload['agents'], agent_types, strict=True):
            agent['agent_type'] = label
    if deep:
        for index,agent in enumerate(payload['agents']):
            agent['agent_type']='Citizen'
            if index % 2:
                for decision in agent['decisions']:
                    for memory in decision['memory_view']:
                        if memory.get('direction')=='inbound':memory['status']='landed'
    source=tmp_path/'source.json';source.write_text(json.dumps(payload))
    ref=import_local_file(source,tmp_path/'imports')
    options={'atomic_batch_labeler':_atomic_batch,'hierarchical_llm':_highlevel,'semantic_embedding_callable':distinct_label_embeddings}
    normal=core.run_reflection_measurement(payload,llm_options=options)
    dataset=run_dataset_measurement(ref,output_dir=tmp_path/'measure',llm_options=options)
    run_dir=tmp_path/'run';run_dir.mkdir()
    record=SimpleNamespace(run_id='test-report',run_dir=run_dir,uploaded_json=ref.to_dict(),measurement=dataset,
        uploaded_content_path=source,created_at_utc='2026-11-03T00:00:00+00:00',uploaded_file_name='source.json',
        uploaded_file_hash=ref.raw_sha256,revision=1)
    cohorts={}
    for scope in dataset['agent_types']:
        config={'run_id':dataset['run_id'],'agent_type':scope['agent_type'],
                'context_controls':dict(core.DEFAULT_CONTEXT_CONTROLS),'controlled_highlevel_ids':[]}
        build_dataset_cohorts(dataset,agent_type=scope['agent_type'],configuration=config,output_dir=run_dir/'dataset_cohorts')
        cohorts[scope['agent_type_id']]=core.build_controlled_cohorts(normal,agent_type=scope['agent_type'],configuration=config)
    original=SimpleNamespace(run_id='test-report',uploaded_json=payload,measurement=normal,
                           result=ReflectionRunStore._package_v3_results(normal,cohorts))
    return record,original


def test_scoped_reporting_source_uses_measurement_type_identity(tmp_path):
    from reflection_engine.Reflection_engine_main.dataset_reporting import indexed_export_tables, prepare_dataset_report
    record, original = report_fixture(tmp_path, agent_types=['City Resident', 'city  resident', ' ＣＩＴＹ Resident ', 'Police'])
    scopes = record.measurement['agent_types']
    scope = next(s for s in scopes if s['normalized_agent_type'] == 'city resident')
    projection, _ = reporting_source(record.uploaded_json, agent_type=scope['agent_type'])
    ids = [agent['agent_id'] for agent in original.uploaded_json['agents']]
    assert [agent['agent_id'] for agent in projection['agents']] == ids[:3]
    assert projection['_report_known_agent_ids'] == ids
    with indexed_export_tables(prepare_dataset_report(record), repo_root=tmp_path) as tables:
        decisions = next(sheet for sheet in tables.workbooks['tasks.xlsx'] if sheet.name == 'Decisions')
        assert sorted(row['agent_id'] for row in decisions.rows) == sorted(ids)


def canonical_export(tables):
    return {name:{sheet.name: {'columns':[asdict(c) for c in sheet.columns], 'grain':sheet.grain,
                'rows':sorted(sheet.rows,key=lambda r:json.dumps(r,sort_keys=True,default=str))}
                 for sheet in sheets} for name,sheets in tables.workbooks.items()}


def test_report_and_export_use_ordinary_shapes_values_and_frozen_cohorts(tmp_path):
    record,original=report_fixture(tmp_path)
    report=build_dataset_report(record)
    view=ActiveReflectionView.build(report.result,report.measurement)
    assert view.index.observations_by_id.keys()=={r['observation_id'] for r in original.measurement['observations']}
    assert report.result['counts']==original.result['counts']
    assert report.result['tables']==original.result['tables']
    assert canonical_export(build_export_tables(record=report,repo_root=tmp_path)) == canonical_export(build_export_tables(record=original,repo_root=tmp_path))
    output=export_reflection_results(record=report,destination=tmp_path,repo_root=tmp_path)
    assert len(list(output.directory.glob('*.xlsx')))==4
    manifest=json.loads(report.artifact_path.read_text())
    assert manifest['dataset_sha256']==record.measurement['measurement_sha256']
    assert manifest['source_sha256']==record.uploaded_json['raw_sha256']
    assert build_dataset_report(record).measurement==report.measurement


def test_report_requires_every_configuration_and_rejects_changed_cohorts(tmp_path):
    record,_=report_fixture(tmp_path)
    path=next((record.run_dir/'dataset_cohorts').glob('*.json'))
    saved=path.read_text();path.unlink()
    with pytest.raises(ValueError,match='every Agent type'):build_dataset_report(record)
    path.write_text(saved)
    body=json.loads(saved);body['action_distributions'][0]['count']+=1;path.write_text(json.dumps(body))
    with pytest.raises(ValueError,match='replay'):build_dataset_report(record)
    assert not (record.run_dir/'dataset_report.json').exists()


def test_report_capacity_refuses_partial_projection_without_rewriting_source(tmp_path):
    record,_=report_fixture(tmp_path)
    before=record.uploaded_content_path.read_bytes()
    with pytest.raises(Exception,match='working-set budget'):
        build_dataset_report(record,max_bytes=100)
    assert record.uploaded_content_path.read_bytes()==before
    assert not (record.run_dir/'dataset_report.json').exists()


def test_report_statistical_fits_and_export_keep_numerical_results(tmp_path):
    from reflection_engine.Reflection_engine_main.reflection_regression import (
        build_reflection_regression_catalog,run_reflection_regression,REGRESSION_REQUEST_SCHEMA_VERSION)
    record,original=report_fixture(tmp_path,deep=True)
    report=build_dataset_report(record)
    catalog=build_reflection_regression_catalog(report.measurement)
    original_catalog=build_reflection_regression_catalog(original.measurement)
    assert {name:[{k:v for k,v in row.items() if k not in {'measurement_sha256','scope_id','scope_sha256'}} for row in rows] for name,rows in catalog['tables'].items()} == {name:[{k:v for k,v in row.items() if k not in {'measurement_sha256','scope_id','scope_sha256'}} for row in rows] for name,rows in original_catalog['tables'].items()}
    target_space=next(o['context']['action_space_id'] for o in report.measurement['observations'] if o['context']['task_id']=='T1')
    scope=next(row for row in catalog['tables']['scope_catalog_table'] if row['action_space_id']==target_space)
    action=max(scope['observed_action_counts'],key=scope['observed_action_counts'].get)
    def fit(measurement):
        return run_reflection_regression(measurement,{
            'schema':REGRESSION_REQUEST_SCHEMA_VERSION,'run_id':measurement['run_id'],
            'measurement_sha256':measurement['measurement_sha256'],
            'scope':{'agent_type_id':scope['agent_type_id'],'action_space_id':scope['action_space_id']},
            'models':[{'model_family':'binary_logit','focal_action_key':action,
                       'key_predictor_ids':['context::contacted_before_decision'],'adjustment_control_ids':[],
                       'reference_levels':{}}]})
    measured=fit(report.measurement); normal=fit(original.measurement)
    assert measured['counts']==normal['counts']
    assert measured['counts']['successful_model_count']==1, (measured['tables']['fit_summary_table'],measured['tables']['warning_table'])
    # Adapter identity differs while scientific fit/sample fields must agree.
    def scientific(value):
        if isinstance(value,dict):
            return {k:scientific(v) for k,v in value.items() if k not in {
                'analysis_id','analysis_sha256','measurement_sha256','request_sha256',
                'model_id','model_sha256','fit_id','fit_sha256','scope_id','scope_sha256'}}
        if isinstance(value,list):return [scientific(v) for v in value]
        return value
    assert scientific(measured['tables'])==scientific(normal['tables'])
    output=build_export_tables(record=report,statistical_results={'fit':measured},repo_root=tmp_path)
    coefficients=next(s for s in output.workbooks['chart_data.xlsx'] if s.name=='Coefficients')
    assert [row['coefficient'] for row in coefficients.rows]==[row['coefficient'] for row in measured['tables']['coefficient_table']]


def test_native_report_open_and_landing_refresh(tmp_path):
    import ast
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from reflection_engine.Reflection_engine_UI import dataset_ui
    record,_=report_fixture(tmp_path)
    serialized=tmp_path/'record.json'
    serialized.write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(record).items()}))
    landing=Path(dataset_ui.__file__).with_name('reflection_landing.py')
    node=next(n for n in ast.parse(landing.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_refresh_selected_session')
    refresh=ast.unparse(node)
    app=AppTest.from_string(f'''
import streamlit as st,json,logging
from pathlib import Path
from types import SimpleNamespace
from reflection_engine.Reflection_engine_UI.dataset_ui import render_dataset_controls, render_dataset_reports
from reflection_engine.Reflection_engine_UI.state import reset_reflection_state
values=json.loads(Path({str(serialized)!r}).read_text())
for key in ('run_dir','uploaded_content_path'):values[key]=Path(values[key])
record=SimpleNamespace(**values)
render_dataset_controls(record)
render_dataset_reports(record)
run_store=SimpleNamespace(load_measurement_draft=lambda run_id:record)
LOGGER=logging.getLogger('dataset-refresh-test')
{refresh}
if st.session_state.get('reflection_dataset_report_record') is not None:
    _refresh_selected_session()
    from reflection_engine.Reflection_engine_UI.dataset_ui import selected_report_view
    selected_report_view()
''').run()
    button=lambda name:next(w for w in app.button if w.label==name)
    assert not app.exception and not button('Open reports and statistics').disabled
    button('Open reports and statistics').click().run()
    assert not app.exception and not app.error
    active=app.session_state['active_reflection_view']
    assert active.result['counts']['observation_count']==3
    assert app.session_state['reflection_dataset_report_record'].counts['observation_count']==12
    assert active.measurement['parent_dataset_sha256']==record.measurement['measurement_sha256']
    app.run()  # Saved report replay and refresh retains the same immutable view.
    assert not app.exception and app.session_state['active_reflection_view'].measurement_sha256==active.measurement_sha256
    button('Apply cohort controls').click().run()
    assert not app.exception and app.session_state['active_reflection_view'] is None
    assert app.session_state['reflection_dataset_report_record'] is None


def test_historical_index_preserves_present_empty_context_tables(tmp_path):
    import sqlite3
    from reflection_engine.Reflection_engine_main.imported_dataset import _digest
    source=tmp_path/'source.json';source.write_text(json.dumps(_payload()))
    ref=import_local_file(source,tmp_path/'imports').to_dict()
    with sqlite3.connect(ref['index_path']) as db:
        db.execute("DELETE FROM metadata WHERE key='present_context_tables'")
    ref['index_sha256']=_digest(ref['index_path'])
    from pathlib import Path
    (Path(ref['index_path']).parent/'manifest.json').write_text(json.dumps(ref))
    projected,_=reporting_source(ref)
    assert projected['simulation_context']['docking_protocol_table']==[]

def test_scoped_report_counts_only_frozen_profiles(tmp_path):
    from reflection_engine.Reflection_engine_main.dataset_reporting import prepare_dataset_report, load_report_scope
    payload = _payload()
    tasks = payload["agents"][0]["decisions"][0]["tasks"]
    tasks[1]["answer_slot_id"] = tasks[0]["answer_slot_id"]
    record, original = report_fixture(tmp_path, payload=payload)
    report = prepare_dataset_report(record)
    scope = next(s for s in report.agent_types if s["semantic_failure_count"])
    measured = load_report_scope(report, scope["agent_type_id"]).measurement
    expected = [row["profile_status"] for row in original.measurement["tables"]["observation_profile_table"]
                if row["agent_type_id"] == scope["agent_type_id"]]
    assert measured["counts"]["semantic_failure_count"] == expected.count("semantic_failure") == 2
    assert measured["counts"]["frozen_profile_count"] == expected.count("frozen") == 1


def test_unprepared_indexed_measurement_exports_four_checked_workbooks(tmp_path):
    from openpyxl import load_workbook
    from reflection_engine.Reflection_engine_main.result_export import export_reflection_results

    record, _ = report_fixture(tmp_path)
    first = export_reflection_results(record=record, destination=tmp_path)
    second = export_reflection_results(record=record, destination=tmp_path)
    assert first.directory != second.directory
    assert {path.name for path in first.files} == {"tasks.xlsx", "labels.xlsx", "chart_data.xlsx", "profiles_pathways.xlsx"}
    book = load_workbook(first.directory / "tasks.xlsx", read_only=True)
    assert len(list(book["observations_r1"].values)) > 1
    book.close()
    book = load_workbook(first.directory / "chart_data.xlsx", read_only=True)
    guides = list(book["Guide"].values)
    assert any("require finalized cohorts" in str(row) for row in guides)
    assert any("No fitted models" in str(row) for row in guides)
    book.close()
    assert not (record.run_dir / "dataset_report.json").exists()
