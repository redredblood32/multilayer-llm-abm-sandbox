"""Durable bounded reports: no provider calls and no live result-store writes."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock
import json
import sqlite3

import pytest

from reflection_engine.Reflection_engine_main import dataset_reporting as reports
from reflection_engine.Reflection_engine_main.result_export import build_export_tables, export_reflection_results
from reflection_engine.tests.test_dataset_reporting import report_fixture, canonical_export


@pytest.fixture
def saved(tmp_path):
    return report_fixture(tmp_path)


def test_checkpoint_interruption_resume_and_read_only_reconnect(saved, monkeypatch):
    record, _ = saved
    def stopped(*_): raise InterruptedError('worker exit after checkpoint')
    with pytest.raises(InterruptedError): reports.prepare_dataset_report(record, progress=stopped)
    assert not (record.run_dir/'dataset_report.json').exists()
    events = []
    report = reports.prepare_dataset_report(record, progress=lambda *e: events.append(e))
    assert events[0][1] == 'reused'
    assert [e[1] for e in events].count('validated') == 3
    assert report.counts == {'agent_type_count':4,'cohort_count':12,'observation_count':12,
                            'assigned_observation_count':12,'unresolved_observation_count':0}
    monkeypatch.setattr(reports.core, 'build_controlled_cohorts', Mock(side_effect=AssertionError('replayed on reconnect')))
    before = report.artifact_path.read_bytes()
    assert reports.reopen_dataset_report(record).manifest == report.manifest
    reports.prepare_dataset_report(record)
    assert before == report.artifact_path.read_bytes()


def test_changed_controls_invalidate_only_affected_checkpoint(saved):
    from reflection_engine.Reflection_engine_main.dataset_measurement import build_dataset_cohorts
    record, _ = saved
    first = reports.prepare_dataset_report(record)
    scope = first.agent_types[0]
    path = record.run_dir/'dataset_cohorts'/(scope['agent_type_id']+'-cohorts.json')
    configuration = json.loads(path.read_text())['configuration']
    configuration = {k:configuration[k] for k in ('run_id','agent_type','context_controls','controlled_highlevel_ids')}
    configuration['context_controls']['decision_point'] = not configuration['context_controls']['decision_point']
    build_dataset_cohorts(record.measurement, agent_type=scope['agent_type'], configuration=configuration, output_dir=path.parent)
    with pytest.raises(reports.ReportIntegrityError, match='choices changed'): reports.reopen_dataset_report(record)
    events=[]
    reports.prepare_dataset_report(record, progress=lambda *e:events.append(e))
    assert [e[1] for e in events].count('validated') == 1
    assert [e[1] for e in events].count('reused') == 3


def test_missing_tampered_and_damaged_report(saved):
    record,_=saved
    path=next((record.run_dir/'dataset_cohorts').glob('*.json'))
    original=path.read_text(); path.unlink()
    with pytest.raises(reports.MissingReportControls, match='Apply cohort controls for'): reports.prepare_dataset_report(record)
    path.write_text(original)
    bad=json.loads(original);bad['action_distributions'][0]['count']+=1;path.write_text(json.dumps(bad))
    with pytest.raises(reports.ReportIntegrityError, match='replay'): reports.prepare_dataset_report(record)
    assert not (record.run_dir/'dataset_report.json').exists()
    path.write_text(original)
    report=reports.prepare_dataset_report(record)
    with sqlite3.connect(report.database_path) as db: db.execute("UPDATE scopes SET digest='bad'")
    with pytest.raises(reports.ReportIntegrityError, match='hash'): reports.reopen_dataset_report(record)
    with pytest.raises(reports.ReportIntegrityError, match='hash'): reports.prepare_dataset_report(record)


def test_scope_preflight_preserves_files_and_no_aggregate_loading(saved, monkeypatch):
    record,_=saved
    before={p:p.read_bytes() for p in (record.run_dir/'dataset_cohorts').glob('*.json')}
    with pytest.raises(reports.MeasurementCapacityError): reports.prepare_dataset_report(record,max_bytes=100)
    assert all(p.read_bytes()==value for p,value in before.items())
    report=reports.prepare_dataset_report(record)
    monkeypatch.setattr(reports,'reporting_source',Mock(side_effect=AssertionError('source materialized for view')))
    for scope in report.agent_types:
        scoped=reports.load_report_scope(report,scope['agent_type_id'])
        assert len(scoped.measurement['agent_types'])==1
        assert len(scoped.measurement['observations'])==3
        assert scoped.measurement['parent_dataset_sha256']==record.measurement['measurement_sha256']
        assert scoped.measurement['provenance']['evidence_catalog_table']==[]
        view=reports.report_scope_view(report,scoped)
        obs=scoped.measurement['observations'][0]['observation_id']
        selected=reports.hydrate_report_evidence(report,view.index,[obs])
        assert selected.evidence_by_id
        assert {row['answer_unit_id'] for row in selected.evidence_by_id.values()}=={obs}
        assert not view.index.evidence_by_id
        with pytest.raises(reports.ReportIntegrityError): reports.hydrate_report_evidence(report,view.index,['other-type'])


def test_publication_failure_reuses_all_types(saved,monkeypatch):
    record,_=saved
    publish=reports.durable_json_replace
    monkeypatch.setattr(reports,'durable_json_replace',Mock(side_effect=OSError('full disk')))
    with pytest.raises(OSError):reports.prepare_dataset_report(record)
    assert not (record.run_dir/'dataset_report.json').exists()
    monkeypatch.setattr(reports,'durable_json_replace',publish)
    events=[]
    reports.prepare_dataset_report(record,progress=lambda *e:events.append(e))
    assert all(status=='reused' for _,status in events)


def test_partitioned_exports_equal_canonical_full_run(saved,tmp_path):
    record,original=saved
    report=reports.prepare_dataset_report(record)
    with reports.indexed_export_tables(report,repo_root=tmp_path) as tables:
        actual=canonical_export(tables)
    expected=canonical_export(build_export_tables(record=original,repo_root=tmp_path))
    assert actual==expected
    exported=export_reflection_results(record=report,destination=tmp_path,repo_root=tmp_path)
    assert len(exported.files)==4


def test_scoped_statistical_fit_keeps_scientific_values(tmp_path):
    from reflection_engine.Reflection_engine_main.reflection_regression import (
        build_reflection_regression_catalog, run_reflection_regression, REGRESSION_REQUEST_SCHEMA_VERSION)
    record,original=report_fixture(tmp_path,deep=True)
    report=reports.prepare_dataset_report(record)
    scoped=reports.load_report_scope(report,report.agent_types[0]['agent_type_id'])
    target=next(o['context']['action_space_id'] for o in scoped.measurement['observations'] if o['context']['task_id']=='T1')
    scope=next(row for row in build_reflection_regression_catalog(scoped.measurement)['tables']['scope_catalog_table'] if row['action_space_id']==target)
    action=max(scope['observed_action_counts'],key=scope['observed_action_counts'].get)
    def fit(measurement):
        return run_reflection_regression(measurement,{
            'schema':REGRESSION_REQUEST_SCHEMA_VERSION,'run_id':measurement['run_id'],
            'measurement_sha256':measurement['measurement_sha256'],
            'scope':{'agent_type_id':scope['agent_type_id'],'action_space_id':target},
            'models':[{'model_family':'binary_logit','focal_action_key':action,
                'key_predictor_ids':['context::contacted_before_decision'],'adjustment_control_ids':[], 'reference_levels':{}}]})
    actual=fit(scoped.measurement); expected=fit(original.measurement)
    assert actual['counts']==expected['counts']
    assert actual['counts']['successful_model_count']==1
    def scientific(value):
        if isinstance(value,dict):
            return {k:scientific(v) for k,v in value.items() if k not in {
                'analysis_id','analysis_sha256','measurement_sha256','request_sha256','model_id','model_sha256',
                'fit_id','fit_sha256','scope_id','scope_sha256'}}
        if isinstance(value,list):return [scientific(v) for v in value]
        return value
    assert scientific(actual['tables'])==scientific(expected['tables'])
    with reports.indexed_export_tables(report,statistical_results={'fit':actual},repo_root=tmp_path) as tables:
        sheet=next(s for s in tables.workbooks['chart_data.xlsx'] if s.name=='Coefficients')
        assert [r['coefficient'] for r in sheet.rows]==[r['coefficient'] for r in actual['tables']['coefficient_table']]


@pytest.mark.parametrize('page', ['report_scope', '3_report.py'])
def test_report_pages_load_scopes_and_reconnect(saved,page):
    from streamlit.testing.v1 import AppTest
    record,_=saved
    report=reports.prepare_dataset_report(record)
    ui=Path(__file__).resolve().parents[1]/'Reflection_engine_UI'
    if page == 'report_scope':
        app = AppTest.from_string(
            "from reflection_engine.Reflection_engine_UI.dataset_ui import selected_report_view\nselected_report_view()",
            default_timeout=30,
        )
    else:
        app = AppTest.from_file(str(ui/'pages'/page), default_timeout=30)
    app.session_state['reflection_dataset_record']=record
    app.session_state['reflection_dataset_report_record']=report
    app.session_state['selected_run']=record.run_id
    app.session_state['reflection_uploaded']=True
    app.run()
    assert not app.exception and not app.json
    if page!='3_report.py':
        widget=next(w for w in app.selectbox if w.label=='Report agent type')
        widget.set_value(report.agent_types[1]['agent_type_id']).run()
        assert not app.exception and not app.json
        view=app.session_state['active_reflection_view']
        assert view.measurement['agent_types'][0]['agent_type_id']==report.agent_types[1]['agent_type_id']
        assert len(view.measurement['agent_types'])==1
        app.run()
        assert not app.exception


def test_single_scope_preflight_and_cross_type_collision(saved):
    record,_=saved
    report=reports.prepare_dataset_report(record)
    limit=max(p.stat().st_size for p in (record.run_dir/'dataset_cohorts').glob('*.json'))+1
    with pytest.raises(reports.MeasurementCapacityError,match='Report view for'):
        reports.load_report_scope(report,report.agent_types[0]['agent_type_id'],max_bytes=limit)
    # Recreate an unfinished report to inject a truncation collision in the
    # durable registry, without fabricating provider output or changing inputs.
    report.artifact_path.unlink()
    with sqlite3.connect(report.database_path) as db:
        second=report.agent_types[1]['agent_type_id']
        db.execute('DELETE FROM scopes WHERE type_id=?',(second,))
        db.execute('DELETE FROM report_rows WHERE type_id=?',(second,))
        db.execute('DELETE FROM identities WHERE type_id=?',(second,))
        saved_config=json.loads((record.run_dir/'dataset_cohorts'/(second+'-cohorts.json')).read_text())['configuration']
        db.execute('INSERT INTO identities VALUES(?,?,?,?)',('configuration',saved_config['configuration_id'],'0'*64,report.agent_types[0]['agent_type_id']))
    with pytest.raises(reports.ReportIntegrityError,match='collision'):reports.prepare_dataset_report(record)


def test_failure_messages_identify_the_actual_recovery():
    from reflection_engine.Reflection_engine_UI.dataset_ui import report_failure_message
    assert 'Citizen' in report_failure_message(reports.MissingReportControls('Apply controls for Citizen'))
    assert 'capacity' in report_failure_message(reports.MeasurementCapacityError('Citizen scope exceeds limit'))
    assert 'integrity' in report_failure_message(reports.ReportIntegrityError('Citizen checkpoint hash differs'))
    assert 'retry' in report_failure_message(OSError('disk offline'))


def test_historical_execution_audit_can_report_without_authorising_continuation(tmp_path,monkeypatch):
    from reflection_engine.Reflection_engine_main import dataset_measurement
    from reflection_engine.Reflection_engine_main.reflection_execution_store import ReflectionExecutionIncompatible
    from reflection_engine.tests.test_import_descriptor_integration import imported
    from reflection_engine.tests.test_reflection_execution_resume import _create_execution,_atomic_batch,_highlevel
    from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings
    runner,store,_,execution,_=_create_execution(tmp_path/'runs',imported(tmp_path).to_dict())
    measure=dataset_measurement.run_dataset_measurement
    def local(ref,**kwargs):
        kwargs['llm_options']={**kwargs.get('llm_options',{}),'atomic_batch_labeler':_atomic_batch,
            'hierarchical_llm':_highlevel,'semantic_embedding_callable':distinct_label_embeddings}
        return measure(ref,**kwargs)
    monkeypatch.setattr(dataset_measurement,'run_dataset_measurement',local)
    record=runner.execute(execution.run_id)
    for scope in record.measurement['agent_types']:
        dataset_measurement.build_dataset_cohorts(record.measurement,agent_type=scope['agent_type'],configuration={
            'run_id':record.measurement['run_id'],'agent_type':scope['agent_type'],
            'context_controls':dict(reports.core.DEFAULT_CONTEXT_CONTROLS),'controlled_highlevel_ids':[]},
            output_dir=record.run_dir/'dataset_cohorts')
    paths=[store._head_path(record.run_id),store._input_path(record.run_id)]
    monkeypatch.setattr('reflection_engine.Reflection_engine_main.reflection_execution_store.atomic_checkpoint_policy_sha256',
                        lambda:'f'*64)
    before={p:p.read_bytes() for p in paths}
    with pytest.raises(ReflectionExecutionIncompatible,match='processing rules'):
        store.load_frozen_input(record.run_id)
    assert store.load_frozen_input_for_reporting(record.run_id)['upgrade_policy'] is None
    report=reports.prepare_dataset_report(record)
    assert report.counts['observation_count']==12
    assert all(p.read_bytes()==value for p,value in before.items())
    # Reporting still rejects inconsistent policies and mutated frozen inputs.
    frozen=json.loads(paths[1].read_text());original_policy=frozen['policy_sha256'];frozen['policy_sha256']='2'*64
    paths[1].write_text(json.dumps(frozen))
    with pytest.raises(ReflectionExecutionIncompatible,match='policies differ'):
        store.load_frozen_input_for_reporting(record.run_id)
    frozen['policy_sha256']=original_policy;frozen['execution_json_sha256']='0'*64
    paths[1].write_text(json.dumps(frozen))
    with pytest.raises(ReflectionExecutionIncompatible,match='inputs no longer match'):
        store.load_frozen_input_for_reporting(record.run_id)
