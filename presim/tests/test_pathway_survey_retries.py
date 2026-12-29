"""Individual retry scheduling and durable operation boundaries (no providers)."""
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from test_pathway_survey_native import Fixture
from pre_simulation.pathway_builder.survey import api
from pre_simulation.pathway_builder.survey.harness import execution
from pre_simulation.pathway_builder.survey.resume import read_manifest, manifest_path
from pre_simulation.pathway_builder.survey.reader import SurveyReader
from pre_simulation.pathway_builder.survey.progress import compact_agent_view
from pre_simulation.shared.run_progress_panel import run_progress_view_html
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json


@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('failed_stage', ['memory', 'decomposition', 'retrieval', 'responder', 'saving'])
def test_retry_reuses_successful_operations(tmp_path, monkeypatch, failed_stage, batched):
    f = Fixture(tmp_path, monkeypatch, count=1, batched=batched)
    f.approve()
    failing = [True]
    calls = Counter()
    def hit(stage):
        calls[stage] += 1
        if failing[0] and stage == failed_stage:
            raise RuntimeError('Injected failure at ' + stage)
    memory = execution.project_memory
    def project(*args):
        hit('memory')
        return memory(*args)
    monkeypatch.setattr(execution, 'project_memory', project)
    dependencies = f.dependencies
    def deps(*args):
        value = dependencies(*args)
        for name, stage in [('decomposition_client', 'decomposition'), ('chat_client', 'responder')]:
            client = getattr(value, name)
            original = client.generate
            def generate(*args, original=original, stage=stage, **kwargs):
                hit(stage)
                return original(*args, **kwargs)
            client.generate = generate
        original_retrieve = execution.ChatRAG(value.rag_registry, value.rag_settings).retrieve
        def retrieve(**kwargs):
            hit('retrieval')
            return original_retrieve(**kwargs)
        value.retrieve = retrieve
        return value
    f.dependencies = deps
    commit = f.store.commit_agent
    def save(attempt, candidate, **kwargs):
        if candidate['next_question_index'] == 1 and candidate['status'] != 'failed':
            hit('saving')
        return commit(attempt, candidate, **kwargs)
    monkeypatch.setattr(f.store, 'commit_agent', save)
    f.run()
    assert f.store.state()['status'] == 'failed'
    assert f.store.agent('owner0')['next_question_index'] == 0
    before = calls.copy()
    failing[0] = False
    api.retry_survey(f.projects, f.pid, f.sid, f.store.state()['attempt_id'])
    f.run()
    assert f.store.state()['status'] == 'completed'
    ordered = ['memory', 'decomposition', 'retrieval', 'responder', 'saving']
    for operation in ordered:
        if batched:
            expected = (1 if operation in {'decomposition', 'saving'} else 3) + (operation == failed_stage)
        else:
            later_questions = 0 if operation == 'saving' else 2
            expected = before[operation] + later_questions + (ordered.index(operation) >= ordered.index(failed_stage))
        assert calls[operation] == expected, (operation, calls, before)
    assert len(f.store.agent('owner0')['answers']) == 3


def wait_until(predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    raise AssertionError('Timed out waiting for coordinator state')


def test_live_retry_runs_once_while_other_agent_continues(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2, concurrency=2)
    f.approve()
    f.fail = ('owner0', 'start')
    blocked, release = threading.Event(), threading.Event()
    dependencies = f.dependencies
    def deps(aid, callback):
        value = dependencies(aid, callback)
        if aid == 'owner1':
            original = value.chat_client.generate
            def generate(*args, **kwargs):
                blocked.set()
                assert release.wait(15)
                return original(*args, **kwargs)
            value.chat_client.generate = generate
        return value
    f.dependencies = deps
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(f.run)
        try:
            assert blocked.wait(5)
            wait_until(lambda: (f.store.checkpoint('owner0') or {}).get('status') == 'failed')
            attempt = f.store.state()['attempt_id']
            revision = f.store.checkpoint('owner0')['revision']
            assert f.store.state()['status'] == 'running'
            f.fail = None
            first = api.retry_survey_agent(f.projects, f.pid, f.sid, attempt, 'owner0', revision)
            assert first == api.retry_survey_agent(f.projects, f.pid, f.sid, attempt, 'owner0', revision)
            wait_until(lambda: f.store.checkpoint('owner0')['status'] == 'completed')
            assert f.store.checkpoint('owner1')['status'] == 'running'
            assert f.store.state()['attempt_id'] == attempt
            assert Counter(f.calls)[('owner0', 'start')] == 4  # three invalid responses, one recovery
            assert len(f.store.state()['retry_commands']) == 1
        finally:
            release.set()
        future.result(timeout=10)
    assert f.store.state()['status'] == 'completed'
    assert f.peak <= 2


def test_stopped_targeted_retry_preserves_other_failures(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=2)
    f.approve()
    def fail(*args):
        raise RuntimeError('Injected agent failure')
    f.run(execute_task=fail)
    old = f.store.state()['attempt_id']
    revision = f.store.checkpoint('owner0')['revision']
    identity = api.retry_survey_agent(f.projects, f.pid, f.sid, old, 'owner0', revision)
    assert identity == api.retry_survey_agent(f.projects, f.pid, f.sid, old, 'owner0', revision)
    view = SurveyReader(f.store.directory).progress()
    assert view['counts']['failed'] == 1 and view['counts']['queued'] == 1
    f.run()
    assert f.store.checkpoint('owner0')['status'] == 'completed'
    assert f.store.checkpoint('owner1')['status'] == 'failed'
    assert f.store.state()['status'] == 'failed'
    assert all(aid == 'owner0' for aid, _ in f.calls)
    with pytest.raises(RuntimeError):
        api.retry_survey_agent(f.projects, f.pid, f.sid, old, 'owner1', revision)
    api.retry_survey(f.projects, f.pid, f.sid, f.store.state()['attempt_id'])
    f.run()
    assert f.store.state()['status'] == 'completed'


@pytest.mark.parametrize('tamper', ['binding', 'object'])
def test_invalid_resume_artifacts_are_rejected(tmp_path, monkeypatch, tamper):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    f.fail = ('owner0', 'start')
    f.run()
    manifest = read_manifest(f.store, 'owner0')
    if tamper == 'binding':
        manifest['binding'] = 'wrong-owner'
        atomic_write_json(manifest_path(f.store, 'owner0'), manifest)
    else:
        f.store.objects.path(manifest['stages']['context']).write_text('{}')
    before = list(f.calls)
    f.fail = None
    api.retry_survey(f.projects, f.pid, f.sid, f.store.state()['attempt_id'])
    f.run()
    assert f.store.state()['status'] == 'failed'
    assert f.calls == before
    assert not f.store.agent('owner0')['answers']


def test_compact_card_terminal_state_and_escaping():
    for status, icon in [('failed', '!'), ('completed', '✓')]:
        view = compact_agent_view('<script>', 45, {'status': status}, {'question_index': 22, 'phase': 'answering'})
        html = run_progress_view_html(view)
        assert icon in html and '&lt;script&gt;' in html and '<script>' not in html
        assert 'mp-minor-list' not in html
        assert ('question 45 of 45' if status == 'completed' else 'question 23 of 45') in html


def test_accepted_command_prevents_shutdown_and_cancel_wins(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1)
    f.approve()
    f.fail = ('owner0', 'start')
    f.run()
    attempt = f.store.state()['attempt_id']
    f.store.update(attempt, status='running', phase='answering')
    record = f.store.checkpoint('owner0')
    with pytest.raises(RuntimeError):
        api.retry_survey_agent(f.projects, f.pid, f.sid, attempt, 'owner0', record['revision'] - 1)
    api.retry_survey_agent(f.projects, f.pid, f.sid, attempt, 'owner0', record['revision'])
    assert not f.store.finish_if_drained(attempt)
    assert f.store.claim_retries(attempt, {'owner0'}) == []
    api.cancel_survey(f.projects, f.pid, f.sid, attempt)
    assert f.store.claim_retries(attempt, set()) == []
    assert f.store.finish_if_drained(attempt)
    assert f.store.state()['status'] == 'cancelled'


def test_preview_reactivation_keeps_log_and_rejects_old_generation(tmp_path):
    from test_pathway_survey_preview import writer, event
    from pre_simulation.pathway_builder.survey.response_preview import read_preview
    obj = writer(tmp_path)
    obj.activate_agent('A', 1)
    obj.submit({**event('first output'), 'retry_generation': 1})
    obj.release_agent('A')
    obj._publish(obj._drain())
    assert 'A' not in obj.entries
    obj.activate_agent('A', 2)
    obj.submit({**event('stale output', call='old'), 'retry_generation': 1})
    obj.submit({**event('retry output', call='new'), 'retry_generation': 2})
    obj._publish(obj._drain())
    value = read_preview(tmp_path, project_id='1', sim_id='sim_1', attempt_id='attempt_1', agent_id='A')['snapshot']
    assert value['retry_generation'] == 2 and value['revision'] == 2
    assert [e['text'] for e in value['entries']] == ['first output', 'retry output']


def test_retry_without_stage_artifacts_restarts_unfinished_question(tmp_path, monkeypatch):
    f = Fixture(tmp_path, monkeypatch, count=1, batched=False)
    f.approve()
    def old_execution(invocation, record, source, shared, deps):
        deps.load_stage = lambda name: None
        deps.save_stage = lambda name, value: None
        return execution.execute_question(invocation, record, source, shared, deps)
    f.fail = ('owner0', 'follow')
    f.run(execute_task=old_execution)
    view = SurveyReader(f.store.directory).progress()
    assert not view['agents']['owner0']['has_saved_stages']
    before = f.store.agent('owner0')['answers']
    f.fail = None
    api.retry_survey(f.projects, f.pid, f.sid, f.store.state()['attempt_id'])
    f.run()
    assert f.store.state()['status'] == 'completed'
    assert f.store.agent('owner0')['answers'][:1] == before
