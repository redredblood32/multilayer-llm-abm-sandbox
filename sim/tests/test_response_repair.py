"""Offline coverage of the failure-only local repair across all response workflows."""
from copy import deepcopy
import json

import pytest

from simulation_engine.continuation import content_recovery
from simulation_engine.continuation.content_recovery import grant_content_repair
from simulation_engine.continuation.ledger import InvocationLedger, InvocationScope, invocation_scope
from simulation_engine.continuation.provider import (
    NeedsAttentionError, ProviderSuspension, StateIntegrityError,
)
from simulation_engine.continuation.store import ContinuationStore
from simulation_engine.llm.prepared_transport import StaticPreparedTransport
from simulation_engine.shared.response_repair import (
    RepairPolicy, Shape, best_match, names, repair_after_validation_failure, similarity,
)
from simulation_engine.sub_agents import generator_main as generator_module
from simulation_engine.sub_agents.agent_decomposition import Agent_decomposition
from simulation_engine.sub_agents.agent_memory import AgentMemoryError
from simulation_engine.sub_agents.agent_responder import Agent_responder
from simulation_engine.sub_agents.agent_summary import Agent_summary, SUMMARY_SCHEMA_VERSION
from simulation_engine.sub_agents.agent_task_planner import Agent_task_planner
from simulation_engine.sub_agents.agent_tool_execution import Agent_tool_execution
from simulation_engine.sub_agents.agent_tool_planner import (
    Agent_tool_planner, temporary_exit_instruction,
)
from simulation_engine.sub_agents.generator_main import (
    Generator, _DECISION_REPAIR_POLICY, _TOOL_REPAIR_POLICY, _tool_plan_repair_policy,
)


SCOPE = InvocationScope(3, 1, 3, 'citizens', 'agent', 'agent-8')
DOMAIN = 'has an emergency contacts list'
TYPO = 'has emergency contacts list'


class Rejected(ValueError):
    pass


def owned(path, owner):
    store = ContinuationStore(path)
    store.initialize_lineage('lineage', 'test-run')
    store.begin_owner_session({'session_id': owner})
    store.bind_epoch(store.epoch())
    return store


def response(content):
    return {'choices': [{'message': {'content': json.dumps(content)}}]}


def wrapped(store, transport, role):
    return InvocationLedger(store, lineage_id=store.lineage_id).wrap(role, lambda p: None, transport)


def count_helper(monkeypatch):
    calls = []
    original = content_recovery.repair_after_validation_failure

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(content_recovery, 'repair_after_validation_failure', counted)
    return calls


# ---------------------------------------------------------------- role harnesses


def decomposition_worker(llm, *, modern=True, profile=None):
    worker = Agent_decomposition.__new__(Agent_decomposition)
    worker.llm, worker.retry_count, worker.modern = llm, 3, modern
    worker.profile = {DOMAIN: 'Yes', 'age': 40} if profile is None else profile
    worker.current_task = {'task_id': 'T1', 'instruction': 'Would you evacuate early?'}
    worker.read_contract = lambda: ('Frozen decomposition', 'system')
    return worker


def decomposition_v2(llm):
    worker = decomposition_worker(llm)
    return worker.generate_decomposition(), worker


def decomposition_v1(llm):
    worker = decomposition_worker(llm, modern=False)
    return worker.generate_decomposition(), worker


def task_planner(llm):
    worker = Agent_task_planner.__new__(Agent_task_planner)
    worker.llm, worker.retry_count = llm, 3
    worker.authored_items_by_id = {'A1': {
        'kind': 'question', 'answer_slot_id': 'slot-1', 'answer_slot_basis': {'text': 'Leave?'}}}
    worker.read_contract = lambda: ('Frozen planning', 'system')
    return worker.plan_task(), worker


def responder(llm):
    worker = Agent_responder.__new__(Agent_responder)
    worker.llm, worker.retry_count = llm, 3
    worker.current_task = {'task_id': 'T1', 'outcome_contract': {
        'mode': 'catalogue', 'options': [{'key': 'LEAVE', 'label': 'Leave now'}]}}
    worker.evidence_catalog = {'V1': {}, 'P1': {}}
    worker.read_contract = lambda: ('Frozen responder', 'system')
    return worker.generate_response(), worker


EXIT_RULES = {'enabled': True, 'current_color': 'yellow', 'rules': [
    {'rule_id': 'exit_1', 'exit_colors': ['yellow'], 'return_colors': ['blue'],
     'condition': 'EVACUATE_EARLY selected.'}]}


def planner_worker(llm, *, exits=True):
    worker = Agent_tool_planner.__new__(Agent_tool_planner)
    worker.completed_task_ids = ['T1', 'T2']
    worker.parent_task_ids = ['T1', 'T2']
    worker._completed_task_id_set = {'T1', 'T2'}
    worker.max_tool_tasks = 50
    worker.visible_receiver_ids = []
    worker._visible_receiver_keys = set()
    worker.self_termination = {'enabled': False, 'condition': None}
    worker.temporary_exit = deepcopy(EXIT_RULES) if exits else {
        'enabled': False, 'current_color': None, 'rules': []}
    worker.retry_count = 3
    worker.read_contract = lambda: ('Frozen tool plan', 'system')
    worker.llm = llm
    return worker


def tool_planner_v4(llm):
    worker = planner_worker(llm)
    return worker.generate_plan(), worker


def tool_planner_v3(llm):
    worker = planner_worker(llm, exits=False)
    return worker.generate_plan(), worker


def tool_execution(llm):
    worker = Agent_tool_execution.__new__(Agent_tool_execution)
    worker.llm, worker.retry_count, worker.execution_history = llm, 3, []
    worker._candidate_task_id = lambda payload: 'TP1'
    worker._candidate_source_task_id = lambda payload: 'T1'
    worker.validate_context = lambda payload: {'current_tool_task': {
        'tool_task_id': 'TP1', 'source_task_id': 'T1', 'receiver_id': 'agent_2', 'kind': 'dock'}}
    worker.read_contract = lambda context: ('Frozen tool execution', 'system')
    return worker.execute({}), worker


def summary(llm, acceptance_check=None, retry_count=3):
    class Worker(Agent_summary):
        def __init__(self):
            self.llm, self.retry_count = llm, retry_count

        def _validate_input(self, payload):
            return dict(payload)

        def read_contract(self, context):
            return 'Frozen summary', 'system'

    worker = Worker()
    payload = {'range': {'from_decision_point': 1, 'to_decision_point': 1}, 'decision_points': [
        {'decision_point': 1, 'final_ABM_snapshot': {'reciever_id': 'kept'}, 'memory_units': []}]}
    return worker.summarize(payload, acceptance_check), worker


def generator_stage(llm, validator, policy, stage):
    worker = Generator.__new__(Generator)
    worker.internal_memory_stream = {'stage_attempts': {}}
    worker.local_repairs = []
    worker._stage_llm = lambda name: llm
    value = worker._call_stage(
        stage=stage, contract={'system_message': 'system', 'prompt': '{{task}}'},
        context={'activation_context': {'decision_point': 3}},
        validator=validator, repair_policy=policy)
    return value, worker


def generator_decision(llm):
    return generator_stage(llm, Generator._validate_decision, _DECISION_REPAIR_POLICY, 'decision')


def generator_planner(llm):
    worker = Generator.__new__(Generator)
    worker.id = 'generator-1'
    worker.max_tool_tasks = 50
    return generator_stage(
        llm,
        lambda value: worker._validate_tool_plan(
            value, ['agent_2'], decision_status='action_required', tracking_channels=('snapshot',)),
        _tool_plan_repair_policy(('snapshot',)), 'tool_planning')


def generator_tool(llm):
    return generator_stage(
        llm, lambda value: Generator._validate_tool(value, 'agent_2'),
        _TOOL_REPAIR_POLICY, 'tool_builder:1')


def plan(**overrides):
    body = {
        'plan_title': 'Early evacuation without sharing',
        'dispositions': [
            {'source_task_id': task, 'decision': 'no_action', 'reason': 'Sharing declined.',
             'group_id': None} for task in ('T1', 'T2')],
        'groups': [],
        'tasks': [{
            'kind': 'temporary_exit', 'tool_task_id': 'TP1', 'group_id': None,
            'source_task_id': None, 'receiver_id': 'temporary_exit', 'rule_id': 'exit_1',
            'instruction': temporary_exit_instruction('exit_1')}],
        'no_action_reason': 'Sharing declined.',
        'termination_decision': {'decision': 'continue', 'reason': 'Disabled.', 'tool_task_id': None},
        'temporary_exit_decision': {'decision': 'temporary_exit', 'reason': 'Early evacuation.',
                                    'tool_task_id': 'TP1', 'rule_id': 'exit_1'},
    }
    body.update(overrides)
    return {'tool_plan': body}


V3_PLAN = {'tool_plan': {
    'plan_title': 'Nothing to do',
    'dispositions': plan()['tool_plan']['dispositions'],
    'groups': [], 'tasks': [], 'no_action_reason': 'Nothing to share.',
    'termination_decision': {'decision': 'continue', 'reason': 'Disabled.', 'tool_task_id': None}}}
SUMMARY = {'schema_version': SUMMARY_SCHEMA_VERSION, 'memory_summary': {
    'range': {'from_decision_point': 1, 'to_decision_point': 1},
    'decision_points': [{'decision_point': 1, 'final_ABM_snapshot': {'reciever_id': 'kept'},
                         'summary_content': {'messages_received': [], 'tasks_and_decisions': [],
                                             'delivery_outcomes': [], 'unresolved_items': []}}]}}
OUTCOME = {'key': 'LEAVE', 'label': 'Leave now'}
RESPONSE = {'outcome': OUTCOME, 'story': 'You leave at once with your family.',
            'evidence_chain': ['V1'],
            'reasoning_steps': [{'evidence_id': 'V1', 'stage': 'decision', 'contribution': 'Risk.'}]}
TASK = {'task_id': 'T1', 'authored_item_id': 'A1', 'kind': 'question', 'title': 'Leave',
        'instruction': 'Will you leave?',
        'outcome_contract': {'mode': 'catalogue', 'options': [OUTCOME]}}


def renamed(value, **renames):
    """Deep-copy ``value`` with each key=new_key applied wherever the key appears once."""
    text = json.dumps(value)
    for old, new in renames.items():
        text = text.replace(f'"{old}"', f'"{new}"')
    return json.loads(text)


# name, runner, role, stage, valid response, response that needs the helper
WORKFLOWS = {
    'decomposition_v2': (decomposition_v2, 'decomposition', 'agent_decomposition',
        {'decomposition': {'tier_1': [{'domain': DOMAIN, 'role': 'context', 'queries': ['Why?']}],
                           'tier_2': []}},
        {'decomposition': {'tier_1': [{'domain': TYPO, 'role': 'context', 'queries': ['Why?']}],
                           'tier_2': []}}),
    'decomposition_v1': (decomposition_v1, 'decomposition', 'agent_decomposition',
        {'decomposition': {'profile_fields': [{'domain': DOMAIN, 'role': 'context'}],
                           'queries': [{'domains': [DOMAIN], 'question': 'Why?'}]}},
        {'decomposition': {'profile_fields': [{'domain': TYPO, 'role': 'context'}],
                           'queries': [{'domains': [TYPO], 'question': 'Why?'}]}}),
    'task_planner': (task_planner, 'planner', 'agent_task_planner',
        {'highlevel_plan': {'plan_title': 'Plan', 'tasks': [TASK]}},
        {'highlevel_plan': {'plan_title': 'Plan', 'tasks': [
            renamed(TASK, authored_item_id='authored_itemid')]}}),
    'responder': (responder, 'responder', 'agent_responder', RESPONSE,
        renamed(RESPONSE, reasoning_steps='reasoning_step', contribution='contributions')),
    'tool_planner_v4': (tool_planner_v4, 'tool_planner', 'agent_tool_planner', plan(),
        renamed(plan(), dispositions='disposition', temporary_exit_decision='temporary_exit_decisions')),
    'tool_planner_v3': (tool_planner_v3, 'tool_planner', 'agent_tool_planner', V3_PLAN,
        renamed(V3_PLAN, no_action_reason='no_action_reasons')),
    'tool_execution': (tool_execution, 'tool_execution', 'agent_tool_execution',
        {'tool': {'receiver_id': 'agent_2', 'content': [{'reciever_id': 'payload'}]}},
        {'tool': {'reciever_id': 'agent_2', 'content': [{'reciever_id': 'payload'}]}}),
    'summary': (summary, 'summary', 'agent_summary', SUMMARY,
        renamed(SUMMARY, summary_content='summary_contents', decision_points='decisions_points')),
    'generator_decision': (generator_decision, 'planner', 'generator_decision',
        {'decision': {'status': 'no_action', 'objective': None, 'reason': 'Nothing new.'}},
        {'decision': {'status': 'no_action', 'objectives': None, 'reason': 'Nothing new.'}}),
    'generator_planner': (generator_planner, 'planner', 'generator_tool_planning',
        {'tool_plan': {'tasks': [{'tool_task_id': 'GT1', 'receiver_id': 'agent_2', 'instruction': 'Warn.'}],
                       'tracking_update': {'snapshot': {'tool_taskid': 'opaque'}}}},
        {'tool_plans': {'tasks': [{'tool_taskid': 'GT1', 'receiver_id': 'agent_2', 'instruction': 'Warn.'}],
                        'tracking_update': {'snapshot': {'tool_taskid': 'opaque'}}}}),
    'generator_tool': (generator_tool, 'planner', 'generator_tool_builder:1',
        {'tool': {'receiver_id': 'agent_2', 'content': ['Evacuate.']}},
        {'tool': {'receiver_id': 'agent_2', 'contents': ['Evacuate.']}}),
}
ALL = list(WORKFLOWS)


@pytest.fixture(autouse=True)
def no_generator_backoff(monkeypatch):
    monkeypatch.setattr(generator_module, 'DEFAULT_RETRY_INITIAL_DELAY', 0)


# ----------------------------------------------------------------- pure matching


def table(scores):
    return lambda left, right: scores[right]


def test_handoff_example_scores_as_specified():
    assert similarity(TYPO, DOMAIN) == pytest.approx(0.9474, abs=1e-4)
    match = best_match(TYPO, names([DOMAIN, 'age']))
    assert match.target == DOMAIN and match.runner_up <= 0.2


def test_missing_and_extra_articles_and_genuine_typos_match():
    assert best_match('has a emergency contacts list', names([DOMAIN])).target == DOMAIN
    assert best_match('has an emergency contact list', names([DOMAIN])).target == DOMAIN
    assert best_match('reciever_id', names(['receiver_id', 'content'])).target == 'receiver_id'


def test_case_and_whitespace_keep_the_canonical_spelling():
    assert best_match('  Has An   EMERGENCY contacts list ', names([DOMAIN])).target == DOMAIN


def test_exact_names_are_never_remapped():
    assert best_match('content', names(['content', 'contents'])) is None


@pytest.mark.parametrize('scores,expected', [
    ({'a': 0.90, 'b': 0.85}, 'a'),   # both inclusive boundaries
    ({'a': 0.8999, 'b': 0.1}, None),
    ({'a': 0.95, 'b': 0.9001}, None),
    ({'a': 0.95, 'b': 0.95}, None),
])
def test_threshold_and_margin_boundaries(scores, expected):
    match = best_match('x', names(scores), scorer=table(scores))
    assert (match.target if match else None) == expected


def test_a_sole_candidate_must_still_meet_the_threshold():
    assert best_match('x', names(['a']), scorer=table({'a': 0.8999})) is None
    assert best_match('x', names(['a']), scorer=table({'a': 0.90})).target == 'a'
    assert best_match('x', names([])) is None


def test_weak_matches_do_not_correct():
    assert best_match('favourite colour', names([DOMAIN, 'age'])) is None


def test_candidates_colliding_after_folding_tie_and_are_refused():
    assert best_match('Has Pets', names(['has pets', 'HAS PETS'])) is None


# ---------------------------------------------------------------- bounded traversal


def repaired(parsed, shape, rules=(), validate=lambda value: value):
    return repair_after_validation_failure(
        parsed, initial_error=Rejected('first'), policy=RepairPolicy('test', shape, rules),
        validate=validate)


def test_no_correction_keeps_original_error_and_never_revalidates():
    def validate(value):
        raise AssertionError('must not revalidate')
    error = repaired({'unknown thing': 1}, Shape(names(['content'])), validate=validate).error
    assert str(error) == 'first'


def test_unknown_fields_stay_and_no_key_is_dropped():
    outcome = repaired({'contents': 1, 'unrelated': 2}, Shape(names(['content'])))
    assert outcome.normalized == {'content': 1, 'unrelated': 2}


def test_rename_never_overwrites_an_existing_canonical_field():
    outcome = repaired({'content': 1, 'contents': 2}, Shape(names(['content'])))
    assert not outcome.corrections


def test_two_sources_never_merge_into_one_target():
    outcome = repaired({'contents': 1, 'contentt': 2}, Shape(names(['content'])))
    assert not outcome.corrections


def test_reference_list_keeps_order_and_duplicates_are_left_for_the_validator():
    shape = Shape(names(['domains']), references={'domains': names([DOMAIN, 'age'])})
    outcome = repaired({'domains': ['age', TYPO]}, shape)
    assert outcome.normalized == {'domains': ['age', DOMAIN]}
    assert not repaired({'domains': [DOMAIN, TYPO]}, shape).corrections


def test_nested_keys_use_their_own_location_only():
    shape = Shape(names(['outer']), objects={'outer': Shape(names(['inner']))})
    outcome = repaired({'outer': {'outer_': 1, 'inners': 2}}, shape)
    assert outcome.normalized == {'outer': {'outer_': 1, 'inner': 2}}


def test_corrected_parent_reveals_its_registered_child():
    shape = Shape(names(['tool_plan']), objects={'tool_plan': Shape(names(['tasks']))})
    outcome = repaired({'tool_plans': {'taskss': []}}, shape)
    assert outcome.normalized == {'tool_plan': {'tasks': []}}
    assert [c['path'] for c in outcome.corrections] == ['/tool_plans', '/tool_plan/taskss']


def test_arbitrary_nested_objects_are_never_entered():
    shape = Shape(names(['tool']), objects={'tool': Shape(names(['content']))})
    payload = {'tool': {'contents': [{'contents': 1}], 'other': {'contents': 2}}}
    assert repaired(payload, shape).normalized == {
        'tool': {'content': [{'contents': 1}], 'other': {'contents': 2}}}


def test_input_is_unchanged_even_when_the_validator_mutates_its_copy():
    parsed = {'contents': {'nested': [1]}}
    original = deepcopy(parsed)

    def validate(value):
        value['content']['nested'].clear()
        value.clear()
        return {'ok': True}

    assert repaired(parsed, Shape(names(['content'])), validate=validate).valid
    assert parsed == original


def test_changed_candidate_with_another_fault_still_fails_validation():
    def validate(value):
        raise Rejected('still invalid')
    outcome = repaired({'contents': 1}, Shape(names(['content'])), validate=validate)
    assert not outcome.valid and str(outcome.error) == 'still invalid'
    assert len(outcome.corrections) == 1


def test_unexpected_validator_exception_propagates():
    def validate(value):
        raise KeyError('bug')
    with pytest.raises(KeyError):
        repaired({'contents': 1}, Shape(names(['content'])), validate=validate)


# ---------------------------------------------------------------- deterministic rules


def planned(worker, value):
    calls = []

    def llm(payload):
        calls.append(payload)
        return json.dumps(value)

    worker.llm = llm
    return worker.generate_plan(), calls


def with_null_rule_ids(body=None):
    body = deepcopy(body or plan())
    for row in body['tool_plan']['dispositions']:
        row['rule_id'] = None
    return body


def test_null_disposition_rule_ids_are_removed_in_one_call():
    result, calls = planned(planner_worker(None), with_null_rule_ids())
    assert len(calls) == 1
    assert all(set(d) == {'source_task_id', 'decision', 'reason', 'group_id'}
               for d in result['dispositions'])


@pytest.mark.parametrize('value', ['exit_1', 0, False, ''])
def test_non_null_disposition_rule_id_is_never_removed(value):
    body = plan()
    body['tool_plan']['dispositions'][0]['rule_id'] = value
    with pytest.raises(Exception):
        planned(planner_worker(None), body)


def test_other_disposition_extras_stay_invalid():
    body = plan()
    body['tool_plan']['dispositions'][0]['note'] = None
    with pytest.raises(Exception):
        planned(planner_worker(None), body)


def test_exit_task_rule_id_is_left_alone():
    result, _ = planned(planner_worker(None), with_null_rule_ids())
    assert result['tasks'][0]['rule_id'] == 'exit_1'


CANONICAL = temporary_exit_instruction('exit_1')


@pytest.mark.parametrize('instruction', [
    CANONICAL[:-1] + ' .',
    'Build exactly { "receiver_id": "temporary_exit", "content": [ { "rule_id": "exit_1" } ] }.',
    'Build exactly {"content":[{"rule_id":"exit_1"}],"receiver_id":"temporary_exit"}.',
    'Build exactly: {"receiver_id":"temporary_exit","content":[{"rule_id":"exit_1"}]}',
    'Build exactly `{"receiver_id":"temporary_exit","content":[{"rule_id":"exit_1"}]}`.',
])
def test_equivalent_exit_instruction_is_canonicalized(instruction):
    body = plan()
    body['tool_plan']['tasks'][0]['instruction'] = instruction
    result, calls = planned(planner_worker(None), body)
    assert result['tasks'][0]['instruction'] == CANONICAL and len(calls) == 1


@pytest.mark.parametrize('instruction', [
    'Build exactly {"receiver_id":"temporary_exit","content":[{"rule_id":"exit_2"}]}.',
    'Build exactly {"receiver_id":"terminate","content":[{"rule_id":"exit_1"}]}.',
    'Build exactly {"receiver_id":"temporary_exit","content":[{"rule_id":1}]}.',
    'Build exactly {"receiver_id":"temporary_exit","content":{"rule_id":"exit_1"}}.',
    'Build exactly {"receiver_id":"temporary_exit","content":[{"rule_id":"exit_1"},{"rule_id":"exit_1"}]}.',
    'Build exactly {"receiver_id":"temporary_exit","receiver_id":"temporary_exit","content":[{"rule_id":"exit_1"}]}.',
    'Build exactly {"receiver_id":"temporary_exit","content":[{"rule_id":"exit_1"}],}.',
    'Build exactly {"receiver_id":"temporary_exit","content":[{"rule_id":"exit_1"}]}. Then tell Agent 7.',
    'Please leave: {"receiver_id":"temporary_exit","content":[{"rule_id":"exit_1"}]}',
])
def test_different_or_ambiguous_exit_instruction_is_not_repaired(instruction):
    body = plan()
    body['tool_plan']['tasks'][0]['instruction'] = instruction
    with pytest.raises(Exception, match='temporary-exit instruction|canonical'):
        planned(planner_worker(None), body)


def test_exit_rule_is_never_chosen_from_similarity():
    body = plan()
    body['tool_plan']['tasks'][0]['rule_id'] = 'exit_11'
    body['tool_plan']['temporary_exit_decision']['rule_id'] = 'exit_11'
    with pytest.raises(Exception):
        planned(planner_worker(None), body)


def test_termination_instruction_is_not_eligible():
    worker = planner_worker(None)
    assert worker._repair_policy().rules[1].__name__ == '_canonicalize_exit_instructions'
    worker.self_termination = {'enabled': True, 'condition': 'Finished.'}
    body = plan(tasks=[{
        'kind': 'terminate_self', 'tool_task_id': 'TP1', 'group_id': None, 'source_task_id': None,
        'receiver_id': 'terminate', 'rule_id': None,
        'instruction': 'Build exactly {"receiver_id": "terminate", "content": ["TRUE"]}.'}],
        termination_decision={'decision': 'terminate', 'reason': 'Done.', 'tool_task_id': 'TP1'},
        temporary_exit_decision={'decision': 'continue', 'reason': 'No.', 'tool_task_id': None,
                                 'rule_id': None})
    with pytest.raises(Exception):
        planned(worker, body)


# ------------------------------------------------- field and punctuation repairs


def test_repair_contacts_field():
    worker = decomposition_worker(lambda payload: json.dumps(WORKFLOWS['decomposition_v2'][4]))
    assert worker.generate_decomposition()['profile_fields'] == [{'domain': DOMAIN, 'role': 'context'}]
    assert worker.local_repairs[0]['corrections'][0]['path'] == '/decomposition/tier_1/0/domain'


def test_repair_null_fields_and_exit_punctuation():
    body = with_null_rule_ids()
    body['tool_plan']['tasks'][0]['instruction'] = CANONICAL[:-1] + ' .'
    worker = planner_worker(None)
    result, calls = planned(worker, body)
    assert len(calls) == 1
    assert [d['decision'] for d in result['dispositions']] == ['no_action', 'no_action']
    assert result['temporary_exit_decision']['rule_id'] == 'exit_1'
    assert {c['rule'] for c in worker.local_repairs[0]['corrections']} == {
        'drop_null_field', 'canonical_exit_instruction'}


def test_null_field_repair_preserves_sharing_choice_and_canonical_exit():
    body = with_null_rule_ids()
    body['tool_plan']['dispositions'][0]['reason'] = 'SHARE_STRATEGY, nobody connected.'
    worker = planner_worker(None)
    result, _ = planned(worker, body)
    assert result['dispositions'][0]['reason'] == 'SHARE_STRATEGY, nobody connected.'
    assert result['tasks'][0]['instruction'] == CANONICAL
    assert {c['rule'] for c in worker.local_repairs[0]['corrections']} == {'drop_null_field'}


def test_responder_evidence_and_stage_errors_are_not_reinterpreted():
    for value in (
        {**RESPONSE, 'evidence_chain': ['V11'], 'reasoning_steps': [
            {'evidence_id': 'V11', 'stage': 'decision', 'contribution': 'Risk.'}]},
        {**RESPONSE, 'reasoning_steps': [
            {'evidence_id': 'V1', 'stage': 'decisions', 'contribution': 'Risk.'}]},
        {**RESPONSE, 'outcome': {'key': 'LEAVES', 'label': 'Leave now'}},
    ):
        calls = []

        def llm(payload):
            calls.append(payload)
            return json.dumps(value)

        with pytest.raises(Exception):
            responder(llm)
        assert len(calls) == 3


def test_reserved_tool_execution_payload_is_not_fuzzy_repaired():
    assert Agent_tool_execution._repair_policy('temporary_exit').root.objects == {}
    assert Agent_tool_execution._repair_policy('terminate_self').root.objects == {}


def test_locked_receiver_value_is_never_corrected():
    calls = []

    def llm(payload):
        calls.append(payload)
        return json.dumps({'tool': {'receiver_id': 'agent_22', 'content': ['Go.']}})

    with pytest.raises(Exception):
        tool_execution(llm)
    assert len(calls) == 3


def test_generator_opaque_payloads_stay_unchanged():
    value, _ = generator_planner(lambda payload: json.dumps(WORKFLOWS['generator_planner'][4]))
    assert value['tracking_update'] == {'snapshot': {'tool_taskid': 'opaque'}}


def test_decomposition_candidates_come_from_the_current_profile_only():
    worker = decomposition_worker(None, profile={'age': 40})
    payload = deepcopy(WORKFLOWS['decomposition_v2'][4])
    worker.llm = lambda request: json.dumps(payload)
    with pytest.raises(Exception, match='Decomposition failed'):
        worker.generate_decomposition()


# --------------------------------------------------------------- workflow coverage


@pytest.mark.parametrize('name', ALL)
def test_valid_response_never_invokes_the_helper(name, monkeypatch):
    run, _, _, valid, _ = WORKFLOWS[name]
    helper, calls = count_helper(monkeypatch), []

    def llm(payload):
        calls.append(payload)
        return json.dumps(valid)

    _, worker = run(llm)
    assert not helper and len(calls) == 1 and worker.local_repairs == []


@pytest.mark.parametrize('name', ALL)
def test_corrected_response_uses_one_call_and_equals_the_valid_result(name, monkeypatch):
    run, _, _, valid, broken = WORKFLOWS[name]
    helper, calls = count_helper(monkeypatch), []

    def llm(payload):
        calls.append(payload)
        return json.dumps(broken)

    result, worker = run(llm)
    expected, _ = run(lambda payload: json.dumps(valid))
    strip = lambda value: {k: v for k, v in value.items() if k != 'attempts'}
    assert strip(result) == strip(expected)
    assert len(calls) == 1 and len(helper) == 1
    assert worker.local_repairs[0]['status'] == 'accepted'


@pytest.mark.parametrize('name', ALL)
def test_corrected_attempt_has_one_verdict_and_replays_without_a_model_call(name, tmp_path):
    run, role, stage, _, broken = WORKFLOWS[name]
    transport = StaticPreparedTransport(default_response=response(broken))
    path = tmp_path/'db'
    with owned(path, 'first') as store:
        with invocation_scope(SCOPE):
            first, _ = run(wrapped(store, transport, role))
        verdicts = [r['payload'] for r in store.control_records('content_validation')]
        assert [(v['status'], v['attempt']) for v in verdicts] == [('valid', 1)]
        repairs = [r['payload'] for r in store.control_records('content_local_repair')]
        assert len(repairs) == 1 and repairs[0]['stage'] == stage
        assert repairs[0]['normalized_digest'] == verdicts[0]['normalized_digest']
        assert repairs[0]['invocation_id'] == verdicts[0]['invocation_id']
        store.end_owner_session('first', reason='pause')
    with owned(path, 'second') as store:
        with invocation_scope(SCOPE):
            second, _ = run(wrapped(store, transport, role))
        assert second == first and len(transport.dispatched) == 1
        assert len(store.control_records('content_validation')) == 1
        assert len(store.control_records('content_local_repair')) == 1


def test_record_keeps_changed_snippets_only(tmp_path):
    transport = StaticPreparedTransport(default_response=response(WORKFLOWS['decomposition_v2'][4]))
    secret = 'do-not-copy-this-profile-value'
    with owned(tmp_path/'db', 'first') as store:
        worker = decomposition_worker(wrapped(store, transport, 'decomposition'),
                                      profile={DOMAIN: secret})
        with invocation_scope(SCOPE):
            worker.generate_decomposition()
        record = store.control_records('content_local_repair')[0]['payload']
    assert secret not in json.dumps(record)
    assert record['policy_version'] == 'response_repair.v1'
    assert record['corrections'] == [{
        'path': '/decomposition/tier_1/0/domain', 'rule': 'reference', 'original': TYPO,
        'replacement': DOMAIN, 'score': 0.9474, 'runner_up': record['corrections'][0]['runner_up']}]
    assert 'Frozen decomposition' not in json.dumps(record)


def test_crash_between_repair_record_and_verdict_replays_cleanly(tmp_path, monkeypatch):
    class Crash(BaseException):
        pass

    transport = StaticPreparedTransport(default_response=response(WORKFLOWS['decomposition_v2'][4]))
    path = tmp_path/'db'
    with owned(path, 'first') as store:
        def crash(self, normalized):
            raise Crash()
        with monkeypatch.context() as patch:
            patch.setattr(content_recovery.ContentStage, 'accept', crash)
            with invocation_scope(SCOPE), pytest.raises(Crash):
                decomposition_v2(wrapped(store, transport, 'decomposition'))
        assert len(store.control_records('content_local_repair')) == 1
        assert not store.control_records('content_validation')
        store.end_owner_session('first', reason='crash')
    with owned(path, 'second') as store:
        with invocation_scope(SCOPE):
            decomposition_v2(wrapped(store, transport, 'decomposition'))
        assert len(transport.dispatched) == 1
        assert len(store.control_records('content_local_repair')) == 1
        assert [r['payload']['status'] for r in store.control_records('content_validation')] == ['valid']


def test_replay_reaching_a_different_repair_stays_stopped(tmp_path):
    transport = StaticPreparedTransport(default_response=response(WORKFLOWS['decomposition_v2'][4]))
    path = tmp_path/'db'
    with owned(path, 'first') as store:
        with invocation_scope(SCOPE):
            decomposition_worker(wrapped(store, transport, 'decomposition')).generate_decomposition()
        store.end_owner_session('first', reason='pause')
    with owned(path, 'second') as store:
        worker = decomposition_worker(wrapped(store, transport, 'decomposition'),
                                      profile={'has a emergency contacts list': 'Yes'})
        with invocation_scope(SCOPE), pytest.raises(StateIntegrityError):
            worker.generate_decomposition()
        assert len(store.control_records('content_local_repair')) == 1


def test_failed_candidate_feeds_latest_error_into_the_next_model_attempt(tmp_path):
    broken = {'decomposition': {'tier_1': [
        {'domain': 'favourite colour', 'role': 'context', 'queriess': ['Why?']}], 'tier_2': []}}
    valid = WORKFLOWS['decomposition_v2'][3]
    responses = [response(broken), response(valid)]

    class Sequence(StaticPreparedTransport):
        def dispatch(self, prepared):
            self.default_response = responses[min(len(self.dispatched), 1)]
            return super().dispatch(prepared)

    transport = Sequence(default_response=responses[0])
    with owned(tmp_path/'db', 'first') as store:
        with invocation_scope(SCOPE):
            worker = decomposition_worker(wrapped(store, transport, 'decomposition'))
            assert worker.generate_decomposition()['attempts'] == 2
        assert [(r['payload']['status'], r['payload']['attempt'])
                for r in store.control_records('content_validation')] == [('invalid', 1), ('valid', 2)]
        repair = store.control_records('content_local_repair')[0]['payload']
        assert repair['status'] == 'rejected' and repair['normalized_digest'] is None
        assert repair['attempt'] == 1
    retry = transport.dispatched[1].decode()
    assert 'favourite colour' in retry and 'queriess' not in repair['final_error']
    assert 'Frozen decomposition' in retry


def test_unrepairable_response_exhausts_then_continue_keeps_its_fresh_allowance(tmp_path):
    bad = {'decomposition': {'tier_1': [
        {'domain': 'favourite colour', 'role': 'context', 'queries': []}], 'tier_2': []}}
    transport = StaticPreparedTransport(default_response=response(bad))
    with owned(tmp_path/'db', 'first') as store:
        with invocation_scope(SCOPE), pytest.raises(NeedsAttentionError) as failure:
            decomposition_v2(wrapped(store, transport, 'decomposition'))
        assert len(transport.dispatched) == 3
        assert not store.control_records('content_local_repair')
        assert grant_content_repair(store, failure.value.detail, actor='continue')
        transport.default_response = response(WORKFLOWS['decomposition_v2'][4])
        with invocation_scope(SCOPE):
            decomposition_v2(wrapped(store, transport, 'decomposition'))
        assert len(transport.dispatched) == 4
        assert len(store.control_records('content_repair_grant')) == 1
        last = store.control_records('content_validation')[-1]['payload']
        assert (last['status'], last['episode'], last['attempt']) == ('valid', 1, 1)
        assert store.control_records('content_local_repair')[0]['payload']['episode'] == 1


def test_parse_failure_never_reaches_the_field_helper(monkeypatch):
    helper = count_helper(monkeypatch)
    with pytest.raises(Exception, match='Decomposition failed'):
        decomposition_v2(lambda payload: '{"decomposition": {"tier_1": [], "tier_1": []}')
    assert not helper


def test_response_without_a_json_object_keeps_its_original_error():
    worker = decomposition_worker(lambda payload: 'I would rather not.')
    with pytest.raises(Exception, match='Decomposition failed'):
        worker.generate_decomposition()
    assert 'NoneType' not in worker.last_error and worker.local_repairs == []
    array = decomposition_worker(lambda payload: '[1, 2]')
    with pytest.raises(Exception, match='Decomposition failed'):
        array.generate_decomposition()
    assert 'NoneType' not in array.last_error and array.local_repairs == []


def test_duplicate_keys_stay_a_strict_parse_failure(monkeypatch):
    helper = count_helper(monkeypatch)
    raw = '{"decomposition": {"tier_1": [], "tier_1": [], "tier_2": []}}'
    with pytest.raises(Exception, match='Decomposition failed'):
        decomposition_v2(lambda payload: raw)
    assert not helper


def test_provider_suspension_and_integrity_never_reach_the_helper(monkeypatch):
    helper = count_helper(monkeypatch)
    for failure in (ProviderSuspension('paused'), StateIntegrityError('bad state')):
        def llm(payload):
            raise failure
        with pytest.raises(type(failure)):
            decomposition_v2(llm)
    assert not helper


def test_non_validation_error_keeps_the_existing_retry_path(monkeypatch):
    helper = count_helper(monkeypatch)
    with monkeypatch.context() as patch:
        def boom(self, raw):
            raise RuntimeError('programmer failure')
        patch.setattr(Agent_decomposition, 'parse_response', boom)
        with pytest.raises(Exception, match='Decomposition failed'):
            decomposition_v2(lambda payload: '{}')
    assert not helper


def test_helper_runs_once_per_output_without_a_recursive_loop(monkeypatch):
    helper, calls = count_helper(monkeypatch), []
    broken = {'decomposition': {'tier_1': [
        {'domain': 'favourite colour', 'role': 'context', 'queriess': []}], 'tier_2': []}}

    def llm(payload):
        calls.append(payload)
        return json.dumps(broken)

    with pytest.raises(Exception, match='Decomposition failed'):
        decomposition_v2(llm)
    assert len(calls) == 3 and len(helper) == 3


def test_executor_result_validation_does_not_run_the_helper_again(monkeypatch):
    worker = planner_worker(None)
    worker.tool_plan = {'status': 'planned', 'tasks': [{
        'kind': 'dock', 'tool_task_id': 'TP1', 'receiver_id': 'agent_2', 'status': 'pending'}]}
    worker.current_decision_point, worker.current_tick = 3, 1
    worker.ABM_snapshot, worker.network_snapshot = None, None
    worker.executor = lambda payload: {'tool': {'reciever_id': 'agent_2', 'content': ['Go.']}}
    helper = count_helper(monkeypatch)
    result = worker.execute_plan()
    assert result['tasks'][0]['status'] == 'failed' and not helper


def test_public_parsers_still_validate_without_repairing():
    worker = decomposition_worker(None)
    with pytest.raises(ValueError):
        worker.parse_response(json.dumps(WORKFLOWS['decomposition_v2'][4]))
    with pytest.raises(ValueError):
        planner_worker(None).parse_response(with_null_rule_ids())


@pytest.mark.parametrize('needs_repair', [False, True])
def test_summary_acceptance_passes_once_before_repair_is_accepted(tmp_path, needs_repair):
    body = WORKFLOWS['summary'][4 if needs_repair else 3]
    transport = StaticPreparedTransport(default_response=response(body))
    checked = []
    with owned(tmp_path/'db', 'first') as store:
        with invocation_scope(SCOPE):
            result, _ = summary(wrapped(store, transport, 'summary'), checked.append)
        assert checked == [result]
        assert len(transport.dispatched) == 1
        verdicts = store.control_records('content_validation')
        assert [r['payload']['status'] for r in verdicts] == ['valid']
        repairs = store.control_records('content_local_repair')
        assert len(repairs) == int(needs_repair)
        if needs_repair:
            assert repairs[0]['payload']['status'] == 'accepted'
            assert repairs[0]['payload']['normalized_digest'] == verdicts[0]['payload']['normalized_digest']


@pytest.mark.parametrize('needs_repair', [False, True])
def test_summary_acceptance_failure_is_not_a_successful_repair(tmp_path, needs_repair):
    body = WORKFLOWS['summary'][4 if needs_repair else 3]
    transport = StaticPreparedTransport(default_response=response(body))
    checked = []

    def rejects(value):
        checked.append(value)
        raise AgentMemoryError('summary_did_not_reduce_context')

    with owned(tmp_path/'db', 'first') as store:
        with invocation_scope(SCOPE), pytest.raises(NeedsAttentionError) as failure:
            summary(wrapped(store, transport, 'summary'), rejects, retry_count=1)
        assert failure.value.category == 'content_repair'
        assert len(checked) == len(transport.dispatched) == 1
        verdicts = store.control_records('content_validation')
        assert [(r['payload']['status'], r['payload']['error']) for r in verdicts] == [
            ('invalid', 'summary_did_not_reduce_context')]
        repairs = store.control_records('content_local_repair')
        assert len(repairs) == int(needs_repair)
        if needs_repair:
            repair = repairs[0]['payload']
            assert repair['status'] == 'rejected'
            assert repair['final_error'] == 'summary_did_not_reduce_context'
            assert repair['normalized_digest'] is None


def test_summary_still_schema_invalid_does_not_run_acceptance_check(tmp_path):
    body = deepcopy(WORKFLOWS['summary'][4])
    body['memory_summary']['range']['to_decision_point'] = 2
    transport = StaticPreparedTransport(default_response=response(body))
    checked = []
    with owned(tmp_path/'db', 'first') as store:
        with invocation_scope(SCOPE), pytest.raises(NeedsAttentionError):
            summary(wrapped(store, transport, 'summary'), checked.append, retry_count=1)
        assert checked == []
        assert len(transport.dispatched) == 1
        assert store.control_records('content_local_repair')[0]['payload']['status'] == 'rejected'


def test_summary_rejected_repair_replays_then_continue_gets_fresh_allowance(tmp_path):
    path = tmp_path/'db'
    transport = StaticPreparedTransport(default_response=response(WORKFLOWS['summary'][4]))

    def rejects(value):
        raise AgentMemoryError('summary_did_not_reduce_context')

    with owned(path, 'first') as store:
        with invocation_scope(SCOPE), pytest.raises(NeedsAttentionError) as failure:
            summary(wrapped(store, transport, 'summary'), rejects, retry_count=1)
        detail = failure.value.detail
        store.end_owner_session('first', reason='needs_attention')
    with owned(path, 'replay') as store:
        with invocation_scope(SCOPE), pytest.raises(NeedsAttentionError) as replay:
            summary(wrapped(store, transport, 'summary'), rejects, retry_count=1)
        assert replay.value.detail == detail
        assert len(transport.dispatched) == 1
        assert len(store.control_records('content_local_repair')) == 1
        assert len(store.control_records('content_validation')) == 1
        store.end_owner_session('replay', reason='needs_attention')
    with ContinuationStore(path) as store:
        assert grant_content_repair(store, detail, actor='continue')
    checked = []
    with owned(path, 'continued') as store:
        with invocation_scope(SCOPE):
            result, _ = summary(wrapped(store, transport, 'summary'), checked.append, retry_count=1)
        assert checked == [result] and len(transport.dispatched) == 2
        repairs = [r['payload'] for r in store.control_records('content_local_repair')]
        assert [(r['episode'], r['attempt'], r['status']) for r in repairs] == [
            (0, 1, 'rejected'), (1, 1, 'accepted')]
        assert len(store.control_records('content_repair_grant')) == 1


def test_summary_crash_after_rejected_repair_replays_one_final_verdict(tmp_path, monkeypatch):
    class Crash(BaseException):
        pass

    path = tmp_path/'db'
    transport = StaticPreparedTransport(default_response=response(WORKFLOWS['summary'][4]))

    def rejects(value):
        raise AgentMemoryError('summary_did_not_reduce_context')

    def crash(self, error):
        raise Crash()

    with owned(path, 'first') as store:
        with monkeypatch.context() as patch:
            patch.setattr(content_recovery.ContentStage, 'reject', crash)
            with invocation_scope(SCOPE), pytest.raises(Crash):
                summary(wrapped(store, transport, 'summary'), rejects, retry_count=1)
        assert len(store.control_records('content_local_repair')) == 1
        assert not store.control_records('content_validation')
        store.end_owner_session('first', reason='crash')
    with owned(path, 'second') as store:
        with invocation_scope(SCOPE), pytest.raises(NeedsAttentionError):
            summary(wrapped(store, transport, 'summary'), rejects, retry_count=1)
        assert len(transport.dispatched) == 1
        assert len(store.control_records('content_local_repair')) == 1
        assert [r['payload']['status'] for r in store.control_records('content_validation')] == ['invalid']


def test_summary_final_check_suspension_does_not_become_repair_acceptance(tmp_path):
    transport = StaticPreparedTransport(default_response=response(WORKFLOWS['summary'][4]))

    def suspends(value):
        raise ProviderSuspension('paused')

    with owned(tmp_path/'db', 'first') as store:
        with invocation_scope(SCOPE), pytest.raises(ProviderSuspension):
            summary(wrapped(store, transport, 'summary'), suspends, retry_count=1)
        assert len(transport.dispatched) == 1
        assert not store.control_records('content_local_repair')
        assert not store.control_records('content_validation')
