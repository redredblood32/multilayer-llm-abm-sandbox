"""Golden scientific parity for path-backed and ordinary Reflection inputs."""
from copy import deepcopy
import json

import pytest

from reflection_engine.Reflection_engine_main import reflection_measurement as core
from reflection_engine.Reflection_engine_main.dataset_measurement import (
    run_dataset_measurement, open_measurement, build_dataset_cohorts,
)
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import build_fixture
from reflection_engine.tests.test_reflection_execution_resume import _atomic_batch, _highlevel
from reflection_engine.tests.semantic_embedding_test_support import distinct_label_embeddings


def _canonical_rows(rows):
    values = deepcopy(rows)
    # Dataset records retain their internal scope pointer in addition to the
    # published v3 identity columns. It does not change the scientific identity.
    for value in values:
        value.pop('scope_id', None)
    return sorted(values, key=lambda value: json.dumps(value, sort_keys=True))


@pytest.mark.parametrize('fixture', ['smoke', 'edge_cases', 'mixed_types', 'source_dispositions',
                                     'alternate_aliases', 'event_backed_memory', 'duplicate_slots', 'wrapped_profile_facts'])
def test_dataset_preserves_batches_provenance_profiles_and_cohorts(tmp_path, fixture):
    payload = build_fixture(fixture if fixture in {'smoke','edge_cases'} else 'smoke')
    if fixture == 'wrapped_profile_facts':
        for agent in payload['agents']:
            for decision in agent['decisions']:
                for task in decision['tasks']:
                    task['profile_facts'] = {'items': task['profile_facts']}
    if fixture == 'duplicate_slots':
        tasks = payload['agents'][0]['decisions'][0]['tasks']
        tasks[1]['answer_slot_id'] = tasks[0]['answer_slot_id']
    if fixture == 'mixed_types':
        for agent, kind in zip(payload['agents'],('Citizen','Police','Employer','Employer')):
            agent['agent_type'] = kind
    if fixture == 'alternate_aliases':
        decision = payload['agents'][0]['decisions'][0]
        for memory in decision['memory_view']:
            memory['alias'] = memory.pop('memory_id')
        for surrounding in decision['surroundings']:
            surrounding['id'] = surrounding.pop('surrounding_id')
        for task in decision['tasks']:
            for fact in task['profile_facts']:
                fact.pop('fact_id')  # The full catalogue ordinal supplies V1, V2, ...
            for pathway in task['pathways']:
                pathway['pathway_id'] = pathway.pop('evidence_id')
                pathway['pid'] += 20  # An explicit alias takes precedence over pid.
            for ledger in task['answer_ledger']:
                ledger['ledger_ref'] = ledger.pop('ledger_id')
                ledger['task_id'] = ledger.pop('source_task_id')
    if fixture == 'event_backed_memory':
        decision = payload['agents'][0]['decisions'][0]
        memory = decision['memory_view'][0]
        memory['memory_event_id'] = 42
        decision['memory_events'].append({'memory_event_id': '42',
            'reflection_text': memory.pop('reflection_text'), 'authority': 'overridden by view'})
    if fixture == 'source_dispositions':
        payload = {'schema_version':'simulation_reflection_capture.v2', 'run_id':payload['run_id'],
                   'contract_revision':payload['contract_revision'], 'candidate_reflection_payload':payload,
                   'readiness':{'failed_task_count':2,'missing_envelope_count':3,
                                'rejected_envelope_count':1,'valid_no_work_route_count':4},
                   'routing_records':[{'status':'no_work'},{'status':'unresolved'}]}
    source = tmp_path / 'simulation.json'
    source.write_text(json.dumps(payload))
    reference = import_local_file(source, tmp_path / 'imports')
    normal_atomic, dataset_atomic, normal_high, dataset_high = [], [], [], []
    def options(atomic, high):
        def label(request):
            atomic.append(deepcopy(request))
            return _atomic_batch(request)
        def consolidate(request):
            high.append(deepcopy(request))
            return _highlevel(request)
        return {'atomic_batch_labeler': label, 'hierarchical_llm': consolidate,
                'semantic_embedding_callable': distinct_label_embeddings}
    original = core.run_reflection_measurement(payload, llm_options=options(normal_atomic, normal_high))
    measured = run_dataset_measurement(reference, output_dir=tmp_path / 'measurement',
                                      llm_options=options(dataset_atomic, dataset_high))
    with open_measurement(measured) as reader:
        indexed = reader.materialize()
    assert dataset_atomic == normal_atomic  # Includes exact request boundaries and context.
    assert _canonical_rows(dataset_high) == _canonical_rows(normal_high)
    assert indexed['counts'] == original['counts']
    assert indexed['identity_catalogues'] == original['identity_catalogues']
    assert _canonical_rows(indexed['agent_types']) == _canonical_rows(original['agent_types'])
    assert _canonical_rows(indexed['observations']) == _canonical_rows(original['observations'])
    for section in ('tables', 'provenance'):
        assert indexed[section].keys() == original[section].keys()
        for name, rows in original[section].items():
            assert _canonical_rows(indexed[section][name]) == _canonical_rows(rows), (section, name)
    for agent_type in original['agent_types']:
        configuration = {'run_id':original['run_id'], 'agent_type':agent_type['agent_type'],
                         'context_controls':dict(core.DEFAULT_CONTEXT_CONTROLS), 'controlled_highlevel_ids':[]}
        standard = core.build_controlled_cohorts(original, agent_type=agent_type['agent_type'], configuration=configuration)
        result = build_dataset_cohorts(measured, agent_type=agent_type['agent_type'], configuration=configuration)
        # The dataset hash intentionally binds the durable index rather than an
        # in-memory serialization; every scientific result must stay identical.
        standard.pop('measurement_sha256'); result.pop('measurement_sha256')
        assert result == standard
