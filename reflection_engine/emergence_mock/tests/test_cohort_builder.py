"""Evidence identity, incomplete records and separate denominators."""
import json
import tempfile
import unittest
from pathlib import Path

from dashboard.emergence import cohorts, cohort_builder as builder


class IncompleteCohorts(unittest.TestCase):
    def inputs(self):
        observations = [dict(observation_id=str(i), agent_id=f'agent-{i}', agent_type_id='t',
                             context=dict(routed_task_id='task', action_space_id='s', decision_point=0,
                                          contacted_before_decision=False), surfaced_response='answer') for i in range(4)]
        steps = [dict(answer_unit_id=str(i), reasoning_stage='framing', source_type='profile_fact',
                      rendered_segment_text='Very long variable ' + 'x' * 100 + suffix + ': value',
                      reasoning_contribution='reason', chain_position=1)
                 for i, suffix in [(0, 'one'), (0, 'one'), (1, 'two')]]
        x = cohorts._assemble(observations, steps, [], [], {}, {})
        return x

    def test_missing_status_context_and_stages(self):
        x = self.inputs()
        x.profile_status = {'0': 'frozen', '1': 'frozen', '2': 'semantic_failure', '3': 'frozen'}
        del x.answers['3']['context']['decision_point']
        result = builder.build(x, list(x.answers), ['decision_point', 'contacted_before_decision'])
        self.assertEqual(sum(g['n'] for g in result['cohorts']), 2)
        self.assertEqual(sum(result['excluded'].values()), 2)
        x.profile_status = {}
        result = builder.build(x, list(x.answers), evidence=[('decision', 'Pathway', None)])
        self.assertEqual(result['cohorts'][0]['defining_values'], ['stage unrecorded'])
        self.assertEqual(result['coverage']['Answers without recorded semantic status'], 4)
        invalid = builder.build(x, list(x.answers), themes=['absent'])
        self.assertFalse(invalid['valid'])
        self.assertIn('selected agent type catalogue', invalid['errors'][0])

    def test_full_item_identity_and_repeated_citations(self):
        x = self.inputs()
        index = builder.evidence_index(x, x.answers)
        items = [k for k in index['matches'] if k[2] is not None]
        self.assertEqual(len(items), 2)
        result = builder.build(x, x.answers, evidence=[items[0]], index=index)
        used = next(g for g in result['cohorts'] if g['defining_values'] == ['used'])
        self.assertEqual(used['n'], 1)
        self.assertEqual(len(index['matches'][items[0]]['0']), 2)

    def test_action_spaces_keep_open_answers_and_separate_denominators(self):
        x = self.inputs()
        x.answers['1']['space'] = 'other'
        group = builder.build(x, x.answers)['cohorts'][0]
        decisions = builder.decisions(x, group)
        self.assertEqual(sorted(d['n'] for d in decisions), [1, 3])
        self.assertEqual(len({d['id'] for d in decisions}), 2)
        self.assertEqual(sum(len(d['cohorts'][0]['answers']) for d in decisions), 4)

    def test_json_adapter_reads_context_and_profile_status(self):
        payload = dict(measurement=dict(observations=[dict(observation_id='a', agent_id='agent', agent_type_id='t',
                         context=dict(action_space_id='open-space', contacted_before_decision=False))],
                         tables=dict(observation_profile_table=[dict(observation_id='a', profile_status='frozen')]),
                         identity_catalogues={}))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'artifact.json'
            path.write_text(json.dumps(payload))
            x = cohorts.load(path)
        self.assertEqual(x.answers['a']['space'], 'open-space')
        self.assertIs(x.answers['a']['context']['contacted_before_decision'], False)
        self.assertEqual(x.profile_status, {'a': 'frozen'})
