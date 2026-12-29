"""Portable population contracts: typed IDs, eligibility and saved criteria."""
import copy
import unittest
from pathlib import Path

from dashboard.emergence import cohorts, cohort_builder as builder
from dashboard.emergence.eligibility import eligibility
from dashboard.emergence.identity import (agent_token, picker_labels, semantic_item_key,
                                         sorted_agents, typed_identity_token)
from dashboard.emergence.origin import classify

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures/readiness_artifact.json'


class IdentityPopulationTests(unittest.TestCase):
    def setUp(self):
        self.inputs = cohorts.load(FIXTURE)
        self.ids = list(self.inputs.answers)

    def test_typed_agents_have_separate_memberships_and_labels(self):
        result = builder.build(self.inputs, self.ids)
        group = result['cohorts'][0]
        self.assertEqual((group['n'], group['agents']), (6, 5))
        self.assertEqual(set(group['agent_tokens']),
                         {'int:1', 'float:1.0', 'str:"1"', 'int:0', 'str:"peer"'})
        self.assertEqual(result['excluded_members'], {'Semantic profile unavailable': ['r5']})
        self.assertIn('r6', group['answers'])  # Frozen without any labels is still eligible.
        self.assertEqual(sum(g['n'] for g in result['cohorts']) + sum(result['excluded'].values()),
                         result['total'])
        labels = picker_labels([1, 1.0, '1', 0, 'peer', 1])
        self.assertEqual(labels['int:1'], '1 [int]')
        self.assertEqual(labels['str:"1"'], '1 [str]')
        self.assertEqual(len(sorted_agents([1, 1.0, '1', 0, 'peer', 1])), 5)

    def test_selected_agent_across_two_groups(self):
        groups = builder.build(self.inputs, self.ids, context=['contacted_before_decision'])['cohorts']
        actual = {g['defining_values'][0]: [oid for oid in g['answers']
                  if agent_token(self.inputs.answers[oid]) == 'int:1'] for g in groups}
        self.assertEqual(actual, {True: ['r0'], False: ['r6']})
        self.assertEqual(sorted(g['agents'] for g in groups), [3, 3])

    def test_zero_sender_and_typed_self_identity(self):
        tokens = frozenset(typed_identity_token(x) for x in [0, 1, 1.0, '1'])
        self.assertEqual(classify('other_agent_report', 0, '1', tokens), 'peer')
        self.assertEqual(classify('other_agent_report', 0, 0, tokens), 'unknown')
        self.assertEqual(classify('other_agent_report', 1.0, 1, tokens), 'peer')
        self.assertEqual(classify('other_agent_report', 1, '1', tokens), 'peer')
        self.assertEqual(classify('other_agent_report', 'int:1', 'peer', {'int:1'}), 'broadcast')

    def test_long_pathways_and_occurrences_retain_distinct_ids(self):
        index = builder.evidence_index(self.inputs, self.ids)
        keys = [key for key in index['matches'] if key[:2] == ('narrowing', 'Pathway') and key[2]]
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys[0][2][:60], keys[1][2][:60])
        memberships = [set(index['matches'][key]) for key in keys]
        self.assertEqual(set.union(*memberships), {'r0', 'r1'})
        self.assertFalse(set.intersection(*memberships))
        self.assertEqual(len(index['matches'][keys[0]]['r0']), 2)
        step = index['paths']['r2']['steps'][0]
        self.assertIn('int:0', semantic_item_key(step))

    def test_bad_criteria_report_errors_without_rewriting(self):
        for kwargs in [dict(themes=['unknown']), dict(themes=['other-theme']),
                       dict(context=['unknown']), dict(evidence=[('bad-stage', 'Pathway', None)]),
                       dict(evidence=[('narrowing', 'Pathway', 'invented item')])]:
            before = copy.deepcopy(kwargs)
            result = builder.build(self.inputs, self.ids, **kwargs)
            self.assertFalse(result['valid'], kwargs)
            self.assertTrue(result['errors'])
            self.assertEqual(result['cohorts'], [])
            self.assertEqual(result['excluded_members'], {'Invalid criteria': sorted(self.ids)})
            self.assertEqual(kwargs, before)
        known = builder.build(self.inputs, self.ids, themes=['zero'])
        self.assertTrue(known['valid'])
        self.assertEqual(known['cohorts'][0]['defining_values'], [False])

    def test_missing_table_context_stage_and_status_are_distinct(self):
        self.inputs.available_tables = frozenset({'high_level_category_table'})
        missing = builder.build(self.inputs, self.ids, themes=['zero'])
        self.assertFalse(missing['valid'])
        self.assertIn('category_presence_table', ' '.join(missing['errors']))
        self.inputs.available_tables = frozenset({'chain_step_table'})
        origin = builder.build(self.inputs, self.ids, evidence=[('narrowing', 'Agent message', None)])
        self.assertFalse(origin['valid'])
        self.assertIn('evidence_catalog_table', ' '.join(origin['errors']))
        self.inputs.available_tables = None
        self.inputs.profile_status = {}
        del self.inputs.answers['r0']['context']['decision_point']
        result = builder.build(self.inputs, self.ids, context=['decision_point'],
                               evidence=[('decision', 'Pathway', None)])
        self.assertEqual(result['excluded_members'], {'Selected context value missing': ['r0']})
        self.assertEqual(result['coverage']['Answers without recorded semantic status'], 7)
        self.assertEqual(result['coverage']['Closing stage unrecorded'], 6)
        self.assertEqual(eligibility({'semantic_status': None, 'status_available': True})['eligible'], False)
        self.assertTrue(eligibility({'status_available': False})['eligible'])

    def test_non_scalar_or_non_finite_ids_are_rejected(self):
        for value in (None, [], {}, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                typed_identity_token(value)


if __name__ == '__main__':
    unittest.main()
