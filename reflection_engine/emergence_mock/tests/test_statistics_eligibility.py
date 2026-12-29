"""Population, identity and wire-size regressions for aggregate statistics."""
import json
import unittest
from copy import deepcopy
from pathlib import Path

from dashboard.emergence import correlations, cube, lineage, loader, cohorts, cohort_builder
from dashboard.emergence.metrics import agent_band
from support import FIXTURE, DISPLAY


class StatisticsEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.run = loader.load(FIXTURE)
        self.ladder = lineage.build(self.run, 'type')
        for key, row in self.run.observations.items():
            row.update(semantic_status='semantic_failure' if key == 'o5' else 'frozen', status_available=True)

    def scope(self):
        return cube.scope(self.run, self.ladder, 'type', {}, {})

    def test_failed_profile_excluded_and_constant_phi_undefined(self):
        model = correlations.build(self.scope(), self.ladder, None, 2, True)
        a = next(i for i, v in enumerate(model['labels']) if v['id'] == 'supplies')
        self.assertEqual(model['n'], 5)
        self.assertEqual(model['labels'][a]['answers'], 5)
        self.assertTrue(all(v is None for v in model['phi'][a]))
        self.assertEqual(model['coverage'], dict(scoped=6, eligible=5, frozen=5, unknown=0,
            excluded=1, reasons={'Semantic profile unavailable': 1}, complete=False))
        self.assertNotIn('answers', model)

    def test_frozen_without_labels_stays_in_population(self):
        self.run.observations['o5']['semantic_status'] = 'frozen'
        model = correlations.build(self.scope(), self.ladder, None, 2, True, include_answers=True)
        self.assertEqual(model['n'], 6)
        self.assertTrue(model['coverage']['complete'])
        self.assertEqual(next(a for a in model['answers'] if a['id'] == 'o5')['labels'], {})
        self.assertTrue(any(v is not None for row in model['phi'] for v in row))

    def test_historical_coverage_not_declared_complete(self):
        for row in self.run.observations.values():
            row.update(semantic_status=None, status_available=False)
        model = correlations.build(self.scope(), self.ladder, None, 2, True)
        self.assertEqual((model['n'], model['coverage']['unknown']), (6, 6))
        self.assertFalse(model['coverage']['complete'])

    def test_aggregate_cost_independent_of_response_text_and_selected_detail(self):
        scope = self.scope()
        before = correlations.build(scope, self.ladder, None, 2, True)
        for row in scope.obs.values():
            row['answer'] = 'private-long-response' * 10000
        after = correlations.build(scope, self.ladder, None, 2, True)
        self.assertEqual(json.dumps(before), json.dumps(after))
        self.assertNotIn('private-long-response', json.dumps(after))
        self.assertEqual(correlations.answer_detail(scope, 'o0')['text'], 'private-long-response' * 10000)
        self.assertIsNone(correlations.answer_detail(scope, 'missing'))

    def test_typed_agents_keep_plane_denominator_and_resampling(self):
        raw = [1, 1.0, '1', 0, 'peer', '1']
        by_id = dict(zip(self.run.observations, raw))
        for key, row in self.run.observations.items():
            row['agent'] = by_id[key]
            row.pop('agent_token', None)
        for row in self.run.mentions:
            row['agent'] = by_id[row['obs']]
            row.pop('agent_token', None)
        scope = self.scope()
        p = cube.build(scope, self.ladder, self.run.id, 'type', DISPLAY, ['typed'])
        light = cube.timeline(scope, self.run.id, 'type', DISPLAY, ['typed'])
        self.assertEqual(p['run']['agents'], 5)
        self.assertEqual(p['time']['agents_present'][-1], 5)
        self.assertEqual((p['payload_id'], p['time']), (light['payload_id'], light['time']))
        model = correlations.build(scope, self.ladder, None, 2, True)
        self.assertEqual(model['agents'], 5)
        rows, agents = scope.window('supplies', 2, True)
        self.assertEqual(len(agents), 5)
        self.assertIsNotNone(agent_band(rows, agents, 'made', 'share'))
        self.assertIsNone(agent_band([], [], 'made', 'share'))

    def test_raw_and_token_filters_do_not_collide(self):
        by_id = dict(zip(self.run.observations, [1, 'int:1', 1.0, '1', 0, 'peer']))
        for key, row in self.run.observations.items():
            row['agent'] = by_id[key]
            row.pop('agent_token', None)
        for row in self.run.mentions:
            row['agent'] = by_id[row['obs']]
            row.pop('agent_token', None)
        for filters, expected in [({'agent': [1]}, {'o0'}),
                                  ({'agent': [1.0]}, {'o2'}),
                                  ({'agent': ['int:1']}, {'o1'}),
                                  ({'agent_token': ['int:1']}, {'o0'}),
                                  ({'agent_token': ['str:"int:1"']}, {'o1'}),
                                  ({'agent': [0]}, {'o4'})]:
            scope = cube.scope(self.run, self.ladder, 'type', filters, {})
            self.assertEqual(set(scope.obs), expected, filters)

    def test_stale_parent_and_time_are_typed_errors(self):
        scope = self.scope()
        with self.assertRaises(loader.DataError):
            correlations.build(scope, self.ladder, 'old-measurement-label', 2, True)
        for step in (-1, 99, '2', True):
            with self.assertRaises(loader.DataError):
                correlations.build(scope, self.ladder, None, step, True)
            with self.assertRaises(loader.DataError):
                scope.window('supplies', step, True)

    def test_builder_and_matrix_agree_on_loaded_and_unknown_status(self):
        path = Path(__file__).resolve().parents[1] / 'fixtures/readiness_artifact.json'
        run, inputs = loader.load(path), cohorts.load(path)
        ladder = lineage.build(run, 'type')
        for available in (True, False):
            if not available:
                for row in run.observations.values():
                    row.update(status_available=False, semantic_status=None)
                inputs.available_tables = None
                inputs.profile_status = {}
            scope = cube.scope(run, ladder, 'type', {}, {})
            model = correlations.build(scope, ladder, None, len(scope.steps)-1, True, include_answers=True)
            population = cohort_builder.build(inputs, inputs.answers)
            self.assertEqual(model['n'], sum(g['n'] for g in population['cohorts']))
            self.assertEqual({a['id'] for a in model['answers']},
                             {oid for g in population['cohorts'] for oid in g['answers']})
            self.assertEqual(model['coverage']['excluded'], sum(population['excluded'].values()))
            self.assertEqual(model['coverage']['unknown'],
                             population['coverage'].get('Answers without recorded semantic status', 0))

    def test_missing_row_in_loaded_status_table_is_ineligible(self):
        path = Path(__file__).resolve().parents[1] / 'fixtures/readiness_artifact.json'
        artifact = json.loads(path.read_text())
        statuses = artifact['measurement']['tables']['observation_profile_table']
        statuses[:] = [r for r in statuses if r['observation_id'] != 'r6']
        saved = loader.snapshot(artifact['measurement'])
        run, inputs = loader.from_snapshot(saved), cohorts.from_snapshot(saved)
        ladder = lineage.build(run, 'type')
        scope = cube.scope(run, ladder, 'type', {}, {})
        model = correlations.build(scope, ladder, None, len(scope.steps)-1, True, include_answers=True)
        population = cohort_builder.build(inputs, inputs.answers)
        self.assertEqual(model['n'], 5)
        self.assertEqual(population['excluded_members'], {'Semantic profile unavailable': ['r5', 'r6']})
        self.assertEqual({a['id'] for a in model['answers']},
                         {oid for g in population['cohorts'] for oid in g['answers']})


if __name__ == '__main__':
    unittest.main()
