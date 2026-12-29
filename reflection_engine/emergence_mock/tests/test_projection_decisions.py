"""Optional projection isolation and recorded decision denominator contracts."""
import json
from pathlib import Path
import tempfile
import unittest

from dashboard import data
from dashboard.emergence import cohort_builder as builder, cohorts, loader
from test_measurement_access import canonical_measurement, sqlite_measurement, ENGINE_AVAILABLE

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures/readiness_artifact.json'


class ProjectionDecisionTests(unittest.TestCase):
    def setUp(self):
        self.artifact = json.loads(FIXTURE.read_text())
        data.clear()

    def test_optional_hierarchy_failure_keeps_cohorts_and_evidence(self):
        measurement = self.artifact['measurement']
        measurement['tables']['hierarchy_node_table'] = [dict(
            agent_type_id='type', node_id='broken', label='Broken structure',
            pyramid_level='invalid', operation_kind='llm', source_node_ids=[], inventory_ids=['kits'])]
        measurement['tables']['high_level_category_table'][0]['source_node_ids'] = ['broken']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'artifact.json'
            path.write_text(json.dumps(self.artifact))
            signature = loader.stamp(path)
            run, inputs = data.read(signature), data.inputs_for(signature)
            caps = data.availability(run, inputs, 'type')
            self.assertFalse(caps['plane'])
            self.assertFalse(caps['correlations'])
            self.assertIn('hierarchy', caps['projection_errors'])
            scope = data.scoped(signature, 'type', {}, {})
            self.assertEqual(set(scope.obs), set(inputs.answers))
            self.assertEqual(scope.rows, [])
            result = builder.build(inputs, scope.obs)
            self.assertEqual(result['cohorts'][0]['n'], 6)
            self.assertTrue(data.evidence_index_for(signature, 'type', {})['paths']['r0']['steps'])

    def test_optional_hierarchy_invalid_legacy_literal_is_isolated(self):
        run = loader.load(self.artifact)
        run.tables['hierarchy_node_table'] = [dict(agent_type_id='type', node_id='broken',
            label='Broken structure', pyramid_level='1', operation_kind='llm',
            source_node_ids=[], inventory_ids=['kits'])]
        run.tables['high_level_category_table'][0]['source_node_ids'] = 'invalid['
        ladder = data._optional_ladder(run, 'type')
        self.assertEqual(ladder.nodes, {})
        self.assertTrue(ladder.projection_error)

    def test_decision_counts_use_typed_agents_and_keep_uncoded(self):
        inputs = cohorts.load(self.artifact)
        inputs.answers['r6']['action'] = ''
        decision = cohorts.build(inputs, inputs.answers)[0]
        self.assertEqual((decision['n'], decision['agents']), (7, 5))
        self.assertEqual(sum(decision['cohorts'][0]['counts']) + decision['uncoded'], decision['n'])
        self.assertEqual(decision['uncoded'], 1)

    def test_same_task_with_distinct_contracts_has_separate_slices(self):
        inputs = cohorts.load(self.artifact)
        inputs.answers['r1']['space'] = 'different-contract'
        inputs.options['different-contract'] = list(inputs.options['space'])
        inputs.action_spaces['space'] = dict(contract_mode='single', options=[])
        inputs.action_spaces['different-contract'] = dict(contract_mode='multiple', options=[])
        decisions = cohorts.build(inputs, inputs.answers)
        self.assertEqual(sorted(d['n'] for d in decisions), [1, 6])
        self.assertEqual(len({d['id'] for d in decisions}), 2)
        self.assertEqual({d['space'] for d in decisions}, {'space', 'different-contract'})
        self.assertEqual({d['action_space']['contract_mode'] for d in decisions}, {'single', 'multiple'})
        self.assertEqual(len({d['action_space_identity'] for d in decisions}), 2)
        self.assertTrue(all(d['comparison_identity_status'] == 'recorded' for d in decisions))
        self.assertEqual({oid for d in decisions for g in d['cohorts'] for oid in g['answers']}, set(inputs.answers))

    def test_order_is_one_recorded_tuple_including_tie_break(self):
        inputs = cohorts.load(self.artifact)
        for oid, row in inputs.answers.items():
            row.update(point=5, tick=5, order='task')
        inputs.answers['r0'].update(point=1, tick=100, order='z')
        inputs.answers['r1'].update(point=2, tick=0, order='a')
        decision = cohorts.build(inputs, inputs.answers)[0]
        self.assertEqual(decision['order'], (1, 100, 'z', 'task', 'space', 'r0'))
        reordered = cohorts.build(inputs, list(reversed(inputs.answers)))[0]
        self.assertEqual(decision['order'], reordered['order'])

    @unittest.skipUnless(ENGINE_AVAILABLE, 'Optional production engine adapter is absent')
    def test_sqlite_projection_preserves_boolean_presence_and_agent_types(self):
        measurement = canonical_measurement()
        measurement['observations'][0]['agent_id'] = True
        measurement['tables']['observation_profile_table'][0]['agent_id'] = True
        measurement['provenance']['evidence_catalog_table'][2]['source_agent_id'] = True
        with tempfile.TemporaryDirectory() as tmp:
            reference = sqlite_measurement(Path(tmp) / 'measurement.sqlite3', measurement)
            inputs = cohorts.load(reference)
            self.assertIn('supplies', inputs.present['r0'])
            self.assertIs(inputs.chains['r2'][0]['sender'], True)
            self.assertIn('bool:true', inputs.agents)

    @unittest.skipUnless(ENGINE_AVAILABLE, 'Optional production engine adapter is absent')
    def test_sqlite_consumed_evidence_type_join_is_validated(self):
        measurement = canonical_measurement()
        measurement['provenance']['evidence_catalog_table'][0]['agent_type_id'] = 'other'
        with tempfile.TemporaryDirectory() as tmp:
            reference = sqlite_measurement(Path(tmp) / 'measurement.sqlite3', measurement)
            with self.assertRaises(loader.IdentityError):
                loader.snapshot(reference)

    def test_conflicting_table_groups_are_rejected(self):
        measurement = self.artifact['measurement']
        measurement['provenance']['category_presence_table'] = []
        with self.assertRaises(loader.DataError):
            loader.snapshot(self.artifact)


if __name__ == '__main__':
    unittest.main()
