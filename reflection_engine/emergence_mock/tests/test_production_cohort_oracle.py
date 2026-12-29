"""Independent read-only engine oracle for supported legacy criteria.

Evidence-based cohorts remain an exploratory extension; their group IDs never
replace production cohort identities or applied engine controls.
"""
import json
from pathlib import Path
import tempfile
import unittest

from dashboard.emergence import cohort_builder as builder, cohorts, loader
from test_measurement_access import ENGINE_AVAILABLE, canonical_measurement, sqlite_measurement


def configuration(measurement, contexts, themes):
    return dict(run_id=measurement['run_id'], agent_type='Citizen',
                context_controls={field: field in contexts for field in builder.CONTEXT},
                controlled_highlevel_ids=list(themes))


def assert_parity(test, expected, actual):
    test.assertTrue(actual['valid'])
    test.assertEqual({frozenset(g['observation_ids']) for g in expected['cohort_catalog'].values()},
                     {frozenset(g['answers']) for g in actual['cohorts']})
    disposition_reason = {'semantic_failure': 'Semantic profile unavailable',
                          'missing_enabled_context': 'Selected context value missing'}
    unresolved = {}
    for row in expected['unresolved_observations']:
        unresolved.setdefault(disposition_reason[row['disposition']], []).append(row['observation_id'])
    test.assertEqual({reason: sorted(ids) for reason, ids in unresolved.items()}, actual['excluded_members'])
    test.assertEqual(expected['counts']['assigned_observation_count'],
                     sum(g['n'] for g in actual['cohorts']))
    expected_counts = {frozenset(g['observation_ids']): g['distinct_agent_count']
                       for g in expected['cohort_catalog'].values()}
    test.assertEqual(expected_counts, {frozenset(g['answers']): g['agents'] for g in actual['cohorts']})


@unittest.skipUnless(ENGINE_AVAILABLE, 'Optional production engine oracle is absent')
class ProductionCohortOracleTests(unittest.TestCase):
    def test_portable_json_and_sqlite_exact_members_and_exclusions(self):
        _, core = loader._engine()
        measurement = canonical_measurement()
        for row in measurement['agent_types']:
            row['normalized_agent_type'] = row['agent_type'].lower()
        for row in measurement['observations']:
            row['realised_action']['action_space_id'] = row['context']['action_space_id']
        for row in measurement['tables']['low_to_high_mapping_table']:
            row['source_ref_id'] = row['evidence_ref_id']
        del measurement['observations'][6]['context']['decision_point']
        measurement['measurement_sha256'] = core._measurement_digest(measurement)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'artifact.json'
            path.write_text(json.dumps(dict(schema='reflection_run_artifact', measurement=measurement)))
            reference = sqlite_measurement(Path(tmp) / 'measurement.sqlite3', measurement)
            projections = [cohorts.load(path), cohorts.load(reference)]
            for contexts, themes in [((), ()), (('contacted_before_decision',), ()),
                                     (tuple(builder.CONTEXT), ()),
                                     (('contacted_before_decision',), ('supplies', 'care')),
                                     ((), ('zero',))]:
                expected = core.build_controlled_cohorts(measurement, agent_type='Citizen',
                                                        configuration=configuration(measurement, contexts, themes))
                for inputs in projections:
                    actual = builder.build(inputs, inputs.answers, context=contexts, themes=themes,
                                           selected_type='type')
                    assert_parity(self, expected, actual)
