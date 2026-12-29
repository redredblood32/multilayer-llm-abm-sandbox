"""Host-owned type selection and legacy controls survive embedding transitions."""
import copy
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from streamlit.testing.v1 import AppTest

from dashboard import data
from dashboard.emergence import loader
from dashboard.state import reduce_reader
from test_measurement_access import canonical_measurement, sqlite_measurement, ENGINE_AVAILABLE, FIXTURE


class HostBridge(unittest.TestCase):
    def test_validated_host_memory_and_dataset_reference_preserve_host_state(self):
        m = canonical_measurement() if ENGINE_AVAILABLE else json.loads(FIXTURE.read_text())['measurement']
        with tempfile.TemporaryDirectory() as tmp:
            dbpath = Path(tmp) / 'measurement.sqlite3'
            if ENGINE_AVAILABLE:
                reference = sqlite_measurement(dbpath, m)
            else:
                saved = Path(tmp) / 'historical.json'
                saved.write_text(json.dumps({'measurement': m}))
                reference = str(saved)
            sources = Path(tmp) / 'sources.json'
            sources.write_text(json.dumps({'Memory': m, 'Dataset': reference}))
            app = AppTest.from_string(
                'import json\nfrom pathlib import Path\nimport streamlit as st\n'
                'from dashboard import render_dashboard\n'
                f'sources=json.loads(Path({str(sources)!r}).read_text())\n'
                "source=st.selectbox('Host run', list(sources))\n"
                "kind=st.selectbox('Host type', ['type','other'])\n"
                "mounted=st.checkbox('Reader mounted', value=True)\n"
                "if mounted: render_dashboard(sources[source], agent_type_id=kind)\n"
            )
            host = dict(cohort_builder_edits={'draft': ['unchanged', 0, 1.0], 'flags': {'x': False}},
                        cohort_applied_configuration={'controls': ['contacted_before_decision'], 'hash': 'existing'},
                        source_payload={'nested': [1, '1']}, flow_legacy_state={'choice': 'keep'})
            baseline = pickle.dumps(host, protocol=5)
            for key, value in host.items():
                app.session_state[key] = copy.deepcopy(value)
            def check():
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(pickle.dumps({key: app.session_state[key] for key in host}, protocol=5), baseline)
                self.assertNotIn('Agent type', [widget.label for widget in app.selectbox])
            app.run(timeout=30); check()
            next(w for w in app.selectbox if w.label == 'Host type').select('other').run(timeout=30); check()
            next(w for w in app.selectbox if w.label == 'Host run').select('Dataset').run(timeout=30); check()
            next(w for w in app.selectbox if w.label == 'Host type').select('type').run(timeout=30); check()
            next(w for w in app.checkbox if w.label == 'Reader mounted').uncheck().run(timeout=30); check()
            next(w for w in app.checkbox if w.label == 'Reader mounted').check().run(timeout=30); check()

    @unittest.skipUnless(ENGINE_AVAILABLE, 'Optional production engine adapter is absent')
    def test_report_digest_is_distinct_and_unloaded_catalogue_is_explicit(self):
        m = canonical_measurement()
        parent = m['measurement_sha256']
        m.update(parent_dataset_sha256=parent, reporting_policy='scoped_reports.v2')
        m['agent_types'] = m['agent_types'][:1]
        m['provenance']['evidence_catalog_table'] = []
        # This deliberately scoped fixture has no other-type observation;
        # remove that catalogue category to keep every type join sound.
        for table in m['tables'].values():
            table[:] = [r for r in table if r.get('agent_type_id', 'type') == 'type']
        m.pop('measurement_sha256')
        m['measurement_sha256'] = loader._digest(m)
        signature = data.source_signature(m)
        run = data.read(signature)
        self.assertNotEqual(run.reference['measurement_sha256'], parent)
        self.assertEqual(run.reference['parent_dataset_sha256'], parent)
        self.assertNotIn('evidence_catalog_table', run.available_tables)
        self.assertIn('evidence catalogue', run.projection_errors)


class ReaderEventOrdering(unittest.TestCase):
    def test_late_same_graph_event_cannot_replace_latest_zoom_or_pin(self):
        graphs = {'graph': {}}
        latest = reduce_reader(None, dict(id='graph', scope='s', view='source', seq=100,
                                         zoom=[dict(c=0, a=['Profile'])]), 's', graphs)
        pin = reduce_reader(latest, dict(id='graph', scope='s', flag='yes:0', seq=102), 's', graphs)
        old = reduce_reader(pin, dict(id='graph', scope='s', view='source', seq=101,
                                     zoom=[dict(c=0, a=['Pathway'])]), 's', graphs)
        self.assertEqual(old['zoom'], latest['zoom'])
        self.assertEqual(old['flag'], pin['flag'])
        reset = reduce_reader(old, dict(id='graph', scope='s', view='theme', seq=103, zoom=[]), 's', graphs)
        self.assertEqual(reset['zoom']['view'], 'theme')
        self.assertEqual(reset['zoom']['zoom'], [])
        # Sequences are scoped to the reader population, so a new population
        # may begin below the previous graph's sequence without being ignored.
        switched = reduce_reader(reset, dict(id='graph', scope='next', view='source', seq=1, zoom=[]), 'next', graphs)
        self.assertEqual(switched['last_sequence'], 1)


class ResponderHydration(unittest.TestCase):
    def test_equal_distinct_missing_and_ambiguous_narratives_match_recorded_context(self):
        from dashboard.emergence import cohorts
        source = json.loads(FIXTURE.read_text())
        observations = source['measurement']['observations']
        for observation in observations:
            observation['context'].update(decision_context_id='context', task_id='task', answer_slot_id=observation['observation_id'])
        base = cohorts.load(source)
        hydrated = cohorts.hydrate_stories(base, [
            dict(observation_id='r0', story=base.answers['r0']['answer']),
            dict(agent_id=1.0, decision_context_id='context', answer_slot_id='r1', story='Distinct narrative'),
            dict(observation_id='r2', story=''),
            dict(observation_id='r3', story='one'), dict(observation_id='r3', story='two'),
            # Agent alone and wrong tasks cannot attach a narrative to r4.
            dict(agent_id='peer', story='must not join'),
            dict(agent_id='peer', decision_context_id='context', task_id='wrong', story='must not join'),
        ])
        self.assertEqual([hydrated.answers[f'r{i}']['story_status'] for i in range(5)],
                         ['equal', 'distinct', 'missing', 'ambiguous', 'missing'])
        self.assertEqual(hydrated.answers['r1']['story'], 'Distinct narrative')
        self.assertEqual(base.answers['r1']['story'], '')
        path = cohorts.paths(hydrated, ['r3'])[0]
        self.assertEqual(path['story_status'], 'ambiguous')
