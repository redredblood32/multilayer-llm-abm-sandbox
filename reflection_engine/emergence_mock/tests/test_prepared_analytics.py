"""Rules and correlations must be recoverable without raw analysis in the reader."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from dashboard import data
from dashboard.emergence import correlations as source
from dashboard.prepared import correlations, rules
from dashboard.prepared.store import Reader, StoreError, Writer, digest
from dashboard.views.rules import payload, export_response

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


def matrix(size):
    return dict(labels=[dict(id=str(i), name=f'Label {i}', answers=2, agents=1) for i in range(size)],
                n=4, agents=3, coverage=dict(scoped=4, eligible=4, frozen=4, unknown=0, excluded=0),
                both=[[2 if i == j else 1 for j in range(size)] for i in range(size)],
                phi=[[None if not i or not j else 1.0 if i == j else 0.0 for j in range(size)] for i in range(size)])


class PreparedAnalytics(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.writer = Writer(self.root, 'b' * 64)
        self.reader = Reader(self.root, self.writer.revision)

    def commit(self, rules_index=None):
        manifest = dict(run_id='sample', launch_id=None, source_sha256='b' * 64, measurement_sha256=None,
                        rules_sha256=None, builder_version='1', flow_contract='test', branches=[], types=[],
                        more_types=None, default_type_id=None, rules_index=rules_index)
        self.writer.commit(self.writer.write('manifest', manifest))

    def test_matrix_tiles_are_bounded_complete_and_directly_addressable(self):
        model = matrix(512)
        ref = correlations.publish(self.writer, model, type_id='type', parent=None, step=0,
                                   time_mode='instant', times=['1'], parents=[], view_key='test')
        self.commit()
        index = self.reader.read(ref)
        self.assertEqual(len(index['tiles']), 64)
        self.assertLessEqual(ref['bytes'], 65536)
        self.assertTrue(all(t['ref']['bytes'] <= 262144 for t in index['tiles']))
        current = correlations.viewport(self.reader, index, 448, 0)
        self.assertEqual(current['labels'][0]['id'], '448')
        self.assertEqual(current['columns'][0]['id'], '0')
        self.assertIsNone(current['phi'][0][0])
        self.assertEqual(current['both'][2][11], model['both'][450][11])
        self.assertEqual(len([p for p in self.reader.paths if '/tile/' in p]), 1)
        self.assertLess(self.reader.bytes_read, 512 * 1024)
        damaged = copy.deepcopy(index)
        damaged['tiles'][0]['ref'] = damaged['tiles'][1]['ref']
        with self.assertRaises(StoreError):
            correlations.viewport(self.reader, damaged, 0, 0)

    def test_asymmetry_fails_before_commit(self):
        model = matrix(2)
        model['both'][1][0] += 1
        with self.assertRaisesRegex(StoreError, 'symmetric'):
            correlations.publish(self.writer, model, type_id='type', parent=None, step=0,
                                 time_mode='instant', times=['1'], parents=[], view_key='test')

    def test_correlation_scopes_and_eligibility_match_installed_logic(self):
        signature = data.source_signature(FIXTURES / 'tiny_artifact.json')
        requests = [dict(parent=None, step=2, time_mode='cumulative'),
                    dict(parent=None, step=2, time_mode='instant'),
                    dict(parent='sub-supplies', step=0, time_mode='cumulative')]
        refs = [correlations.build(self.writer, signature, 'type', query={'selection': s}) for s in requests]
        for invalid in [{'step': True}, {'step': -1}, {'parent': 'bogus'}, {'time_mode': 'unrecognised'}]:
            with self.assertRaises(StoreError):
                correlations.build(self.writer, signature, 'type', query={'selection': invalid})
        self.commit()
        for req, ref in zip(requests, refs):
            index = self.reader.read(ref)
            model = correlations.viewport(self.reader, index, 0, 0)
            expected = source.build(data.scoped(signature, 'type', {}, {}), data.ladder_for(signature, 'type'),
                                    req['parent'], req['step'], req['time_mode'] == 'cumulative')
            self.assertEqual({key: model[key] for key in expected}, expected)

    def test_cards_and_function_exports_match_installed_logic(self):
        result = data.rules_for(data.source_signature(FIXTURES / 'rules_preview.json'))
        expected = payload(result)
        ref = rules.build(self.writer, result, 'publication')
        self.commit(ref)
        index = self.reader.read(ref)
        page = self.reader.read(index['cards'])
        cards = [self.reader.read(row['detail'], 'card', view_key=index['view_key']) for row in page['items']]
        self.assertEqual(expected, {k: index[k] for k in expected if k != 'cards'} | {'cards': cards})
        request = dict(action='export', publication='publication', agent_type=None, design_digest=index['design_digest'])
        for override in [{'publication': 'different'}, {'design_digest': 'different'}, {'agent_type': 'unknown'}]:
            with self.assertRaises(StoreError):
                rules._export(self.writer, result, request | override, index, index['view_key'])
        worker = Writer(self.root, self.writer.revision, query_key=digest(request))
        query_ref = rules.build(worker, result, 'publication', {'selection': request})
        worker.commit(query_ref)
        name, content = rules._download(self.reader, self.reader.read(query_ref))
        expected = export_response(result, dict(action='export', run_id=result['run_id']))
        self.assertEqual((name, content.decode()), (expected['name'], expected['text']))

    def test_large_confirmed_design_uses_stable_paged_ids(self):
        result = data.rules_for(data.source_signature(FIXTURES / 'rules_preview.json'))
        cards = []
        for n in range(30):
            card = copy.deepcopy(result['cards'][0])
            card['decision']['cohort']['cohort_id'] = f'cohort-{n}'
            cards.append(card)
        result = result | dict(cards=cards, provenance=dict(cohort_design={'design_sha256': 'a' * 64}))
        ref = rules.build(self.writer, result, 'publication')
        self.commit(ref)
        index = self.reader.read(ref)
        self.assertTrue(index['confirmed'])
        self.assertEqual(index['design_digest'], 'a' * 64)
        self.assertGreater(len(index['pages']), 1)
        seen = []
        for i in range(len(index['pages'])):
            items = rules.page_at(self.reader, index['pages'], i, 'rule_cards', view_key=index['view_key'])
            self.assertLessEqual(len(items), 25)
            seen.extend(item['id'] for item in items)
        self.assertEqual(seen, [c['id'] for c in payload(result)['cards']])
