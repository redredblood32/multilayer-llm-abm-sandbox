"""Bounded cohort documents retain observation identity and conditional flow mass."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dashboard.emergence.cohorts import Inputs
from dashboard.prepared import cohorts
from dashboard.prepared.reader import _response_page, _record, _action
from dashboard.prepared.store import Reader, Writer


def population(n=84, exceptions=14):
    answers, chains = {}, {}
    for i in range(n):
        oid = f'obs-{i:04}'
        phase = 'blue' if i % 2 else 'gold'
        answers[oid] = dict(agent='1' if i == 0 else i, type='type', point=1, tick=i, phase=phase,
                            task='task', order='task', title='Test', question='Would you?',
                            context=dict(decision_point=1, abm_colour=phase), space='s',
                            action='yes', action_label='Yes', answer='Response to ' + oid, story='')
        sources = ('profile_fact',)*3 if i < exceptions else ('abm_state','profile_fact','behavioral_pathway')
        chains[oid] = [dict(stage=stage, source=source, ref=source, sender=None, position=j,
                            text='Recorded ' + source, why='Contribution')
                       for j, (stage,source) in enumerate(zip(('framing','narrowing','decision'),sources))]
    return Inputs(answers, {'s':[('yes','Yes')]}, {}, {'type':{}}, chains,
                  frozenset(a['agent'] for a in answers.values()))


class PreparedCohorts(TestCase):
    def publish(self, inputs, **kwargs):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        writer = Writer(Path(directory.name), 'b'*64)
        summary = cohorts.build_cohorts(None, inputs, 'type', writer, **kwargs)
        manifest = dict(run_id='sample', launch_id=None, source_sha256='b'*64, measurement_sha256=None,
                        rules_sha256=None, builder_version='1', flow_contract='test', branches=[], types=[],
                        more_types=None, default_type_id=None, rules_index=None)
        writer.commit(writer.write('manifest', manifest))
        reader = Reader(writer.root, writer.revision)
        return reader, summary, reader.read(summary['initial_decision'], 'decision')

    def test_exact_repeated_flags_paging_and_typed_members(self):
        reader, summary, decision = self.publish(population())
        self.assertEqual(decision['total'], 84)
        self.assertEqual(decision['flag_counts']['agents'], 14)
        flags = list(cohorts._all(reader, decision['flags']))
        self.assertGreater(len(flags), 25)
        self.assertEqual(len({row['return_key'] for row in flags}), len(flags))
        same = [row for row in flags if row['observation_id'] == 'obs-0000']
        self.assertGreater(len(same), 1)
        self.assertEqual(len({row['answer']['sha256'] for row in same}), 1)
        group = next(cohorts._all(reader, summary['cohorts']))
        members = list(cohorts._all(reader, group['members']))
        self.assertEqual(len({row['agent_token'] for row in members}), 84)
        page = _response_page(reader, decision, oid='obs-0083')
        self.assertEqual(page['offset'], 75)
        self.assertFalse(any('/answer/' in p for p in reader.paths))
        row = page['items'][-1]
        nav = {}
        _action(nav, dict(scope='s', action='read', id='obs-0083', origin='list-obs-0083'), 's')
        markup = _record(reader, row, nav, {'yes':'Yes'})
        self.assertIn('Response to obs-0083', markup)
        self.assertIn('Back to responses', markup)
        _action(nav, dict(scope='s', action='back'), 's')
        self.assertEqual(nav['target'], 'list-obs-0083')
        with self.assertRaisesRegex(ValueError, 'Agent'):
            cohorts.validate_selection(reader, summary, dict(agent_token='unknown'))

    def test_grouping_and_foreign_selections(self):
        inputs = population()
        query = dict(group_by=dict(context=['abm_colour'], evidence=[['decision','Profile',None]]))
        reader, summary, _ = self.publish(inputs, query=query)
        groups = list(cohorts._all(reader, summary['cohorts']))
        self.assertEqual(sorted(g['answers'] for g in groups), [7,7,35,35])
        with self.assertRaisesRegex(ValueError, 'decision'):
            cohorts.validate_selection(reader, summary, dict(decision_id='unknown'))
        with self.assertRaisesRegex(ValueError, 'evidence criterion'):
            self.publish(inputs, query=dict(group_by=dict(evidence=[['decision','Nonexistent',None]])))

    @patch.object(cohorts, 'GRAPH_LIMIT', 1024)
    def test_aggregate_drilldown_and_export(self):
        inputs = population(30,1)
        reader, summary, decision = self.publish(inputs)
        graph = reader.read(decision['flow'], 'flow')
        self.assertEqual(graph['mode'], 'aggregate')
        closing = graph['payload']['views']['source']['columns'][2]['nodes']
        mark = next(n for n in closing if n['label']=='Profile')
        display = dict(mode='source', zoom=[dict(c=2, a=mark['id'], b=None)], export=dict(kind='nodes'))
        reader, _, decision = self.publish(inputs, query=dict(selection=summary['selection'],display=display))
        frame = reader.read(decision['flow'], 'flow')['payload']
        self.assertEqual(frame['individual']['observation_id'], 'obs-0000')
        self.assertEqual(frame['frame']['mass'], 1)
        self.assertEqual(decision['response_count'], 1)
        self.assertIn('obs-0000', reader.read(decision['export'], 'export')['text'])

    def test_multi_level_directory_reads_only_the_target_response_page(self):
        reader, _, decision = self.publish(population(640,1))
        self.assertLessEqual(len(decision['response_index']), 25)
        self.assertIn('branch', decision['response_index'][-1])
        before = len(reader.paths)
        page = _response_page(reader, decision, oid='obs-0639')
        self.assertEqual(page['items'][-1]['observation_id'], 'obs-0639')
        self.assertEqual(len(reader.paths) - before, 2)
        self.assertEqual(_response_page(reader, decision, offset=625), page)
        self.assertIsNone(_response_page(reader, decision, oid='zzz'))

    def test_deep_previous_replays_pages_with_two_cursors(self):
        from dashboard.prepared.cohort_view import _page
        reader, _, decision = self.publish(population())
        with patch('dashboard.prepared.cohort_view.st') as ui:
            ui.session_state = {}
            def page():
                ui.button.reset_mock()
                result = _page(reader,decision['responses'],'cursor',label='answers')
                self.assertLessEqual(len(ui.session_state['cursor']), 3)
                buttons = {call.args[0]:call.kwargs['on_click'] for call in ui.button.call_args_list}
                return result['offset'], buttons
            offset, controls = page()
            for direction, expected in [('→',25),('→',50),('→',75),('←',50),('←',25),('←',0)]:
                controls[direction]()
                offset, controls = page()
                self.assertEqual(offset, expected)
