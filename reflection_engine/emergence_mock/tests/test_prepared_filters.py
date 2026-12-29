"""Regression checks for the single-row controls and displayed/desired scopes."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from dashboard.prepared import filters, jobs, ui, cohort_view
from dashboard.prepared.store import StoreError
from dashboard.state import key


class Rerun(Exception):
    pass


class PreparedFilters(TestCase):
    def setUp(self):
        self.host = MagicMock(session_state={})
        self.host.rerun.side_effect = Rerun
        self.reader = SimpleNamespace(root=Path('unused'), revision='a'*64)
        self.tabs = dict(cohorts='default', correlations='matrix', rules='rules')
        self.enterContext(patch.object(ui, 'st', self.host))
        self.submit = self.enterContext(patch.object(jobs, 'submit'))
        self.submit.return_value = dict(job_id='job', attempt_id='attempt')
        self.status = self.enterContext(patch.object(jobs, 'status'))

    def render(self, tab='cohorts', tid='citizen'):
        return ui._query(self.reader, {}, tid, tab, self.tabs)

    def state(self):
        return self.host.session_state[key('query_state')]

    def ready(self, result):
        q = self.state()['pending']['query']
        self.status.return_value = dict(revision=q['revision'], query_key=jobs.query_key(q),
                                        state='ready', result=result)

    def test_edit_precedes_pending_completion_and_default_never_queues(self):
        with self.assertRaises(Rerun):
            self.render()[2](dict(population=dict(phase=['red'])))
        self.ready('stale')
        self.state()['edit'] = dict(scope=self.state()['epoch'], changes=dict(group_by=dict(context=['abm_colour'])))
        with self.assertRaises(Rerun):
            self.render()
        self.status.assert_not_called()
        q = self.state()['pending']['query']
        self.assertEqual(q['population'], {'phase':['red']})
        self.assertEqual(q['group_by'], {'context':['abm_colour']})
        self.ready('current')
        ref, _, submit = self.render()
        self.assertEqual(ref, 'current')
        with self.assertRaises(Rerun):
            submit(dict(population={}, group_by={}))
        self.assertEqual(self.render()[0], 'default')
        self.assertEqual(self.submit.call_count, 2)

    def test_switches_isolate_jobs_and_keep_only_shared_population(self):
        with self.assertRaises(Rerun):
            self.render()[2](dict(population=dict(task=['a']), group_by=dict(themes=['theme'])))
        stale = self.state()['epoch']
        with self.assertRaises(Rerun):
            self.render('correlations')
        query = self.state()['pending']['query']
        self.assertNotIn('group_by', query)
        self.assertEqual(query['population'], {'task':['a']})
        self.ready('filtered')
        self.state()['edit'] = dict(scope=stale, changes=dict(population={}))
        self.assertEqual(self.render('correlations')[0], 'filtered')
        self.assertEqual(self.render('rules')[0], 'rules')
        with self.assertRaises(Rerun):
            self.render()
        self.assertEqual(self.state()['pending']['query']['group_by'], {'themes':['theme']})
        self.assertEqual(self.render(tid='other')[0], 'default')
        self.reader.revision = 'b'*64
        self.assertEqual(self.render()[0], 'default')
        self.assertIsNone(self.state()['pending'])
        self.assertEqual(self.status.call_count, 1)

    def test_old_manual_classification_is_never_displayed_or_resubmitted(self):
        old = dict(revision=self.reader.revision, type_id='citizen', population=dict(phase=['red']),
                   origin_overrides={'abm_state':'peer'})
        self.host.session_state[key('query_state')] = dict(applied=old, results=dict(
            cohorts=dict(ref='overridden', query=old)), pending=dict(query=old))
        with self.assertRaises(Rerun):
            self.render()
        self.assertNotIn('origin_overrides', self.submit.call_args.kwargs['query'])
        self.assertFalse(self.state()['results'])
        self.ready('default classification')
        self.assertEqual(self.render()[0], 'default classification')

    def test_failure_retry_uses_exact_request_and_keeps_display(self):
        with self.assertRaises(Rerun):
            self.render()[2](dict(population=dict(phase=['blue'])))
        self.ready('blue')
        with self.assertRaises(Rerun):
            self.render()[2](dict(population=dict(phase=['red'])))
        q = self.state()['pending']['query']
        self.ready(None)
        self.status.return_value.update(state='failed', job_id='failed')
        self.host.button.return_value = False
        self.assertEqual(self.render()[0], 'blue')
        self.host.button.side_effect = lambda label, **kw: label == 'Retry'
        with self.assertRaises(Rerun):
            self.render()
        self.assertTrue(self.submit.call_args.kwargs['retry'])
        self.assertEqual(self.submit.call_args.kwargs['query'], q)
        self.ready('red')
        self.assertEqual(self.render()[0], 'red')

    def test_page_lookahead_and_search_preserve_typed_ids(self):
        visited = []
        def options(*args):
            for i in range(100):
                visited.append(i)
                yield f'int:{i}', f'Agent {i}'
        with patch.object(filters, '_choices', options):
            first = filters._menu(None,None,dict(field='agent_token', id=1))
            self.assertEqual(len(visited), 26)
            self.assertTrue(first['more'])
            second = filters._menu(None,None,dict(field='agent_token', id=2, offset=25))
            self.assertEqual(second['rows'][0][0], 'int:25')
            search = filters._menu(None,None,dict(field='agent_token', id=3, term='AGENT 97'))
            self.assertEqual(search['rows'], [('int:97','Agent 97')])
            self.assertFalse(search['more'])
        self.submit.assert_not_called()

    def test_incomplete_or_hidden_fields_cannot_be_applied(self):
        controls = dict(stages=dict(decision='Closing'))
        for values in ({'evidence':[['decision','',None]]}, {'origin': ['peer']},
                       {'evidence':[['decision','Profile']]}, {'task':[True]}):
            with self.assertRaises(StoreError):
                filters._changes(values,'cohorts',controls)
        with self.assertRaises(StoreError):
            filters._changes({'themes':['t']}, 'correlations', controls)
        chosen = dict(phase=['red'], evidence=[['decision','Profile',None],['decision','Profile','item']])
        self.assertEqual(filters._changes(chosen,'cohorts',controls),
                         dict(population=dict(phase=['red']), group_by=dict(evidence=chosen['evidence'])))

    def test_single_row_on_final_page_is_still_a_real_group_choice(self):
        group = dict(cohort_id='g', agents=1, answers=2, label='Phase = red', members={'sha256':'m'}, decisions={})
        summary = dict(selection={}, cohorts={}, view_key='scope')
        for total in (0,1,26):
            with self.subTest(total=total), patch.object(cohort_view,'st') as st, \
                    patch.object(cohort_view,'_page') as page, patch.object(cohort_view,'cohort_list') as card:
                st.session_state = {}
                left, right = MagicMock(), MagicMock()
                st.columns.return_value = [left, right]
                st.selectbox.return_value = 'g'
                card.return_value = {}
                page.side_effect = [dict(items=[group] if total else [],total=total,offset=max(0,total-1)),
                                    dict(items=[]),dict(items=[])]
                cohort_view.render_cohorts(None,summary,key='view',submit=self.submit)
                left.container.assert_called_once_with(height=650, border=True)
                if total:
                    right.container.assert_called_once_with(height=650, border=True)
                    self.assertIsNone(card.call_args.kwargs['height'])
                self.assertEqual(st.selectbox.called, total > 1)
                self.assertEqual(card.called, bool(total))
                if total:
                    self.assertEqual(card.call_args.kwargs['groups'][0]['label'], 'Phase = red' if total==1 else '')

    def test_message_from_another_type_uses_population_identity(self):
        from dashboard.emergence import cohorts, cohort_builder
        from dashboard.emergence.identity import typed_identity_token
        from dashboard.emergence.origin import classify
        # A type-scoped graph contains only the recipient, but the private index
        # retains identities across types, including a numeric sender.
        agents = frozenset(map(typed_identity_token, ['citizen', 42]))
        answers = {'a':dict(agent='citizen', type='Citizen', point=1, action='y',
                            action_label='Yes', answer='Yes')}
        steps = [dict(source='other_agent_report', sender=v, stage='decision', text='Message', ref=str(v))
                 for v in (42, '42')]
        inputs = cohorts.Inputs(answers, {}, {}, {}, {'a':steps}, agents)
        paths = cohorts.paths(inputs, ['a'])
        self.assertEqual([s['origin'] for s in paths[0]['steps']],
                         [classify('other_agent_report', v, 'citizen', agents) for v in (42,'42')])
        self.assertEqual([s['family'] for s in paths[0]['steps']], ['Agent message','Announcement'])
        matches = cohort_builder.evidence_index(inputs,['a'])['matches']
        self.assertIn(('decision','Agent message',None),matches)
        self.assertIn(('decision','Announcement',None),matches)

    def test_graph_actions_use_existing_controls(self):
        summary = dict(type_id='citizen', group_by={})
        decision = dict(flow=dict(sha256='scope'), question='Question', siblings=['a','b'])
        frame = dict(mode='source', history=[dict(c=1,a='mark')])
        graph = dict(payload=dict(id='graph', frame=frame), flags={}, mode='aggregate')
        reader = MagicMock()
        reader.read.return_value = graph
        for action, expected in [
            (dict(compare=True), dict(compare=['a','b'])),
            (dict(export='links'), dict(mode='source', zoom=frame['history'], export=dict(kind='links',flag=None))),
        ]:
            with self.subTest(action=action), patch.object(cohort_view,'st') as st, \
                    patch.object(cohort_view,'evidence_flow') as flow, patch.object(cohort_view,'render_reader'):
                st.session_state = {key('test_flow'):dict(scope='scope',id='graph',seq=1,**action)}
                submit = MagicMock()
                cohort_view._graph(reader, summary, decision, 'test', submit, {})
                submit.assert_called_once_with(dict(group_by={},selection={},display=expected))
                self.assertEqual(flow.call_args.args[0]['compare_count'],2)
                st.popover.assert_not_called()
