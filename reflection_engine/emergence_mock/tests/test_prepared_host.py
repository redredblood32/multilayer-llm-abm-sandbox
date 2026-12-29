"""The dashboard host must never attach older results to a new selection."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from dashboard import shell
from dashboard.state import key
from dashboard.prepared import jobs, routing, ui, store, backfill


class Rerun(Exception):
    pass


class PreparedHost(TestCase):
    def test_matching_type_is_only_a_seed_and_single_type_has_no_picker(self):
        state = {'reflection_agent_type_selection': ('measurement','b')}
        host = Mock(session_state=state)
        with patch.object(shell,'st',host):
            types = {'a':'Citizen','b':'Citizen copy'}
            self.assertEqual(shell.type_picker(types,'first','measurement'),'b')
            self.assertEqual(host.pills.call_args.args[1],['a','b'])
            state[key('query_state')] = {'pending':'old'}
            state[key('dashboard_view')] = 'Label correlations'
            state[key('agent_type')] = 'a'
            shell._choose_type()
            self.assertNotIn(key('query_state'),state)
            self.assertEqual(state[key('dashboard_view')],'Label correlations')
            self.assertEqual(shell.type_picker(types,'first','measurement'),'a')
            self.assertEqual(state['reflection_agent_type_selection'],('measurement','a'))
            host.reset_mock()
            self.assertEqual(shell.type_picker({'z':'Only'},'second','other'),'z')
            host.pills.assert_not_called()
            self.assertNotIn(key('dashboard_view'),state)
            self.assertIsNone(shell.type_picker({},'empty','no-types'))
            host.info.assert_called_once()

    def test_two_rapid_requests_and_navigation_only_await_latest_job(self):
        session = {}
        host = Mock(session_state=session)
        host.rerun.side_effect = Rerun
        reader = SimpleNamespace(root=Path('unused'),revision='1'*64)
        tabs = {'cohorts':'default','correlations':'matrix'}
        def view(name='cohorts'):
            return ui._query(reader,{},'type',name,tabs)
        attempts = [dict(job_id=k,attempt_id=k) for k in ('old','new','matrix')]
        with patch.object(ui,'st',host),patch.object(jobs,'submit',side_effect=attempts),patch.object(jobs,'status') as status:
            submit = view()[2]
            for phase in ('blue','red'):
                with self.assertRaises(Rerun):
                    submit(dict(population=dict(phase=[phase])))
            state = session[key('query_state')]
            q = state['pending']['query']
            status.return_value = dict(revision=reader.revision,query_key=jobs.query_key(q),
                                       state='ready',attempt_id='new',result='latest')
            result,settings,_ = view()
            self.assertEqual((result,settings['population']),('latest',dict(phase=['red'])))
            status.assert_called_once_with(reader.root,'new')
            with self.assertRaises(Rerun):
                view('correlations')
            self.assertEqual(view()[0],'latest')
            self.assertIsNone(state['pending'])
            self.assertEqual(status.call_count,1)

    def test_ready_revision_has_no_unpublished_fallback_and_rejects_unsafe_links(self):
        with TemporaryDirectory() as base:
            root,src = routing.binding(base,'reflection','save')
            with patch.object(ui,'st',Mock(session_state={},query_params={'reflection':'save'})), \
                 patch.object(jobs,'submit',return_value={'state':'queued'}) as submit,patch.object(ui,'_status'):
                ui.render(base)
                submit.assert_called_once_with(root,src)
            with self.assertRaises(store.StoreError):
                routing.selected({},dict(reflection='../invalid'),base)
            store.write_small(root/'binding.json',dict(key='save',kind='reflection',launch='combined'))
            state, params = {},dict(reflection='save')
            _,source = routing.selected(state,params,base)
            self.assertEqual(source['kind'],'rules_launch')
            self.assertEqual(params,dict(rules_launch='combined'))
            self.assertEqual(state['reflection_output_run'],'save')

    def test_new_publication_invalidates_old_stamp_without_propagating_queue_failure(self):
        with TemporaryDirectory() as base:
            root,old = routing.binding(base,'reflection','one')
            with patch.object(jobs,'submit',side_effect=OSError('queue unavailable')),self.assertLogs(backfill.__name__):
                backfill.published(base,execution='one')
            self.assertNotEqual(old['stamp'],routing.binding(base,'reflection','one')[1]['stamp'])
            self.assertFalse((root/'current.json').exists())
