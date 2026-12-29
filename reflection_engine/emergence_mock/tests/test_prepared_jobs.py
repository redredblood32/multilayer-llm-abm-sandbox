"""Exercise the same detached queue used by Streamlit, with no network access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import time
from unittest import TestCase
from unittest.mock import patch

from dashboard.prepared import jobs, routing, store


class DashboardJobs(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        run = self.base/'run_fixture'
        run.mkdir()
        shutil.copy(Path(__file__).parents[1]/'fixtures/readiness_artifact.json',run/'run_fixture_artifact.json')
        self.root,self.source = routing.binding(self.base,'reflection','fixture')

    def wait(self, s):
        deadline = time.monotonic()+30
        while time.monotonic()<deadline:
            s = jobs.status(self.root,s['job_id'])
            if s['state'] not in jobs.ACTIVE and 'peak_rss' in s:
                return s
            time.sleep(.05)
        self.fail(str(s))

    def test_standalone_worker_dedup_query_and_default_preservation(self):
        with ThreadPoolExecutor(4) as pool:
            states = list(pool.map(lambda _: jobs.submit(self.root,self.source),range(4)))
        self.assertEqual(len({s['attempt_id'] for s in states}),1)
        s = self.wait(states[0])
        self.assertEqual(s['state'],'ready',s)
        self.assertLess(s['peak_rss'],jobs.MEMORY_LIMIT)
        default = (self.root/'current.json').read_bytes()
        reader = store.Reader(self.root)
        t = reader.manifest()['types'][0]['type_id']
        q = dict(schema=jobs.QUERY,revision=s['revision'],view='cohorts',type_id=t,request_id='first')
        a = jobs.submit(self.root,self.source,query=q)
        b = jobs.submit(self.root,self.source,query=dict(q,request_id='second'))
        self.assertEqual(a['attempt_id'],b['attempt_id'])
        custom = self.wait(a)
        self.assertEqual(custom['state'],'ready',custom)
        self.assertTrue(reader.read(custom['result'],'type',type_id=t)['label'])
        self.assertEqual(default,(self.root/'current.json').read_bytes())
        self.assertEqual(jobs.submit(self.root,self.source,query=q)['state'],'ready')
        with self.assertRaises(store.StoreError):
            jobs.submit(self.root,self.source,query=dict(q,revision='e'*64))

    def test_query_hash_ordered_history_and_set_filters(self):
        q = dict(schema=jobs.QUERY,revision='d'*64,type_id='type',view='cohorts',request_id='A',
                 population=dict(phase=['2','1','1']),display=dict(zoom=[1,2]))
        self.assertEqual(jobs.query_key(q),jobs.query_key(dict(q,request_id='B',population=dict(phase=['1','2']))))
        self.assertNotEqual(jobs.query_key(q),jobs.query_key(dict(q,display=dict(zoom=[2,1]))))
        for bad in [dict(q,unknown=True),dict(q,type_id=None),dict(q,request_id='a'*8192),dict(q,population=dict(extra=[]))]:
            with self.assertRaises(store.StoreError):
                jobs.query_key(bad)

    @patch.object(jobs,'_spawn')
    def test_interrupted_attempt_retries_and_late_worker_fenced(self, spawn):
        s = jobs.submit(self.root,self.source)
        folder = self.root/'jobs'/s['job_id']
        store.write_small(folder/'status.json',dict(s,state='running',updated_at='2000-01-01T00:00:00+00:00'))
        self.assertEqual(jobs.status(self.root,s['job_id'])['error']['code'],'interrupted')
        newer = jobs.submit(self.root,self.source,retry=True)
        self.assertNotEqual(s['attempt_id'],newer['attempt_id'])
        with self.assertRaises(store.StoreError):
            jobs._run(self.root,s['job_id'],s['attempt_id'])
        self.assertEqual(jobs.cancel(self.root,s['job_id'])['state'],'cancelled')
        self.assertFalse((self.root/'current.json').exists())

    @patch.object(jobs,'_spawn')
    def test_newer_generation_supersedes_older_build(self, spawn):
        old = jobs.submit(self.root,self.source)
        new = jobs.submit(self.root,dict(self.source,stamp='changed'))
        self.assertEqual(jobs.status(self.root,old['job_id'])['state'],'superseded')
        self.assertGreater(new['generation'],old['generation'])
        with self.assertRaises(store.StoreError):
            jobs._run(self.root,old['job_id'],old['attempt_id'])

    def test_reconcile_after_pointer_swap_before_ready_status(self):
        s = jobs.submit(self.root,self.source)
        ready = self.wait(s)
        self.assertEqual(ready['state'],'ready')
        jobs._save(self.root,ready,state='publishing')
        self.assertEqual(jobs.status(self.root,s['job_id'])['result'],ready['result'])

    def test_preflight_rejects_foreign_ids_but_accepts_applied_custom_cohort(self):
        s = self.wait(jobs.submit(self.root,self.source))
        r = store.Reader(self.root,s['revision'])
        t = r.manifest()['types'][0]
        q = dict(schema=jobs.QUERY,revision=s['revision'],request_id='scope',type_id=t['type_id'],view='cohorts')
        d = r.read(r.read(t['summary'])['initial_decision'])
        original = dict(cohort_id=d['cohort_id'],decision_id=d['decision_id'])
        with patch.object(jobs,'_spawn') as spawn:
            for bad in [dict(q,type_id='foreign'),dict(q,selection=dict(original,decision_id='foreign')),
                        dict(q,selection=dict(original,cohort_id='foreign')),dict(q,selection=dict(original,agent_token='foreign')),
                        dict(q,selection=dict(original,outcome_key='foreign'))]:
                with self.assertRaises(store.StoreError):
                    jobs.submit(self.root,self.source,query=bad)
            spawn.assert_not_called()
        q['group_by'] = dict(context=['decision_point'])
        custom = self.wait(jobs.submit(self.root,self.source,query=q))
        self.assertEqual(custom['state'],'ready',custom)
        current = r.read(custom['result'])['defaults']['selection']
        self.assertNotEqual(current['cohort_id'],original['cohort_id'])
        q['selection'] = current
        with self.assertRaises(store.StoreError):
            jobs.submit(self.root,self.source,query=q)
        with self.assertRaises(store.StoreError):
            jobs.submit(self.root,self.source,query=q,context_ref=dict(custom['result'],sha256='0'*64))
        applied = self.wait(jobs.submit(self.root,self.source,query=q,context_ref=custom['result']))
        self.assertEqual(applied['state'],'ready',applied)

    def test_worker_exit_during_staging_promotion_and_pointer_swap(self):
        """Force abrupt process death with no Python unwinding at each boundary."""
        import subprocess
        import sys
        base = Path(__file__).resolve().parents[1]
        first = self.wait(jobs.submit(self.root,self.source))
        self.assertEqual(first['state'],'ready')
        script = """
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parent.parent))
from dashboard.prepared import jobs,store
root,job,attempt,point=sys.argv[1:]
root=Path(root)
original=store.os.replace
def swap(a,b):
    dst=Path(b)
    if point=='staging' and dst.name==attempt:
        os._exit(86)
    if point=='promotion' and dst==root/'current.json':
        os._exit(86)
    original(a,b)
    if point=='committed' and dst==root/'current.json':
        os._exit(86)
store.os.replace=swap
jobs._run(root,job,attempt)
"""
        for boundary in ('staging','promotion','committed'):
            previous = (self.root/'current.json').read_bytes()
            with patch.object(jobs,'_spawn'):
                s = jobs.submit(self.root,self.source,retry=True)
            died = subprocess.run([sys.executable,'-c',script,str(self.root),s['job_id'],s['attempt_id'],boundary],
                                  cwd=base,capture_output=True,timeout=30)
            self.assertEqual(died.returncode,86,died.stderr)
            status_path = self.root/'jobs'/s['job_id']/'status.json'
            store.write_small(status_path,dict(store.read_small(status_path),updated_at='2000-01-01T00:00:00+00:00'))
            result = jobs.status(self.root,s['job_id'])
            if boundary=='committed':
                self.assertEqual(result['state'],'ready')
                self.assertEqual(store.Reader(self.root).pointer()['manifest'],result['result'])
            else:
                self.assertEqual(result['state'],'failed')
                self.assertEqual(previous,(self.root/'current.json').read_bytes())
                self.assertEqual(self.wait(jobs.submit(self.root,self.source,retry=True))['state'],'ready')

    def test_worker_rss_ceiling_terminates_only_the_dashboard_child(self):
        with patch.object(jobs,'_spawn'):
            s = jobs.submit(self.root,self.source)
        with patch.object(jobs,'MEMORY_LIMIT',1):
            jobs._supervise(self.root,s['job_id'],s['attempt_id'])
        result = jobs.status(self.root,s['job_id'])
        self.assertEqual(result['state'],'failed')
        self.assertEqual(result['error']['code'],'memory_limit')
        self.assertFalse((self.root/'current.json').exists())
        self.assertEqual(self.wait(jobs.submit(self.root,self.source,retry=True))['state'],'ready')

    def test_selection_pages_preserve_query_key_and_detect_tampering(self):
        s = self.wait(jobs.submit(self.root,self.source))
        r = store.Reader(self.root,s['revision'])
        t = r.manifest()['types'][0]
        summary = r.read(t['summary'])
        group = r.read(summary['cohorts'])['items'][0]
        agents = [a['agent_token'] for a in r.read(group['members'])['items']]
        q = dict(schema=jobs.QUERY,revision=s['revision'],request_id='long',type_id=t['type_id'],view='cohorts',
                 population=dict(agent_token=agents*400),group_by=dict(context=[]))
        self.assertGreater(len(store.encode(q)),8192)
        compact = jobs.compact(self.root,q)
        self.assertLessEqual(len(store.encode(compact)),8192)
        self.assertEqual(jobs.expand(self.root,compact),q)
        self.assertEqual(jobs.query_key(q),jobs.query_key(compact))
        self.assertEqual(jobs.query_key(q),jobs.query_key(dict(q,population=dict(agent_token=agents))))
        with self.assertRaises(store.StoreError):
            jobs.expand(self.root,dict(compact,type_id='other'))
        custom = self.wait(jobs.submit(self.root,self.source,query=compact))
        self.assertEqual(custom['state'],'ready',custom)
        self.assertLessEqual((self.root/'jobs'/custom['job_id']/'query.json').stat().st_size,8192)
        first = compact['selection_ref']['first']
        (self.root/first['path']).write_bytes(b'{}')
        with self.assertRaises(store.StoreError):
            jobs.expand(self.root,compact)
