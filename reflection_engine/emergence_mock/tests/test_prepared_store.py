"""Failure and size boundaries for immutable dashboard publications."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dashboard.prepared import store

REV = 'd'*64


def manifest(w, **changes):
    fields = dict(run_id='demo', launch_id=None, source_sha256=w.revision, measurement_sha256=None,
                  rules_sha256=None, builder_version='test', flow_contract='test', branches=[],
                  types=[], more_types=None, default_type_id=None, rules_index=None)
    fields.update(changes)
    return w.write('manifest',fields)


class PreparedStore(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.w = store.Writer(self.root,REV)
        self.r = store.Reader(self.root,REV)

    def test_schema_versions_non_finite_utf8_byte_budget_and_trailing(self):
        for kind in store.CAPS:
            with self.subTest(kind=kind), self.assertRaises(store.StoreError):
                self.w.write(kind,{})
        for bad in (b'{"a":NaN}',b'{"a":1e999}',b'{"a":1,"a":2}',b'{"a":"\xff"}',b'{}\n',b'{}{}'):
            with self.subTest(bad=bad), self.assertRaises(store.StoreError):
                store.decode(bad)
        with self.assertRaises(store.StoreError):
            store.write_small(self.root/'status.json',{'note':'é'*4096})
        with self.assertRaises(store.StoreError):
            self.w.write('page',dict(collection='x',items=['🌏'*16384],offset=0,total=1,next=None))
        m = manifest(self.w)
        self.w.commit(m)
        file = self.root/m['path']
        doc = json.loads(file.read_bytes())
        for change in [dict(schema='reflection.dashboard.manifest.v2'),dict(revision='1'*64),
                       dict(kind='answer'),dict(extra='bad')]:
            raw = store.encode(dict(doc,**change))
            file.write_bytes(raw)
            with self.assertRaises(store.StoreError):
                self.r.read(dict(m,sha256=store.digest(raw),bytes=len(raw)))

    def test_path_length_kind_symlinks_and_checksum(self):
        m = manifest(self.w)
        self.w.commit(m)
        self.r.manifest()
        for bad in [dict(m,path=path) for path in ('/a.json','../a.json','a/../../b.json','a\\b.json',
                                                    'a'*257+'.json','a//b.json','C:/a.json')]+[
                    dict(m,bytes=True),dict(m,bytes=32769),dict(m,sha256='0'*64),
                    dict(m,extra=0),dict(m,kind='answer')]:
            with self.subTest(bad=bad), self.assertRaises(store.StoreError):
                self.r.read(bad,'manifest')
        path = self.root/m['path']
        raw = path.read_bytes()
        path.write_bytes(b'X'+raw[1:])
        with self.assertRaises(store.StoreError):
            self.r.read(m)
        path.unlink()
        actual = self.root/'external.json'
        actual.write_bytes(raw)
        path.symlink_to(actual)
        with self.assertRaises(store.StoreError):
            self.r.read(m)

    def test_10x_rows_and_limit_before_decode(self):
        refs = [self.w.pages('test',list(range(n))) for n in (100,1000)]
        self.w.commit(manifest(self.w))
        for total,ref in zip((100,1000),refs):
            page = self.r.read(ref)
            ids = []
            while page:
                self.assertEqual(page['offset'],len(ids))
                self.assertLessEqual(len(page['items']),25)
                ids.extend(page['items'])
                page = self.r.next(page)
            self.assertEqual(ids,list(range(total)))
        path = self.root/ref['path']
        path.write_bytes(b'x'*65537)
        with patch.object(store,'decode',side_effect=AssertionError('decoded oversize')), self.assertRaises(store.StoreError):
            self.r.read(ref,'page')

    def test_narrative_fragments_reassemble_unicode_and_positions(self):
        huge = '🌏 <note> " €\n'*11000
        step = dict(position=4,stage='framing',family='Profile',evidence_ref='e',text=huge,contribution='why')
        ref = self.w.answer(dict(observation_id='answer',agent_token='str:"42"',steps=[step],
                                 story_status='distinct',story=huge,answer=huge),type_id='citizen',view_key='X')
        self.w.commit(manifest(self.w))
        with self.assertRaises(store.StoreError):
            self.r.read(ref,type_id='other')
        parts = {'story':[],'answer':[],'text':[],'contribution':[]}
        data = self.r.read(ref)
        n = 0
        while data:
            self.assertEqual(data['part'],n)
            f = data['fragment']
            key = f['field']
            self.assertEqual(f['index'],len(parts[key]))
            parts[key].append((data if f['position'] is None else data['steps'][0])[key])
            data = self.r.next(data)
            n += 1
        self.assertGreater(n,10)
        for key,items in parts.items():
            self.assertEqual(''.join(items),'why' if key=='contribution' else huge)

    def test_reject_missing_or_misordered_continuation_before_pointer(self):
        with self.assertRaises(store.StoreError):
            self.w.write('page',dict(collection='x',items=[1],total=2,offset=0,next=None))
        tail = self.w.write('page',dict(collection='x',items=[3],total=3,offset=2,next=None))
        self.w.write('page',dict(collection='x',items=[1],total=3,offset=0,next=tail))
        with self.assertRaisesRegex(store.StoreError,'ordering'):
            self.w.commit(manifest(self.w))
        self.assertFalse((self.root/'current.json').exists())

    def test_staging_corruption_and_precommit_interruption_preserve_previous(self):
        m = manifest(self.w)
        self.w.commit(m)
        old = (self.root/'current.json').read_bytes()
        for mode in ['corrupt','interrupt','stale']:
            w = store.Writer(self.root,'a'*64)
            ref = manifest(w)
            if mode=='corrupt':
                (w.stage/'manifest.json').write_text('{}')
            def interrupt():
                if mode=='interrupt':
                    raise InterruptedError
            with self.assertRaises((store.StoreError,InterruptedError)):
                w.commit(ref,1 if mode=='stale' else 2,fence=interrupt)
            self.assertEqual(old,(self.root/'current.json').read_bytes())
            self.assertEqual(self.r.manifest()['run_id'],'demo')

    def test_cache_byte_bound_and_pinned_query_eviction(self):
        self.w.commit(manifest(self.w))
        before = (self.root/'current.json').read_bytes()
        def query(number):
            w = store.Writer(self.root,REV,query_key=store.digest(number))
            ref = w.pages('stress',['x'*14000])
            w.commit(ref,number+1)
            return ref
        with patch.object(store,'QUERY_LIMIT',35000),patch.object(store,'CACHE_LIMIT',15000):
            first = query(1)
            self.r.read(first)
            with store.lock(self.root/'jobs'/('pin-'+store.digest(1)),shared=True):
                with self.assertRaises(store.StoreError):
                    query(2)
                self.assertTrue((self.root/first['path']).is_file())
            second = query(3)
            self.r.read(second)
            self.assertLessEqual(store._cache_bytes,15000)
            self.assertFalse((self.root/first['path']).is_file())
        self.assertEqual(before,(self.root/'current.json').read_bytes())

    def test_query_eviction_uses_last_access_instead_of_creation_order(self):
        import os
        self.w.commit(manifest(self.w))
        def build(i):
            w = store.Writer(self.root,REV,query_key=store.digest(i))
            ref = w.pages('stress',['x'*14000])
            w.commit(ref,i)
            return ref,w.container
        with patch.object(store,'QUERY_LIMIT',45000):
            first,d1 = build(1)
            second,d2 = build(2)
            os.utime(d1,(1,1))
            os.utime(d2,(2,2))
            self.r.read(first)
            third,_ = build(3)
            self.assertTrue((self.root/first['path']).is_file())
            self.assertFalse((self.root/second['path']).exists())
            self.assertTrue((self.root/third['path']).is_file())
