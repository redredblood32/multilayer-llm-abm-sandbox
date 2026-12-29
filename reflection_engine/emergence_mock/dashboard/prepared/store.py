"""Bounded, checksummed dashboard documents. No analytical or Streamlit imports."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from threading import RLock
import uuid

KiB = 1024
SMALL = 8 * KiB
QUERY_LIMIT = 256 * 1024 * KiB
CACHE_LIMIT = 8 * 1024 * KiB
PREFIX = 'reflection.dashboard.'
FIELDS = {
    'manifest': 'run_id launch_id source_sha256 measurement_sha256 rules_sha256 builder_version flow_contract branches types more_types default_type_id rules_index',
    'type': 'label agent_count observation_count tabs defaults filters cohorts initial_decision',
    'decision': 'decision_id task_id action_space_id cohort_id question total open_count outcomes flag_counts patterns flags flow responses',
    'page': 'collection total offset items next',
    'answer': 'observation_id agent_token part steps story_status story answer next',
    'flow': 'contract mode payload flags',
    'rules_index': 'run_id publication design_digest confirmed headline summary families rows selected export cards download',
    'card': 'id family row title status options',
    'correlation_index': 'type_id parent step time_mode times parents n agents coverage labels tiles size label_digest',
    'tile': 'r0 r1 c0 c1 phi both label_digest',
    'export': 'name part text next publication design_digest',
}
CAPS = {kind: 64 * KiB for kind in FIELDS}
CAPS.update(manifest=32*KiB, flow=256*KiB, tile=256*KiB, card=256*KiB)
ROWS = {
    'cohorts': 'cohort_id label criteria answers agents members decisions',
    'patterns': 'outcome_key stage eligible status top_tags top_count at_50 at_70 alternatives',
    'flags': 'flag_id observation_id agent_token agent_label outcome_key stage used_tags used_count usual_tags usual_count eligible answer return_key',
    'responses': 'observation_id agent_token agent_label outcome_key answer',
}
HEX = re.compile(r'[0-9a-f]{64}')
TOKEN = re.compile(r'[a-zA-Z0-9_-]{1,96}')
REF = {'kind', 'path', 'bytes', 'sha256'}
_cache = OrderedDict()
_cache_bytes = 0
_cache_lock = RLock()


class StoreError(ValueError):
    """A stale, incomplete, invalid or oversized dashboard document."""


def require(ok, message='Invalid dashboard document'):
    if not ok:
        raise StoreError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise StoreError('Invalid JSON value') from exc


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else encode(value)).hexdigest()


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'Duplicate JSON key')
    return obj


def _number(text):
    number = float(text)
    require(math.isfinite(number), 'Non-finite number')
    return number


def decode(raw):
    try:
        text = raw.decode('utf-8')
        obj, end = json.JSONDecoder(object_pairs_hook=_object, parse_float=_number,
                                    parse_constant=_number).raw_decode(text)
        require(end == len(text) and isinstance(obj, dict), 'Trailing data or invalid document')
        return obj
    except (ValueError, RecursionError) as exc:
        raise StoreError('Invalid dashboard JSON') from exc


def _read(path, limit):
    try:
        with path.open('rb') as f:
            size = os.fstat(f.fileno()).st_size
            require(0 < size <= limit, 'Invalid file length')
            raw = f.read(limit + 1)
            require(len(raw) == size, 'File changed while reading')
            return raw
    except OSError as exc:
        raise StoreError('Dashboard file unavailable') from exc


def read_small(path):
    return decode(_read(Path(path), SMALL))


def _sync(directory):
    if os.name != 'nt':
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_small(path, data):
    path = Path(path)
    raw = encode(data)
    require(len(raw) <= SMALL, 'Dashboard control file exceeds 8 KiB')
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('wb', dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
        _sync(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock(path, *, wait=True, shared=False):
    """OS locks expire on process death. Never unlink a live lock file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if os.name == 'nt':
            import msvcrt
            import time
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if not wait:
                        raise BlockingIOError
                    time.sleep(.05)
        else:
            import fcntl
            flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(f.fileno(), flags | (0 if wait else fcntl.LOCK_NB))
        yield f


def _fields(obj, fields):
    require(isinstance(obj, dict) and set(fields.split()) <= obj.keys(), 'Missing dashboard fields: '+fields)


def _count(*values):
    require(all(type(v) is int and v >= 0 for v in values), 'Invalid count')


def _strings(*values):
    require(all(isinstance(v, str) and v for v in values), 'Invalid identifier')


def _sha(*values):
    require(all(isinstance(v, str) and HEX.fullmatch(v) for v in values), 'Invalid digest')


def _safe(root, relative):
    require(isinstance(relative, str) and 0 < len(relative) <= 256 and
            re.fullmatch(r'[A-Za-z0-9_.\-/]+', relative) and relative.endswith('.json') and
            all(x not in ('', '..', '.') for x in relative.split('/')), 'Unsafe dashboard path')
    path = root
    for part in relative.split('/'):
        path = path / part
        require(not path.is_symlink(), 'Symbolic link in dashboard path')
    return path


def _ref(ref, kind=None):
    require(isinstance(ref, dict) and ref.keys() == REF, 'Invalid file reference')
    k = ref['kind']
    require(isinstance(k, str) and k in CAPS and (kind is None or kind == k), 'Unexpected file kind')
    require(type(ref['bytes']) is int and 0 < ref['bytes'] <= CAPS[k], 'File exceeds byte cap')
    _sha(ref['sha256'])
    path = ref['path']
    require(isinstance(path, str) and 0 < len(path) <= 256 and
            re.fullmatch(r'[A-Za-z0-9_.\-/]+', path) and path.endswith('.json') and
            all(x not in ('', '..', '.') for x in path.split('/')), 'Unsafe reference')
    return ref


def _optional(data, **kinds):
    for key, kind in kinds.items():
        if data[key] is not None:
            _ref(data[key], kind)


def _refs(obj):
    if isinstance(obj, dict):
        if 'path' in obj and ('sha256' in obj or 'bytes' in obj):
            yield _ref(obj)
        else:
            for value in obj.values():
                yield from _refs(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _refs(value)


def _row(name, item):
    if name not in ROWS:
        return
    _fields(item, ROWS[name])
    if name == 'cohorts':
        _strings(item['cohort_id'])
        _count(item['answers'], item['agents'])
        _ref(item['members'], 'page')
        _ref(item['decisions'], 'page')
    if name in ('flags', 'responses'):
        _strings(item['agent_token'], item['observation_id'])
        _ref(item['answer'], 'answer')
    if name in ('flags', 'patterns'):
        _strings(item['outcome_key'])
        require(item['stage'] in ('opening', 'supporting', 'closing', 'whole argument'), 'Invalid stage')
        _count(item['eligible'])
        for name_ in ('used_tags','usual_tags') if name=='flags' else ('top_tags',):
            tags = item[name_]
            require(isinstance(tags,list))
            if item['stage']=='whole argument' and tags:
                require(len(tags)==3 and all(isinstance(group,list) and all(isinstance(t,str) for t in group) for group in tags))
            else:
                require(all(isinstance(t,str) for t in tags))
        if name == 'flags':
            _strings(item['flag_id'], item['return_key'])
            _count(item['used_count'], item['usual_count'])
            require(item['used_count']+item['usual_count'] <= item['eligible'])
        else:
            _count(item['top_count'])
            require(item['top_count'] <= item['eligible'])
            _optional(item, alternatives='page')


def _validate(kind, d):
    _fields(d, FIELDS[kind])
    if kind == 'manifest':
        _sha(d['source_sha256'])
        _sha(*(d[k] for k in ('measurement_sha256', 'rules_sha256') if d[k] is not None))
        _strings(d['builder_version'], d['flow_contract'])
        require(isinstance(d['branches'], list) and isinstance(d['types'], list))
        for branch in d['branches']:
            _fields(branch, 'name state reason')
        for t in d['types']:
            _fields(t, 'type_id label summary')
            _strings(t['type_id'])
            _ref(t['summary'], 'type')
        require(len({t['type_id'] for t in d['types']}) == len(d['types']))
        _optional(d, more_types='page', rules_index='rules_index')
    elif kind == 'type':
        _count(d['agent_count'], d['observation_count'])
        require(isinstance(d['tabs'], list) and isinstance(d['defaults'],dict))
        for t in d['tabs']:
            _fields(t, 'key enabled reason entry')
            require(type(t['enabled']) is bool)
            _optional(t, entry=None)
        _optional(d, filters='page', cohorts='page', initial_decision='decision')
    elif kind == 'decision':
        _strings(d['decision_id'], d['task_id'], d['cohort_id'])
        require(isinstance(d['action_space_id'],str) and isinstance(d['question'],str))
        _count(d['total'], d['open_count'])
        require(isinstance(d['outcomes'], list))
        for outcome in d['outcomes']:
            _fields(outcome, 'key label count')
            _count(outcome['count'])
        require(sum(x['count'] for x in d['outcomes'])+d['open_count']==d['total'], 'Outcome total mismatch')
        counts = d['flag_counts']
        names = 'agents observations comparisons routes'
        _fields(counts, names)
        _count(*(counts[k] for k in names.split()))
        require(counts['agents'] <= counts['observations'] <= d['total'] and
                counts['observations'] <= counts['comparisons'] and counts['routes'] <= counts['comparisons'])
        _optional(d, patterns='page', flags='page', flow='flow', responses='page')
    elif kind == 'page':
        _count(d['total'], d['offset'])
        _strings(d['collection'])
        require(isinstance(d['items'], list) and len(d['items']) <= 25, 'Invalid page size')
        end = d['offset'] + len(d['items'])
        require(end <= d['total'] and (end == d['total']) == (d['next'] is None)
                and (bool(d['items']) or not d['total']), 'Missing or invalid continuation')
        _optional(d, next='page')
        for item in d['items']:
            _row(d['collection'], item)
        if d['collection']=='responses':
            ids = [item['observation_id'] for item in d['items']]
            require(ids==sorted(set(ids)), 'Response page is out of order')
        if d['collection']=='flags':
            require(len(set(item['return_key'] for item in d['items']))==len(d['items']), 'Duplicate flag row')
    elif kind == 'answer':
        _strings(d['observation_id'], d['agent_token'])
        _count(d['part'])
        require(isinstance(d['steps'], list))
        for step in d['steps']:
            _fields(step, 'position stage family evidence_ref text contribution')
            _count(step['position'])
        require([s['position'] for s in d['steps']] == sorted(s['position'] for s in d['steps']))
        _optional(d, next='answer')
        frag = d.get('fragment')
        if frag is not None:
            _fields(frag, 'field position index last')
            _count(frag['index'])
            require(frag['field'] in ('text','contribution','story','answer') and type(frag['last']) is bool)
            require(frag['last'] or d['next'] is not None, 'Missing answer fragment')
    elif kind == 'flow':
        require(d['mode'] in ('full','view','aggregate') and isinstance(d['payload'],dict))
        _strings(d['contract'])
    elif kind == 'tile':
        _count(*(d[k] for k in ('r0','r1','c0','c1')))
        nr, nc = d['r1']-d['r0'], d['c1']-d['c0']
        require(0 < nr <= 64 and 0 < nc <= 64)
        for key in ('phi', 'both'):
            require(isinstance(d[key], list) and len(d[key])==nr and
                    all(isinstance(row,list) and len(row)==nc for row in d[key]), 'Invalid tile shape')
        for row in d['both']:
            _count(*row)
        require(all(v is None or type(v) in (float,int) and abs(v)<=1.0000001 for row in d['phi'] for v in row))
    elif kind == 'correlation_index':
        _count(d['n'], d['agents'], d['size'])
        if d['labels'] is not None:
            _ref(d['labels'], 'page')
    elif kind == 'rules_index':
        _optional(d, cards='page', download='export')
    elif kind == 'export':
        _count(d['part'])
        _optional(d, next='export')
        if 'parts' in d:
            _count(d['parts'])
            require(d['parts']>d['part'] and (d['next'] is None)==(d['part']+1==d['parts']))
    elif kind == 'card':
        _strings(d['id'])


def _continuation(left, right):
    if 'collection' in left:
        require(left['collection']==right['collection'] and left['total']==right['total'] and
                left['offset']+len(left['items'])==right['offset'], 'Broken page ordering')
        if left['collection']=='responses':
            require(left['items'][-1]['observation_id'] < right['items'][0]['observation_id'],
                    'Overlapping response pages')
    else:
        require(right['part']==left['part']+1, 'Broken part ordering')
        for key in ('observation_id','agent_token','name','publication','design_digest'):
            if key in left:
                require(left[key]==right[key], 'Wrong continuation identity')
        a, b = left.get('fragment'), right.get('fragment')
        if a and not a['last']:
            require(b and (a['position'],a['field'],a['index']+1)==(b['position'],b['field'],b['index']),
                    'Noncontiguous answer fragment')
        elif b:
            require(b['index']==0, 'Invalid initial fragment')


def _document(raw, revision, kind, type_id=None, view_key=None):
    doc = decode(raw)
    _fields(doc, 'schema revision kind data')
    require(doc.keys() <= {'schema','revision','kind','data','type_id','view_key'} and
            doc['kind']==kind and doc['revision']==revision and doc['schema']==PREFIX+kind+'.v1',
            'Dashboard schema or revision mismatch')
    for field, expected in (('type_id',type_id), ('view_key',view_key)):
        if field in doc:
            _strings(doc[field])
        if expected is not None:
            require(doc.get(field)==expected, 'Wrong dashboard scope')
    try:
        _validate(kind, doc['data'])
    except (TypeError, KeyError, IndexError, RecursionError) as exc:
        raise StoreError('Invalid dashboard fields') from exc
    return doc


def _utc(value):
    try:
        date = datetime.fromisoformat(value.replace('Z','+00:00'))
        require(date.tzinfo is not None and date.utcoffset().total_seconds()==0)
        return date
    except (AttributeError,TypeError,ValueError) as exc:
        raise StoreError('Invalid UTC timestamp') from exc


def _pointer(path):
    ptr = read_small(path)
    _fields(ptr, 'schema revision generation published_at manifest')
    _sha(ptr['revision'])
    _count(ptr['generation'])
    require(ptr['schema']==PREFIX+'pointer.v1')
    _utc(ptr['published_at'])
    key = ptr.get('query_key')
    if key is not None:
        _sha(key)
        require(path.parent.name==key and path.parent.parent.name==ptr['revision'])
    _ref(ptr['manifest'], None if key else 'manifest')
    prefix = ('queries/'+ptr['revision']+'/'+key+'/' if key else 'revisions/'+ptr['revision']+'/')
    require(ptr['manifest']['path'].startswith(prefix),'Pointer revision mismatch')
    return ptr


def _cached(path, revision, ref):
    global _cache_bytes
    try:
        stat = path.stat()
    except OSError as exc:
        raise StoreError('Dashboard file unavailable') from exc
    require(stat.st_size==ref['bytes'], 'File length mismatch')
    key = (str(path), revision, ref['sha256'], stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    raw = _read(path, ref['bytes'])
    require(len(raw)==ref['bytes'] and digest(raw)==ref['sha256'], 'Checksum mismatch')
    with _cache_lock:
        if key not in _cache:
            _cache[key] = raw
            _cache_bytes += len(raw)
            while _cache_bytes > CACHE_LIMIT:
                _cache_bytes -= len(_cache.popitem(last=False)[1])
    return raw


def _query_dir(root, revision, key):
    _sha(revision,key)
    return root/'queries'/revision/key


class Reader:
    """A render binds to a single immutable revision, even when current changes."""
    def __init__(self, root, revision=None):
        self.root = Path(root).resolve()
        if revision is not None:
            _sha(revision)
        self.revision = revision
        self.bytes_read = 0
        self.paths = []
        self._scope = OrderedDict()

    def pointer(self):
        path = _safe(self.root,'current.json')
        ptr = _pointer(path)
        require(self.revision in (None,ptr['revision']), 'Dashboard revision superseded')
        self.revision = ptr['revision']
        self.bytes_read += len(encode(ptr))
        self.paths.append(str(path))
        return ptr

    def manifest(self):
        return self.read(self.pointer()['manifest'], 'manifest')

    def read(self, ref, kind=None, *, type_id=None, view_key=None):
        _ref(ref,kind)
        if self.revision is None:
            self.pointer()
        name = ref['path']
        path = _safe(self.root,name)
        if name.startswith('queries/'):
            parts = name.split('/')
            require(len(parts)>=5 and parts[1]==self.revision, 'Wrong query scope')
            directory = _query_dir(self.root,self.revision,parts[2])
            with lock(self.root/'jobs'/('pin-'+parts[2]),shared=True):
                raw = _cached(path,self.revision,ref)
                try:
                    os.utime(directory,None)
                except OSError:
                    pass
        else:
            require(name.startswith('revisions/'+self.revision+'/'), 'Wrong revision path')
            raw = _cached(path,self.revision,ref)
        self.paths.append(str(path))
        self.bytes_read += len(raw)
        doc = _document(raw,self.revision,ref['kind'],type_id,view_key)
        data = doc['data']
        if data.get('next'):
            self._scope[data['next']['path']] = (doc.get('type_id'),doc.get('view_key'))
            if len(self._scope)>256:
                self._scope.popitem(last=False)
        return data

    def next(self, page):
        if page['next'] is None:
            return None
        ref = page['next']
        scope = self._scope.get(ref['path'],(None,None))
        result = self.read(ref,ref['kind'],type_id=scope[0],view_key=scope[1])
        _continuation(page,result)
        return result


def _envelope(kind, revision, data, type_id, view_key):
    result = dict(schema=PREFIX+kind+'.v1',revision=revision,kind=kind,data=data)
    if type_id is not None:
        result['type_id'] = type_id
    if view_key is not None:
        result['view_key'] = view_key
    return result


class Writer:
    """Stage files under a unique attempt. Readers never follow staging paths."""
    def __init__(self, root, revision, attempt_id=None, query_key=None):
        self.root = Path(root).resolve()
        _sha(revision)
        self.revision, self.query_key = revision, query_key
        self.attempt_id = attempt_id or uuid.uuid4().hex
        require(TOKEN.fullmatch(self.attempt_id))
        self.stage = self.root/'staging'/self.attempt_id
        require(self.stage.resolve()==self.stage, 'Unsafe staging directory')
        self.stage.mkdir(parents=True,exist_ok=False)
        self.container = (_query_dir(self.root,revision,query_key) if query_key else self.root/'revisions'/revision)
        self.destination = self.container/self.attempt_id
        require(self.destination.resolve()==self.destination,'Unsafe publication directory')
        self.prefix = self.destination.relative_to(self.root).as_posix()+'/'
        self._files = {}
        self.size = 0

    def write(self, kind, data, *, type_id=None, view_key=None, path=None):
        require(kind in CAPS, 'Unsupported dashboard kind')
        raw = encode(_envelope(kind,self.revision,data,type_id,view_key))
        require(len(raw)<=CAPS[kind], kind+' exceeds dashboard byte budget')
        _document(raw,self.revision,kind)
        sha = digest(raw)
        path = path or ('manifest.json' if kind=='manifest' else f'{kind}/{sha[:32]}.json')
        target = _safe(self.stage,path)
        ref = _ref(dict(kind=kind,path=self.prefix+path,bytes=len(raw),sha256=sha))
        existing = self._files.get(ref['path'])
        if existing:
            require(existing==ref,'Attempted immutable overwrite')
            return ref.copy()
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        self.size += len(raw)
        self._files[ref['path']] = ref.copy()
        return ref

    def pages(self, collection, items, *, type_id=None, view_key=None, **extra):
        """Build backwards so a page binds the exact bytes of its successor."""
        if not hasattr(items,'__getitem__'):
            items = list(items)
        total = end = len(items)
        ref = None
        while end or ref is None:
            start = max(0,((end-1)//25)*25)
            while True:
                data = dict(extra,collection=collection,total=total,offset=start,items=list(items[start:end]),next=ref)
                if len(encode(_envelope('page',self.revision,data,type_id,view_key)))<=CAPS['page']:
                    break
                require(end-start>1,'Single page row exceeds byte budget')
                start += max(1,(end-start)//2)
            ref = self.write('page',data,type_id=type_id,view_key=view_key)
            end = start
        return ref

    def answer(self, data, *, type_id=None, view_key=None):
        fields = dict(data,part=0,next=None)
        fields.setdefault('story',None)
        fields.setdefault('answer',None)
        if len(encode(_envelope('answer',self.revision,fields,type_id,view_key)))<=CAPS['answer']:
            return self.write('answer',fields,type_id=type_id,view_key=view_key)
        # Every escaped Unicode scalar occupies at most six UTF-8 bytes.
        base = dict(fields,steps=[],story=None,answer=None)
        def parts():
            for step in fields['steps']:
                for field in ('text','contribution'):
                    text = step.get(field) or ''
                    if not text and field=='contribution':
                        continue
                    for pos in range(0,max(1,len(text)),8000):
                        piece = dict(step,text='',contribution='')
                        piece[field] = text[pos:pos+8000]
                        yield dict(base,steps=[piece],fragment=dict(field=field,position=step['position'],
                                   index=pos//8000,last=pos+8000>=len(text)))
            for field in ('story','answer'):
                text = fields[field]
                if text is not None:
                    for pos in range(0,max(1,len(text)),8000):
                        yield dict(base,**{field:text[pos:pos+8000]},fragment=dict(field=field,position=None,
                                   index=pos//8000,last=pos+8000>=len(text)))
        ref = None
        for index,part in reversed(list(enumerate(parts()))):
            ref = self.write('answer',dict(part,part=index,next=ref),type_id=type_id,view_key=view_key)
        require(ref is not None)
        return ref

    def _load(self, ref):
        require(self._files.get(ref['path'])==ref,'Unbound child reference')
        raw = _read(_safe(self.stage,ref['path'][len(self.prefix):]),ref['bytes'])
        require(len(raw)==ref['bytes'] and digest(raw)==ref['sha256'],'Staged checksum mismatch')
        return _document(raw,self.revision,ref['kind'])

    def verify(self, ref, *, root_kind='manifest'):
        _ref(ref,None if self.query_key else root_kind)
        self._load(ref)
        for item in self._files.values():
            doc = self._load(item)
            data = doc['data']
            for child in _refs(data):
                require(self._files.get(child['path'])==child, 'Missing or stale dashboard reference')
            if item['kind'] in ('page','answer','export') and data['next']:
                child = self._load(data['next'])
                require(all(doc.get(k)==child.get(k) for k in ('type_id','view_key')),'Wrong continuation scope')
                _continuation(data,child['data'])
        for directory,_,_ in os.walk(self.stage,topdown=False):
            _sync(directory)

    def commit(self, ref, generation=1, *, fence=None):
        self.verify(ref)
        with lock(self.root/'jobs'/'.publish'):
            if fence:
                fence()
            self.container.mkdir(parents=True,exist_ok=True)
            pointer = (self.container if self.query_key else self.root)/'current.json'
            if pointer.exists():
                try:
                    current = _pointer(pointer)
                except StoreError:
                    # A fenced rebuild is the recovery path for a corrupt pointer.
                    if not fence:
                        raise
                else:
                    require(current['generation'] < generation,'Superseded generation')
            if self.query_key:
                require(_pointer(self.root/'current.json')['revision']==self.revision,'Superseded revision')
                self._evict()
            require(not self.destination.exists(), 'Immutable revision already exists')
            os.replace(self.stage,self.destination)
            _sync(self.container)
            ptr = dict(schema=PREFIX+'pointer.v1',revision=self.revision,generation=generation,
                       published_at=now(),manifest=ref,attempt_id=self.attempt_id)
            if self.query_key:
                ptr['query_key'] = self.query_key
            write_small(pointer,ptr)
            return ptr

    def _evict(self):
        require(self.size <= QUERY_LIMIT, 'Query exceeds the derived storage budget')
        directories = [p for p in self.container.parent.iterdir() if p.is_dir() and not p.is_symlink()]
        sizes = {d:sum(p.stat().st_size for p in d.rglob('*') if p.is_file()) for d in directories}
        used = sum(sizes.values()) + self.size + SMALL
        for directory in sorted(directories,key=lambda d:d.stat().st_mtime_ns):
            if used<=QUERY_LIMIT:
                break
            if directory==self.container:
                continue
            try:
                with lock(self.root/'jobs'/('pin-'+directory.name),wait=False):
                    shutil.rmtree(directory)
                    used -= sizes[directory]
            except BlockingIOError:
                continue
        require(used<=QUERY_LIMIT,'Derived results are pinned')
