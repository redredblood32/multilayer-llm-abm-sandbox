"""A durable local dashboard queue, independent of completed analysis attempts.

Each queued attempt owns a lightweight detached supervisor. The shared OS lock
serialises projection workers across namespaces and releases on process exit.
Only the attempt currently named in the durable job may swap a pointer.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from .store import (PREFIX, SMALL, Reader, Writer, StoreError, _pointer, _query_dir,
                    _ref, _safe, _sha, _utc, _fields, _count, digest, encode, lock, now, read_small,
                    require, write_small)

ACTIVE = ('queued','running','publishing')
TERMINAL = ('ready','failed','cancelled','superseded')
MEMORY_LIMIT = 768 * 1024**2
MODULE = 'dashboard.prepared.jobs'
STATUS = PREFIX+'status.v1'
QUERY = PREFIX+'query.v1'
MODES = ('cohorts','correlations','rules')


SELECTION_LIMIT = 1024 * 1024
SET_FIELDS = ('population','group_by')


def normalize(query):
    require(isinstance(query,dict),'Invalid dashboard query')
    if len(encode(query))>SMALL:
        require(len(encode({k:v for k,v in query.items() if k not in SET_FIELDS}))<=SMALL
                and len(encode({k:query[k] for k in SET_FIELDS if k in query}))<=SELECTION_LIMIT,
                'Dashboard settings exceed the selection budget')
    require(query.keys() <= {'schema','request_id','revision','type_id','view','selection',
                            'population','group_by','origin_overrides','display'},'Unknown query field')
    require(query.get('schema')==QUERY and query.get('view') in MODES,'Unknown dashboard query')
    _sha(query.get('revision'))
    require(isinstance(query.get('type_id'),str) and query['type_id'] or
            query.get('type_id') is None and query['view']=='rules','Missing dashboard type')
    normalized = {k:v for k,v in query.items() if k!='request_id'}
    for key, allowed in [('population',{'phase','task','contacted','agent_token'}),
                         ('group_by',{'context','themes','evidence'})]:
        values = query.get(key,{})
        require(isinstance(values,dict) and values.keys()<=allowed, 'Unknown filter')
        sets = {}
        for field in sorted(allowed):
            options = values.get(field,[])
            require(isinstance(options,(list,tuple)), 'Invalid filter options')
            unique = {encode(v):v for v in options}
            sets[field] = [unique[k] for k in sorted(unique)]
        normalized[key] = sets
    for key in ('selection','origin_overrides','display'):
        value = query.get(key,{})
        require(isinstance(value,dict),'Invalid dashboard request')
        normalized[key] = value
    return normalized


def _selection_metadata(query):
    return digest({k:v for k,v in query.items() if k not in ('selection_ref','request_id')})


def query_key(query):
    if isinstance(query,dict) and 'selection_ref' in query:
        require(len(encode(query))<=SMALL and not any(k in query for k in SET_FIELDS))
        saved = query['selection_ref']
        _fields(saved,'id first query_key metadata')
        _sha(saved['id'],saved['query_key'],query.get('revision'))
        _ref(saved['first'],'page')
        require(saved['metadata']==_selection_metadata(query),'Selection scope mismatch')
        return saved['query_key']
    return digest(normalize(query))


def compact(root,query):
    """Persist unusually long option lists; keep the wire request under 8 KiB."""
    if len(encode(query))<=SMALL:
        return query
    from .builder import validate_query
    key = query_key(query)
    validate_query(query,expanded=True)
    root = Path(root).resolve()
    revision = query['revision']
    require(_pointer(root/'current.json')['revision']==revision,'Superseded selection')
    choices = {k:query[k] for k in SET_FIELDS if k in query}
    token = digest([revision,choices])
    result = {k:v for k,v in query.items() if k not in SET_FIELDS}
    # Immutable selection pages are part of the saved request. They survive
    # result eviction, allowing a retry to use the exact same option list.
    name = 'selection-'+token
    folder = root/'revisions'/revision/name
    require(folder.resolve()==folder,'Unsafe selection location')
    with lock(root/'jobs'/'.selections'):
        if folder.exists():
            first = read_small(_safe(folder,'index.json'))['first']
        else:
            rows = [[section,field,value] for section,fields in choices.items()
                    for field,values in fields.items() for value in values]
            require(0<len(rows)<=32768,'Too many selected options')
            # Keep explicit empty fields and the ordering of evidence paths.
            keys = {section:list(fields) for section,fields in choices.items()}
            stage = root/'staging'/name
            require(stage.resolve()==stage)
            if stage.exists():
                shutil.rmtree(stage)
            writer = Writer(root,revision,name)
            try:
                first = writer.pages('selection',rows,view_key=token,keys=keys)
                writer.verify(first,root_kind='page')
                write_small(writer.stage/'index.json',dict(first=first))
                folder.parent.mkdir(exist_ok=True,parents=True)
                os.replace(writer.stage,folder)
            finally:
                if writer.stage.exists():
                    shutil.rmtree(writer.stage)
    result['selection_ref'] = dict(id=token,first=first,query_key=key,metadata=_selection_metadata(result))
    require(len(encode(result))<=SMALL,'Non-selection settings exceed request budget')
    return result


def expand(root,query):
    """Resolve checksummed option pages within the request's pinned revision."""
    if 'selection_ref' not in query:
        return query
    expected = query_key(query)
    saved = query['selection_ref']
    token,revision = saved['id'],query['revision']
    reader = Reader(root,revision)
    ref = saved['first']
    require(ref['path'].startswith('revisions/'+revision+'/selection-'+token+'/'))
    page = reader.read(ref,'page',view_key=token)
    require(page['collection']=='selection' and page['offset']==0 and 0<page['total']<=32768)
    keys = page.get('keys')
    require(isinstance(keys,dict) and keys.keys()<=set(SET_FIELDS))
    choices = {section:{field:[] for field in fields} for section,fields in keys.items()}
    while page:
        require(page.get('keys')==keys and reader.bytes_read<=4*SELECTION_LIMIT,'Invalid selection page')
        for item in page['items']:
            require(isinstance(item,list) and len(item)==3)
            section,field,value = item
            require(section in choices and field in choices[section])
            choices[section][field].append(value)
        page = reader.next(page)
    require(digest([revision,choices])==token,'Selection digest mismatch')
    result = {k:v for k,v in query.items() if k!='selection_ref'} | choices
    require(query_key(result)==expected,'Selection request mismatch')
    return result


def _job(root, job_id):
    _sha(job_id)
    return root/'jobs'/job_id


def _read(root, job_id):
    s = read_small(_job(root,job_id)/'status.json')
    _fields(s,'schema job_id attempt_id revision generation query_key state phase updated_at result error')
    _count(s['generation'])
    _utc(s['updated_at'])
    require(isinstance(s['attempt_id'],str) and len(s['attempt_id'])==32
            and all(c in '0123456789abcdef' for c in s['attempt_id']))
    _sha(*(s[k] for k in ('query_key','revision') if s[k] is not None))
    require(s.get('schema')==STATUS and s.get('job_id')==job_id and s.get('state') in ACTIVE+TERMINAL,
            'Invalid dashboard status')
    require(s.get('result') is None if s['state']!='ready' else isinstance(s.get('result'),dict))
    if s['state']=='ready':
        _sha(s['revision'])
        _ref(s['result'],None if s['query_key'] else 'manifest')
    if s['error'] is not None:
        _fields(s['error'],'code message retryable')
        require(type(s['error']['retryable']) is bool)
    return s


def _save(root, prior, **changes):
    s = dict(prior,**changes)
    s['updated_at'] = now()
    if s['state'] != 'ready':
        s['result'] = None
    write_small(_job(root,s['job_id'])/'status.json',s)
    return s


def _end(root, state, code, message, *, terminal='failed', retryable=True):
    return _save(root,state,state=terminal,phase=terminal,error=dict(code=code,message=message,retryable=retryable))


def _current(root,s):
    if s['query_key']:
        return _pointer(root/'current.json')['revision']==s['revision']
    target = read_small(root/'jobs'/'expected.json')
    return target['generation']==s['generation'] and target['attempt_id']==s['attempt_id']


def _check(root, job_id, attempt):
    s = _read(root,job_id)
    require(s['attempt_id']==attempt and s['state'] in ACTIVE and _current(root,s),
            'Dashboard attempt was superseded')
    return s


def _published(root,s):
    directory = _query_dir(root,s['revision'],s['query_key']) if s['query_key'] else root
    try:
        ptr = _pointer(directory/'current.json')
        if (ptr.get('attempt_id')==s['attempt_id'] and ptr['generation']==s['generation']
                and ptr['revision']==s['revision'] and ptr.get('query_key')==s['query_key']
                and _safe(root,ptr['manifest']['path']).is_file()):
            return ptr['manifest']
    except StoreError:
        pass
    return None


def _reconcile(root,s):
    if s['state'] not in ACTIVE+('ready',):
        return s
    if not _current(root,s):
        return _end(root,s,'stale_revision','A newer dashboard was requested.',terminal='superseded')
    if s['state'] in ('ready','publishing'):
        ref = _published(root,s)
        if ref:
            if s['state']=='ready' and ref==s['result']:
                return s
            # The worker may have died just after swapping the pointer.
            try:
                Reader(root,s['revision']).read(ref)
                return _save(root,s,state='ready',phase='ready',result=ref,error=None)
            except StoreError:
                pass
        if s['state']=='ready':
            return _end(root,s,'unavailable','The prepared view needs to be rebuilt.')
    # The supervisor holds this lock from startup through child reconciliation.
    age = (datetime.now(timezone.utc)-_utc(s['updated_at'])).total_seconds()
    if age > 8:
        try:
            with lock(_job(root,s['job_id'])/s['attempt_id'],wait=False):
                return _end(root,s,'interrupted','Dashboard preparation was interrupted.')
        except BlockingIOError:
            pass
    return s


def status(root, job_id):
    root = Path(root).resolve()
    with lock(root/'jobs'/'.publish'):
        return _reconcile(root,_read(root,job_id))


def cancel(root, job_id):
    root = Path(root).resolve()
    with lock(root/'jobs'/'.publish'):
        s = _reconcile(root,_read(root,job_id))
        if s['state'] in ('queued','running'):
            return _end(root,s,'cancelled','Dashboard request cancelled.',terminal='cancelled')
        return s


def _spawn(root, job_id, attempt, role):
    base = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(base),str(base.parent),str(base.parent.parent),env.get('PYTHONPATH','')])
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return subprocess.Popen([sys.executable,'-m',MODULE,role,str(root),job_id,attempt],
        cwd=base,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        close_fds=True,start_new_session=os.name!='nt',
        creationflags=(getattr(subprocess,'DETACHED_PROCESS',0) if os.name=='nt' else 0))


def _validate_context(root,query,context_ref):
    """Validate client IDs against the published index before allocating a job."""
    reader = Reader(root,query['revision'])
    manifest = reader.manifest()
    type_id = query.get('type_id')
    def types():
        yield from manifest['types']
        page = reader.read(manifest['more_types'],'page') if manifest['more_types'] else None
        while page:
            require(page['collection']=='types')
            yield from page['items']
            page = reader.next(page)
    entry = next((t for t in types() if t['type_id']==type_id),None)
    require(entry is not None or (type_id is None and query['view']=='rules'), 'Unknown dashboard type')
    selection = query.get('selection',{})
    if query['view']=='rules':
        require(manifest['rules_index'], 'No published decision rules')
        rules = reader.read(manifest['rules_index'],'rules_index')
        if selection:
            require(selection.get('action')=='export' and selection.get('publication')==rules['publication']
                    and selection.get('design_digest')==rules['design_digest'], 'Wrong rules publication')
            family = selection.get('agent_type')
            require(family is None or (not rules['confirmed'] and family in rules.get('credited',{})),
                    'Unknown rule family')
        return
    if query['view']!='cohorts' or not selection:
        return
    ref = entry['summary']
    if context_ref is not None and context_ref!=ref:
        _ref(context_ref,'type')
        parts = context_ref['path'].split('/')
        require(len(parts)>=5 and parts[:2]==['queries',reader.revision], 'Invalid applied cohort scope')
        key = parts[2]
        ptr = _pointer(_query_dir(root,reader.revision,key)/'current.json')
        require(ptr.get('query_key')==key and ptr['manifest']==context_ref, 'Uncommitted cohort scope')
        applied = expand(root,read_small(_job(root,digest(['query',key]))/'query.json'))
        require(query_key(applied)==key and applied['view']=='cohorts', 'Wrong applied dashboard view')
        before,after = normalize(applied),normalize(query)
        require(all(before[k]==after[k] for k in ('type_id','population','group_by','origin_overrides')),
                'Applied cohort settings have changed')
        ref = context_ref
    summary = reader.read(ref,'type',type_id=type_id)['defaults']
    from .cohorts import validate_selection
    require(all(v is None or isinstance(v,str) and v for v in selection.values()),'Invalid selection identifier')
    require(not selection.get('outcome_key') or selection.get('decision_id'), 'Outcome needs a decision')
    try:
        validate_selection(reader, summary, selection)
        compare = query.get('display',{}).get('compare',[])
        require(isinstance(compare,list) and all(isinstance(d,str) for d in compare))
        for did in compare:
            validate_selection(reader,summary,dict(selection,decision_id=did,outcome_key=None))
    except ValueError as exc:
        raise StoreError('Selection does not belong to this cohort') from exc


def submit(root, source, revision=None, query=None, *, retry=False, context_ref=None):
    """Join pending work or create a fenced attempt. Source is a trusted resolver handle."""
    root = Path(root).resolve()
    require(isinstance(source,dict) and len(encode(source))<=SMALL,'Invalid dashboard handle')
    key = None
    if query is not None:
        query = compact(root,query)
        key = query_key(query)
        revision = revision or query['revision']
        require(revision==query['revision'],'Wrong query revision')
        from .builder import validate_query
        expanded = expand(root,query)
        validate_query(expanded,expanded='selection_ref' in query)
        _validate_context(root,expanded,context_ref)
    if revision is not None:
        _sha(revision)
    job_id = digest(['query',key] if key else ['build',source.get('stamp') or source,revision])
    folder = _job(root,job_id)
    with lock(root/'jobs'/'.publish'):
        if key:
            require(_pointer(root/'current.json')['revision']==revision, 'Superseded dashboard query')
        if (folder/'status.json').exists():
            old = _reconcile(root,_read(root,job_id))
            if old['state'] in ACTIVE or (not retry and old['state']!='superseded'
                                          and (old.get('error') or {}).get('code')!='unavailable'):
                return old
        attempt = uuid4().hex
        counter = root/'jobs'/'generation.json'
        generation = (read_small(counter)['generation'] if counter.exists() else 0)+1
        if (root/'current.json').exists():
            try:
                generation = max(generation,_pointer(root/'current.json')['generation']+1)
            except StoreError:
                if key:
                    raise
        write_small(counter,dict(generation=generation))
        write_small(folder/'source.json',source)
        if key:
            write_small(folder/'query.json',query)
        else:
            write_small(root/'jobs'/'expected.json',dict(generation=generation,attempt_id=attempt))
        s = _save(root,dict(schema=STATUS,job_id=job_id,attempt_id=attempt,revision=revision,
                            query_key=key,generation=generation,state='queued',phase='queued',
                            queued_at=now(),result=None,error=None))
        try:
            _spawn(root,job_id,attempt,'supervise')
        except OSError:
            return _end(root,s,'launch','Could not start dashboard preparation.')
        return s


def _failure(root,job_id,attempt,code,message):
    with lock(root/'jobs'/'.publish'):
        s = _read(root,job_id)
        if s['attempt_id']==attempt and s['state'] in ACTIVE:
            if _published(root,s):
                return _reconcile(root,s)
            if not _current(root,s):
                return _end(root,s,'stale_revision','A newer dashboard was requested.',terminal='superseded')
            return _end(root,s,code,message)


def _run(root,job_id,attempt):
    from . import builder
    folder = _job(root,job_id)
    with lock(root/'jobs'/'.publish'):
        state = _check(root,job_id,attempt)
        source = read_small(folder/'source.json')
        query = read_small(folder/'query.json') if state['query_key'] else None
        if query is not None:
            require(query_key(query)==state['query_key'])
        _save(root,state,state='running',phase='validating',started_at=now())
    if query is not None:
        query = expand(root,query)
    revision, resolved = builder.resolve(source)
    _sha(revision)
    with lock(root/'jobs'/'.publish'):
        state = _check(root,job_id,attempt)
        if state['revision'] not in (None,revision):
            _end(root,state,'changed','The source changed. Refresh the dashboard.',terminal='superseded')
            return
        _save(root,state,revision=revision,phase='preparing')
    writer = Writer(root,revision,attempt,state['query_key'])
    ref = builder.build(writer,resolved,query)
    with lock(root/'jobs'/'.publish'):
        state = _check(root,job_id,attempt)
        _save(root,state,state='publishing',phase='checking',bytes=writer.size)
    writer.commit(ref,state['generation'],fence=lambda:_check(root,job_id,attempt))
    with lock(root/'jobs'/'.publish'):
        state = _read(root,job_id)
        if state['attempt_id']==attempt and state['state']=='publishing' and _current(root,state):
            _save(root,state,state='ready',phase='ready',result=ref)


def _supervise(root,job_id,attempt):
    import psutil
    folder = _job(root,job_id)
    with lock(folder/attempt,wait=False), lock(root.parent/'.dashboard-worker'):
        with lock(root/'jobs'/'.publish'):
            _check(root,job_id,attempt)
        child = _spawn(root,job_id,attempt,'worker')
        peak = 0
        reason = None
        try:
            process = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    # Sandboxed hosts may allow monitoring our own child
                    # while denying the system-wide PID listing used by psutil.
                    try:
                        tree = [process,*process.children(recursive=True)]
                    except (PermissionError,psutil.AccessDenied):
                        tree = [process]
                    rss = sum(p.memory_info().rss for p in tree if p.is_running())
                    peak = max(peak,rss)
                    state = _read(root,job_id)
                    if rss > MEMORY_LIMIT:
                        reason = ('memory_limit','Dashboard preparation exceeded the worker memory limit.')
                    elif state['attempt_id']!=attempt or state['state'] in ('cancelled','superseded'):
                        reason = ('interrupted','Dashboard preparation was interrupted.')
                    if reason:
                        for p in reversed(tree):
                            try:
                                p.kill()
                            except psutil.NoSuchProcess:
                                pass
                        break
                except psutil.NoSuchProcess:
                    pass
                time.sleep(.1)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            shutil.rmtree(root/'staging'/attempt,ignore_errors=True)
        _failure(root,job_id,attempt,*(reason or ('interrupted','Dashboard preparation stopped unexpectedly.')))
        with lock(root/'jobs'/'.publish'):
            state = _read(root,job_id)
            if state['attempt_id']==attempt:
                _save(root,state,peak_rss=peak)


if __name__=='__main__':
    role,root,job_id,attempt = sys.argv[1:]
    root = Path(root).resolve()
    _sha(job_id)
    require(len(attempt)==32 and all(c in '0123456789abcdef' for c in attempt))
    try:
        if role=='supervise':
            _supervise(root,job_id,attempt)
        elif role=='worker':
            # An orphaned child must not overlap its successor, even if its
            # supervisor was terminated before the OS released the queue lock.
            with lock(root.parent/'.dashboard-projection'):
                _run(root,job_id,attempt)
    except Exception as exc:
        _failure(root,job_id,attempt,'build_failed','Dashboard preparation failed. Retry this view.')
        raise
