"""Worker entry points. Keep analytical imports below the scheduling boundary."""
from pathlib import Path
import gc
import re

from .routing import VERSION, binding
from .store import StoreError, digest, encode, read_small, require, write_small

SELECTION = {
    'cohorts': {'cohort_id','decision_id','outcome_key','agent_token'},
    'rules': {'action','publication','agent_type','design_digest'},
    'correlations': {'parent','step','time_mode'},
}


def validate_query(query, *, expanded=False):
    from ..emergence.origin import NAMES
    require(isinstance(query,dict) and len(encode(query))<=(1024*1024+8192 if expanded else 8192), 'Invalid query size')
    require(query.get('schema')=='reflection.dashboard.query.v1' and query.get('view') in SELECTION)
    require(not set(query).difference('schema request_id revision type_id view selection population group_by origin_overrides display'.split()))
    for field in ('revision','request_id','type_id'):
        if field=='type_id' and query['view']=='rules' and query.get(field) is None:
            continue
        require(isinstance(query.get(field),str) and query[field])
    for field, keys in [('selection',SELECTION[query['view']]), ('population',{'phase','task','contacted','agent_token'}),
                        ('group_by',{'context','themes','evidence'}),('display',{'mode','zoom','compare','export'})]:
        obj = query.get(field,{})
        require(isinstance(obj,dict) and not set(obj).difference(keys))
        if field in ('population','group_by'):
            for key, values in obj.items():
                require(isinstance(values,list))
                if key=='evidence':
                    require(all(isinstance(v,(list,tuple)) and len(v)==3 and all(x is None or isinstance(x,str) for x in v) for v in values))
                else:
                    require(all(isinstance(v,str) for v in values))
    overrides = query.get('origin_overrides',{})
    require(isinstance(overrides,dict) and all(v in NAMES for v in overrides.values()))
    require(query.get('display',{}).get('mode','source') in ('source','theme'))
    require(query.get('selection',{}).get('time_mode','cumulative') in ('cumulative','instant'))
    if 'export' in query.get('display',{}):
        export = query['display']['export']
        require(isinstance(export,dict) and set(export) <= {'kind','flag'} and export.get('kind') in ('nodes','links'))
        require(export.get('flag') is None or isinstance(export['flag'],str))
    return query


def _resolve_saved(base, key):
    from reflection_engine.Reflection_engine_main.reflection_run_store import ReflectionRunStore
    store = ReflectionRunStore(base)
    folder = base/('run_'+key)
    require(folder.resolve()==folder)
    draft = folder/(folder.name+'_draft.json')
    artifact = folder/(folder.name+'_artifact.json')
    if draft.is_file():
        record = store.load_measurement_draft(key)
        return record.measurement,record.uploaded_file_hash
    if artifact.is_file() and artifact.resolve()==artifact:
        # Legacy artifacts can predate the current draft schema. Use the same
        # canonical or historical adapter as the verified local dashboard.
        from ..emergence import loader
        saved = loader.snapshot(artifact)
        return saved, saved.metadata.get('source_json_sha256') or digest(artifact.read_bytes())
    raise StoreError('No published measurement is available for this run.')


def _missing_branch(base, branch, record):
    """A missing publication can be in progress, cancelled or terminally failed."""
    handle = record.get('handle')
    status = record.get('state')
    if handle and branch == 'rules':
        from reflection_engine.rule_distillation_system.headless_worker.api import DistillationWorker
        status = DistillationWorker(base).status(handle['job_id'])['status']
    elif handle and branch == 'thematic':
        from reflection_engine.Reflection_engine_main.headless_worker.api import ReflectionHeadlessAPI
        worker = ReflectionHeadlessAPI(base_dir=base)
        execution = handle['execution_id']
        latest = worker.latest_attempt(execution)
        attempt = latest.attempt_id if latest else handle['attempt_id']
        status = worker.read_attempt(execution, attempt, include_events=False).state.status
    reasons = {'cancelled': 'Analysis was cancelled.', 'failed': 'Analysis failed before publication.',
               'interrupted': 'Analysis was interrupted.', 'orphaned': 'The analysis worker was lost.',
               'completed': 'No verified result was published.'}
    if status in reasons:
        return 'unavailable', reasons[status], status
    return 'pending', 'Awaiting a verified publication.', 'pending'


def resolve(source):
    from ..emergence import flow, loader
    from . import index
    base, key, kind = Path(source['base']), source['key'], source['kind']
    root,current = binding(base,kind,key)
    require(current==source, 'Dashboard source changed')
    # Reuse a worker-verified private index only while all source stamps match.
    cached = root/'private'/('verified-'+source['stamp']+'.json')
    if kind=='reflection' and cached.is_file():
        info = read_small(cached)
        ref = info['measurement']
        if ref.get('measurement_sha256') and Path(ref['dataset_path']).resolve()==base/('run_'+key)/'dataset_measurement'/'measurement.sqlite3':
            path = index.prepare(base/'dashboard'/'private-index',ref)
            return info['revision'],dict(info, index=path, rules=None, source=source)
    launch = key if kind=='rules_launch' else None
    measurement = result = design = None
    branches = []
    incomplete = {}
    if launch:
        from reflection_engine.Reflection_engine_main.analysis_launch import AnalysisLaunchAPI
        api = AnalysisLaunchAPI(base)
        entry = api.read(launch)
        require(entry['request']['launch_id']==launch)
        src = entry['request']['source']
        source_sha, run = src['raw_sha256'],src['simulation_run_id']
        design = (entry['request']['analyses'].get('rules',{}).get('cohort_design') or {}).get('design_sha256')
        for branch in entry['branches']:
            try:
                value = api.result(launch,branch)
                if branch=='rules':
                    result = value
                elif branch=='thematic':
                    measurement = value
                if value is not None:
                    state, reason = 'ready', None
                else:
                    state, reason, incomplete[branch] = _missing_branch(base, branch, entry['branches'][branch])
            except (KeyError,OSError,ValueError,RuntimeError):
                state, reason = 'unavailable', 'Could not verify this branch.'
                incomplete[branch] = 'unverified'
            branches.append(dict(name=branch,state=state,reason=reason))
    else:
        measurement,source_sha = _resolve_saved(base,key)
        branches.append(dict(name='thematic',state='ready',reason=None))
    path = None
    types = {}
    measurement_sha = None
    if measurement is not None:
        if isinstance(measurement,dict) and measurement.get('schema')=='reflection_measurement_dataset.v1':
            from reflection_engine.Reflection_engine_main.dataset_measurement import open_measurement
            with open_measurement(measurement) as reader:
                meta = reader.metadata['measurement']
            measurement_sha = measurement['measurement_sha256']
            path = index.prepare(base/'dashboard'/'private-index',measurement)
        else:
            measurement = loader.snapshot(measurement)
            meta = measurement.metadata
            measurement_sha = meta.get('measurement_sha256') or source_sha
        run = meta['run_id']
        types = {t['agent_type_id']:t.get('agent_type') or t['agent_type_id'] for t in meta['agent_types']}
        if not launch:
            result = meta.get('rule_distillation_result')
            if result and (result.get('run_id')!=run or result.get('schema')!='reflection_rule_distillation_result.v1'):
                raise StoreError('Embedded rule identity mismatch')
            if result:
                branches.append(dict(name='rules',state='ready',reason=None))
    # Historical imports sometimes use short upload identifiers.
    if not re.fullmatch('[0-9a-f]{64}',str(source_sha)):
        source_sha = digest(source_sha)
    if measurement_sha and not re.fullmatch('[0-9a-f]{64}',str(measurement_sha)):
        measurement_sha = digest(measurement_sha)
    rules_sha = digest(result) if result else None
    identity = dict(source_sha256=source_sha, measurement_sha256=measurement_sha, rules_sha256=rules_sha,
                    run_id=run,launch_id=launch,builder_version=VERSION, flow_contract=flow.CONTRACT_VERSION)
    revision_inputs = dict(identity, design_digest=design, schema_major=1, saved_id=key,
                           defaults=dict(context=[], themes=[], evidence=[], population={}, origin_overrides={}))
    if incomplete:
        revision_inputs['incomplete_branches'] = incomplete
    revision = digest(revision_inputs)
    info = dict(identity=identity,revision=revision,types=list(types.items()),measurement=measurement,branches=branches)
    if path and not result and not launch:
        compact = dict(info,measurement={k:measurement[k] for k in ('schema','measurement_sha256','dataset_path','run_id')})
        if len(encode(compact))<=8192:
            write_small(cached,compact)
    return revision,dict(info,index=path,rules=result,source=source)


def _type(writer, resolved, type_id, query, rules_index):
    from .. import data
    from ..shell import filter_options
    from . import cohorts, correlations, index
    data.clear()
    gc.collect()
    saved = resolved['measurement']
    if resolved['index']:
        saved = index.snapshot(resolved['index'],saved,writer.revision,type_id,defer_text=True)
    sig = data.source_signature(saved)
    run, inputs = data.read(sig), data.inputs_for(sig)
    del saved
    dimensions,sources = filter_options(run,type_id)
    settings = query or {}
    filters = {k:v for k,v in settings.get('population',{}).items() if v}
    origins = settings.get('origin_overrides',{})
    require(all(k in dimensions and set(v)<=set(dimensions[k]) for k,v in filters.items()), 'Invalid population')
    require(set(origins)<=set(sources), 'Invalid source classification')
    if settings.get('view')=='correlations':
        return correlations.build(writer,sig,type_id,filters,origins,query)
    with index.answer_text(resolved['index'],type_id) as lookup:
        summary = cohorts.build_cohorts(sig,inputs,type_id,writer,filters,origins,query,answer_text=lookup)
    options = [dict(field=k,value=v,label=label) for k,choices in dimensions.items() for v,label in choices.items()]
    options += [dict(field='origin',value=k,count=n) for k,n in sources.items()]
    caps = data.availability(run,inputs,type_id)
    tabs = [dict(key='cohorts',enabled=True,reason=None,entry=summary['cohorts'])]
    if rules_index:
        tabs.append(dict(key='rules',enabled=True,reason=None,entry=rules_index))
    if caps['correlations'] and not query:
        try:
            corr = correlations.build(writer,sig,type_id)
            tabs.append(dict(key='correlations',enabled=bool(corr),reason=None,entry=corr))
        except (ValueError,KeyError,IndexError):
            tabs.append(dict(key='correlations',enabled=False,reason='Labels unavailable for this type.',entry=None))
    population = [o for o in run.observations.values() if o['type']==type_id]
    return writer.write('type',dict(label=run.types[type_id],agent_count=len({o['agent_token'] for o in population}),
        observation_count=len(population),tabs=tabs,defaults=summary,
        filters=writer.pages('filters',options,type_id=type_id) if options else None,
        option_count=len(options), filter_fields=list(dimensions), origin_counts=sources if len(encode(sources))<4096 else None,
        cohorts=summary['cohorts'], initial_decision=summary['initial_decision'],
        warnings=caps.get('projection_errors',{})),type_id=type_id)


def build(writer, resolved, query=None):
    from . import rules
    require(writer.revision==resolved['revision'])
    types = dict(resolved['types'])
    if query:
        validate_query(query, expanded=True)
        require(query['revision']==writer.revision)
        if query['view']!='rules':
            require(query['type_id'] in types, 'Unknown agent type')
            return _type(writer,resolved,query['type_id'],query,None)
    identity = resolved['identity']
    result = resolved['rules']
    rules_index = None
    if result and result.get('cards'):
        rules_index = rules.build(writer,result,identity['launch_id'],query)
    if query:
        require(rules_index, 'No rules publication')
        return rules_index
    entries = [dict(type_id=t,label=label,summary=_type(writer,resolved,t,None,rules_index)) for t,label in types.items()]
    count = min(len(entries), 24)
    while count and len(encode(entries[:count]))>24000:
        count -= 1
    more = writer.pages('types',entries[count:]) if len(entries)>count else None
    require(binding(Path(resolved['source']['base']),resolved['source']['kind'],resolved['source']['key'])[1]==resolved['source'],
            'Source changed during publication')
    return writer.write('manifest',dict(identity, branches=resolved['branches'],types=entries[:count],more_types=more,
                        default_type_id=next(iter(types),None),rules_index=rules_index,stamp=resolved['source']['stamp']))
