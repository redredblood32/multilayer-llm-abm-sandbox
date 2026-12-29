"""Dashboard routing uses opaque saved identities. Only workers resolve publications."""
from pathlib import Path
import re

from .store import StoreError, digest, read_small, write_small

BASE = Path(__file__).resolve().parents[3] / 'Reflection_result'
VERSION = 'dashboard-1.1'


def _id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', value):
        raise StoreError('Invalid saved dashboard identifier.')
    return value


def location(base, kind, key):
    if kind not in ('reflection', 'rules_launch'):
        raise StoreError('Unknown dashboard route.')
    base = Path(base).resolve()
    root = base / 'dashboard' / (kind + '-' + _id(key))
    if root.resolve() != root:
        raise StoreError('Unsafe publication location.')
    return root


def _stamp(path):
    try:
        stat = path.stat()
        if path.name.endswith(".sqlite3-wal") and not stat.st_size:
            return None
        return stat.st_ino, stat.st_size, stat.st_mtime_ns
    except FileNotFoundError:
        return None


def binding(base, kind, key):
    root = location(base, kind, key)
    route = root / 'binding.json'
    if route.is_symlink():
        raise StoreError('Invalid dashboard binding.')
    if route.is_file():
        lookup = read_small(route)
        if lookup.get('key') != key or lookup.get('kind') != kind:
            raise StoreError('Dashboard binding does not match the selection.')
        if kind == 'reflection' and lookup.get('launch'):
            return binding(base, 'rules_launch', lookup['launch'])
    paths = [route]
    if kind == 'reflection':
        run = Path(base)/('run_'+key)
        paths += [run / (run.name + suffix) for suffix in ('_draft.json','_artifact.json','_uploaded_content.json')]
        paths += [run/'dataset_measurement'/name for name in ('measurement.sqlite3','measurement.sqlite3-wal')]
    stamp = digest([VERSION, *[_stamp(p) for p in paths]])
    return root, dict(base=str(Path(base).resolve()), kind=kind, key=key, stamp=stamp)


def selected(state, params, base=BASE):
    linked = params.get('reflection')
    launch = params.get('rules_launch') or (None if linked else state.get('reflection_output_launch'))
    saved = state.get('_reflection_active_saved_session')
    run = (linked or state.get('reflection_output_run') or getattr(state.get('reflection_dataset_record'),'run_id',None)
           or getattr(state.get('measurement_draft'),'run_id',None) or state.get('selected_draft_run_id')
           or state.get('selected_run') or getattr(getattr(saved,'record',None),'run_id',None))
    if not launch and not run:
        return None
    root, source = binding(base, 'rules_launch' if launch else 'reflection', launch or run)
    state['reflection_output_launch'] = source['key'] if source['kind']=='rules_launch' else None
    if not launch:
        state['reflection_output_run'] = run
    if params.get(source['kind']) != source['key']:
        params.pop('reflection' if source['kind']=='rules_launch' else 'rules_launch', None)
        params[source['kind']] = source['key']
    return root, source
