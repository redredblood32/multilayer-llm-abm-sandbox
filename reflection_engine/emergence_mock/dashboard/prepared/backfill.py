"""Refresh saved dashboard bindings, without launching analyses or model calls."""
from pathlib import Path
from contextlib import closing
import sqlite3
import time
from uuid import uuid4

from . import jobs
from .routing import BASE, binding, location
from .store import write_small, Reader, StoreError


def refresh(base, kind, key, *, changed=False):
    root, source = binding(base,kind,key)
    if changed:
        write_small(root/'binding.json',dict(kind=source['kind'],key=source['key'],event=uuid4().hex))
        root,source = binding(base,kind,key)
    try:
        if Reader(root).manifest()['stamp']==source['stamp']:
            return root, None
    except (StoreError, KeyError):
        pass
    return root,jobs.submit(root,source,retry=True)


def published(base, *, execution=None, job=None):
    """Best effort after terminal publication. The next dashboard visit can retry."""
    base = Path(base)
    try:
        path = base/'analysis_launch'/'launches.sqlite3'
        launch = None
        if path.is_file():
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                launch = db.execute("""SELECT id FROM launches
                   WHERE json_extract(request,'$.analyses.thematic.execution_id')=?
                      OR json_extract(request,'$.analyses.rules.job_id')=?""",(execution,job)).fetchone()
        if launch:
            if execution:
                write_small(location(base,'reflection',execution)/'binding.json',
                            dict(key=execution,kind='reflection',launch=launch[0]))
            refresh(base,'rules_launch',launch[0],changed=True)
        elif execution:
            refresh(base,'reflection',execution,changed=True)
    except Exception:
        import logging
        logging.getLogger(__name__).warning('Dashboard preparation could not be queued. Reopen the saved result to retry.')


def saved(base):
    path = base/'analysis_launch'/'launches.sqlite3'
    linked = set()
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            for launch,execution in db.execute("SELECT id,json_extract(request,'$.analyses.thematic.execution_id') FROM launches"):
                if execution:
                    linked.add(execution)
                    write_small(location(base,'reflection',execution)/'binding.json',
                                dict(kind='reflection',key=execution,launch=launch))
                yield 'rules_launch',launch
    for p in sorted(base.glob('run_*')):
        key = p.name[4:]
        if key not in linked and any((p/(p.name+s)).is_file() for s in ('_draft.json','_artifact.json')):
            yield 'reflection',key


def main(base=BASE):
    for kind,key in saved(base):
        root,s = refresh(base,kind,key)
        if s is None:
            print(key, 'current',flush=True)
            continue
        while s['state'] in jobs.ACTIVE:
            time.sleep(.5)
            s = jobs.status(root,s['job_id'])
        print(key,s['state'],s.get('bytes'),s.get('peak_rss'),s.get('error'),flush=True)


if __name__=='__main__':
    main()
