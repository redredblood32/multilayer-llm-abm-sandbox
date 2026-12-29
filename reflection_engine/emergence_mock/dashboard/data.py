"""Revision-guarded reads and byte-bounded analytical projections."""
from collections import OrderedDict
import json
import pickle
from threading import RLock
from .emergence import loader, lineage, cube, cohorts, flow, cohort_builder

# Shared by sessions/models; bounds serialized bytes, not process RSS.
CACHE_BYTES = 128 * 1024 * 1024
CACHE_ENTRIES = 24
CACHE_VERSION = 'dashboard-readiness-v3'
_CACHE = OrderedDict()
_CACHE_SIZE = 0
_CACHE_LOCK = RLock()


def clear():
    global _CACHE_SIZE
    with _CACHE_LOCK:
        _CACHE.clear()
        _CACHE_SIZE = 0


def _cached(kind, signature, args, build):
    global _CACHE_SIZE
    loader.guard(signature)  # deliberately outside the cache, including WAL
    key = json.dumps([CACHE_VERSION, kind, signature, args], sort_keys=True, ensure_ascii=False,
                     separators=(',', ':'), allow_nan=False)
    with _CACHE_LOCK:
        if key in _CACHE:
            value, size = _CACHE.pop(key)
            _CACHE[key] = (value, size)
            return value
    value = build()
    loader.guard(signature)
    size = len(pickle.dumps(value, protocol=5))
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key][0]
        if size <= CACHE_BYTES:
            while _CACHE and (_CACHE_SIZE + size > CACHE_BYTES or len(_CACHE) >= CACHE_ENTRIES):
                _, (_, removed) = _CACHE.popitem(last=False)
                _CACHE_SIZE -= removed
            _CACHE[key] = (value, size)
            _CACHE_SIZE += size
    return value


def source_signature(source):
    """Bind a host reference or frozen memory measurement without reopening it.

    A host-selected report projection already has one type and its own digest.
    The parent digest remains provenance, never the scoped revision identity.
    """
    from collections.abc import Mapping
    if not isinstance(source, (Mapping, loader.Snapshot)):
        return loader.stamp(source)
    saved = loader.snapshot(source)
    _cached('measurement', saved.revision, (),
            lambda: _project(saved))
    return saved.revision


def _project(saved):
    run = loader.from_snapshot(saved)
    result = saved.metadata.get("rule_distillation_result")
    if not (isinstance(result, dict) and result.get("schema") == "reflection_rule_distillation_result.v1"
            and result.get("run_id") == run.id and result.get("cards")):
        result = None
    return run, cohorts.from_snapshot(saved), result


def rules_for(signature):
    """Stored UI preview bound to the same verified measurement revision."""
    return _bundle(signature)[2]


def _bundle(signature):
    def build():
        if signature[0] == "memory":
            raise loader.DataError("The in-memory measurement was evicted. Render again from its host reference.")
        saved = loader.snapshot(signature[0], expected_revision=signature)
        return _project(saved)
    return _cached('measurement', signature, (), build)


def read(signature):
    return _bundle(signature)[0]


def inputs_for(signature):
    return _bundle(signature)[1]


def ladder_for(signature, cohort):
    return _cached('ladder', signature, (cohort,), lambda: _optional_ladder(read(signature), cohort))


def _optional_ladder(run, cohort):
    """Hierarchy structure may fail without invalidating sound answer identity."""
    try:
        return lineage.build(run, cohort)
    except (loader.DataError, KeyError, TypeError, ValueError, SyntaxError, IndexError, OverflowError) as exc:
        result = lineage.Ladder({}, {}, True)
        result.projection_error = f'Recorded topic hierarchy is unavailable: {exc}'
        return result


def scoped(signature, cohort, filters, rules):
    return _cached('scope', signature, (cohort, filters, rules),
                   lambda: cube.scope(read(signature), ladder_for(signature, cohort), cohort, filters, rules))


def chart(signature, cohort, filters, rules, display):
    def build():
        run = read(signature)
        p = cube.build(scoped(signature, cohort, filters, rules), ladder_for(signature, cohort), run.id,
                       run.types[cohort], display, [signature, cohort, filters, rules])
        return p, cube.packed(p)
    return _cached('chart', signature, (cohort, filters, rules, display), build)


def timeline_for(signature, cohort, filters, rules, display):
    def build():
        run = read(signature)
        return cube.timeline(scoped(signature, cohort, filters, rules), run.id, run.types[cohort],
                             display, [signature, cohort, filters, rules])
    return _cached('timeline', signature, (cohort, filters, rules, display), build)


def evidence_index_for(signature, cohort_type, rules):
    def build():
        inputs = inputs_for(signature)
        ids = [i for i, answer in inputs.answers.items() if answer['type'] == cohort_type]
        return cohort_builder.evidence_index(inputs, ids, rules)
    return _cached('evidence-index', signature, (cohort_type, rules), build)


def availability(run, inputs, cohort):
    rows = [r for r in run.mentions if r['type'] == cohort]
    observations = [o for o in run.observations.values() if o['type'] == cohort]
    origins = any(r['source'] for r in rows)
    coverage = bool(observations) and all(o.get('agent_token') for o in observations)
    status_n = sum(o.get('semantic_status') is not None for o in observations)
    ladder = _optional_ladder(run, cohort)
    errors = dict(inputs.projection_errors)
    if getattr(ladder, 'projection_error', None):
        errors['hierarchy'] = ladder.projection_error
    return dict(plane=bool(rows) and origins and coverage and 'hierarchy' not in errors,
        correlations=len({r['topic'] for r in rows}) >= 2 and 'hierarchy' not in errors,
        origins=origins, coverage=coverage, semantic_status_available=status_n,
        semantic_status_total=len(observations),
        semantic_status_complete=status_n == len(observations) and bool(observations),
        projection_errors=errors,
        feeling=any(r['direction'] is not None and r['direction'] != '' for r in rows),
        timeline=len({o['step'] for o in observations}) > 1)


def flow_for(signature, cohort_type, ids, rules, groups=None):
    return _cached('flow', signature, (flow.CONTRACT_VERSION, cohort_type, ids, rules, groups),
                   lambda: flow.build(inputs_for(signature), ids, rules=rules, groups=groups,
                                      context=[signature, cohort_type]))


def comparison_for(signature, cohort_type, decisions, rules):
    return _cached('comparison', signature, (flow.CONTRACT_VERSION, cohort_type, decisions, rules),
                   lambda: flow.compare(inputs_for(signature), decisions, rules=rules,
                                        context=[signature, cohort_type]))
