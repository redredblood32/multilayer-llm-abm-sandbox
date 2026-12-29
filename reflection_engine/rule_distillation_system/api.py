"""Call with a frozen handoff mapping, a JSON path or an open indexed DatasetReader."""
from .contracts import DistillationCatalog, DistillationResult
from .settings import Study


def build_rule_distillation_catalog(handoff, study=None) -> DistillationCatalog:
    from .cohorts import prepare
    run_id, decisions, coverage, provenance = prepare(handoff,Study.read(study))
    return dict(schema="reflection_rule_distillation_catalog.v1",run_id=run_id,provenance=provenance,
                decisions=[d.meta for d in decisions],coverage=coverage)


def run_rule_distillation(handoff, study=None, *, repeat_evidence=None, design=None) -> DistillationResult:
    from .pipeline import run
    if design is not None:
        if study is None:
            study = design["preview"]["study"]
        if repeat_evidence is None:
            repeat_evidence = design["preview"]["repeat_evidence"]
    return run(handoff, Study.read(study), list(repeat_evidence or []), design=design)
