"""Answer-level label co-occurrence view."""
from ..emergence import correlations
from ..components.correlation_component import correlations as correlation_view


def render(run, scope, ladder, payload, key, step, parent, display, cohort):
    model = correlations.build(scope, ladder, parent, step, display["time_mode"] == "cumulative")
    if len(model["labels"]) < 2:
        return
    correlation_view(model, plane_selection=key, times=payload["time"]["labels"], step=step,
                     cumulative=display["time_mode"] == "cumulative",
                     level=ladder.nodes[parent]["label"] if parent else "All topics",
                     payload_id=payload["payload_id"], context=[run.id, cohort, parent])
