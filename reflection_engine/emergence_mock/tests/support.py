from pathlib import Path
from dashboard.emergence import cube, lineage, loader

FIXTURE=Path(__file__).resolve().parents[1]/"fixtures/tiny_artifact.json"
DISPLAY=dict(time_mode="cumulative",x_mode="made",y_mode="share",colour_mode="peer",min_mentions=5,trails=False)


def view(run, cohort=None, filters=None, rules=None, **modes):
    cohort=cohort or next(iter(run.types))
    ladder=lineage.build(run,cohort)
    s=cube.scope(run,ladder,cohort,filters or {},rules or {})
    payload=cube.build(s,ladder,run.id,run.types[cohort],DISPLAY|modes,[cohort,filters,rules])
    return ladder,s,payload

