"""Public job handles and immutable distillation request identities."""
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys
from typing import Literal

from ..contracts import digest
from ..settings import METHOD_VERSION, Study

# Bump when analysis or unadjusted checkpoint semantics change.
ANALYSIS_VERSION = METHOD_VERSION + "/worker.1"
TERMINAL = {"completed", "failed", "interrupted", "cancelled"}


@dataclass(frozen=True)
class JobHandle:
    job_id: str
    attempt_id: str
    status: str
    disposition: Literal["started", "existing", "busy", "cancelling", "launch_failed"]
    error: str | None = None


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# These reviewed revisions preserve the pre-design numerical path. Only that
# path may reuse its previous fingerprints. All other source files, dependency
# versions and the interpreter still participate in the original build hash.
_FIXED_CONTROL_PREDECESSORS = {
    "rule_distillation_system/api.py": 'a43c9db7c4a165b0aecf0858850e9ce14d32292d97af0be3b229ad2d519a6a7c',
    "rule_distillation_system/cohorts.py": 'cc52a2ed2308eb3ba916f220531d3483577be5cfd55eecfe165bb607cb4a4eeb',
    "rule_distillation_system/pipeline.py": '7731e4801643d102345f1fc766692b1bb7a4365568d1dccfdd441a22e67aab1b',
    "rule_distillation_system/handoff/observations.py": '1ed3929f6d549e0375f6c9ee5c2603896668ae77b598e1114590757812aea467',
    "rule_distillation_system/cohort_design.py": None,
}


# Reviewed v2 changes retain the v1 numerical path when verifying old jobs.
_V1_PREDECESSORS = {
    "rule_distillation_system/cohort_design.py": "fad93b1b19dd5fe493b8ce36aa36a56528810616b3a3dcc6171e802e9075ae76",
    "rule_distillation_system/cohorts.py": "42611d885902f122d0d5c409bd6e9f7ce35ea6de766bb4b96e9bee4d8dae39c1",
    "rule_distillation_system/contracts.py": "06ef62ae16d309f5e2e0e7d052af95dff1fa065280b528f069525c8241589c06",
    "rule_distillation_system/handoff/observations.py": "4c31a3d79eddf16bc82a3defffe4b54da152e6f82746314ea58f688871769e6e",
    "rule_distillation_system/inference/permutations.py": "3508aab25ac4d77a82ce6ed960b7ab8cffae84047ef1e628c004da6344409555",
    "rule_distillation_system/interpretation/activation.py": "8503a50e3c1d205f79e4b6e7e2186c84131caf6a8a60f40bd45f356541801857",
    "rule_distillation_system/interpretation/agreement.py": "fd3357447d395dbf05278b48d93e2d0ce0b4b2fb8b557a4dc5909b2ff7b20b0e",
    "rule_distillation_system/pipeline.py": "c2588cea6e8b3f1a0af90219b23324bae1decf18fa7ec5122d37366b304cae2a",
    "rule_distillation_system/results/projection.py": "a490921b11b846849d7a703b94439eb43742cbc67aa24f49403d92da71e36c7a",
}


def analysis_build(*, fixed_controls=False, design=None):
    """Hash the numerical implementation, including the shared Reflection readers."""
    package = Path(__file__).resolve().parents[1]
    sources = list(package.glob("*.py"))
    for directory in ("features", "handoff", "inference", "interpretation", "models", "results"):
        sources.extend((package / directory).rglob("*.py"))
    shared = package.parent / "Reflection_engine_main"
    sources.extend(shared / name for name in
                   ("comparability_ingestion.py", "comparability_cohorts.py", "imported_dataset.py"))
    manifest = {str(path.relative_to(package.parent)): file_sha(path) for path in sources}
    if fixed_controls or (design and design.get("schema") == "rule_cohort_design.v1"):
        revised = {k: manifest.get(k) for k in _V1_PREDECESSORS}
        if digest(revised) == "a8b787c4199fdcd34265bc5627926368f45aa0ce24e6ddc6cc610bf8bb068227":
            manifest.update(_V1_PREDECESSORS)
    if fixed_controls:
        revised = {k: manifest.get(k) for k in _FIXED_CONTROL_PREDECESSORS}
        if digest(revised) == "488cd7795bcef064ab36b9b43d082198aed7b700638c69cba0994bb65cf5a37a":
            for name, previous in _FIXED_CONTROL_PREDECESSORS.items():
                if previous is None:
                    manifest.pop(name)
                else:
                    manifest[name] = previous
    return digest(dict(
        sources=manifest,
        python=sys.version_info[:3],
        dependencies={name: version(name) for name in ("numpy", "scipy", "ijson")},
    ))


def describe_request(handoff, study, repeat_evidence, expected_sha256, design=None):
    """An imported dataset is reopened and verified in the child process."""
    source = getattr(handoff, "ref", handoff)
    if hasattr(source, "to_dict"):
        source = source.to_dict()
    inline = None
    if isinstance(source, Mapping) and source.get("schema_version") == "reflection_import.v1":
        ref = dict(source)
        for k in ("source_path", "index_path"):
            ref[k] = str(Path(ref[k]).resolve())
        spec = dict(kind="indexed", ref=ref, sha256=ref["raw_sha256"])
    elif isinstance(source, Mapping):
        inline = dict(source)
        spec = dict(kind="mapping", sha256=digest(inline))
    else:
        path = Path(source).resolve(strict=True)
        spec = dict(kind="file", path=str(path), sha256=expected_sha256 or file_sha(path))
    if expected_sha256 is not None and spec["sha256"] != expected_sha256:
        raise ValueError("Unexpected source digest")
    request = dict(source=spec, study=asdict(Study.read(study)), repeats=list(repeat_evidence or []),
                   analysis_version=ANALYSIS_VERSION, analysis_build=analysis_build(fixed_controls=design is None, design=design))
    if design is not None:
        from ..cohort_design import validate
        validate(design, spec["sha256"], Study.read(study), request["repeats"])
        request["cohort_design"] = design
    return request, inline
