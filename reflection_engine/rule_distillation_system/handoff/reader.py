"""Only retain records used by the backend. Large exports are scanned incrementally."""
from collections.abc import Mapping
from pathlib import Path
import hashlib
import ijson

from ..contracts import digest


def handoff_payload(source):
    """Validate the mapping header without scanning or hashing all agents."""
    if not isinstance(source, Mapping):
        raise ValueError("Expected a Reflection handoff object")
    schema = source.get("schema_version")
    data = source.get("candidate_reflection_payload") if schema == "simulation_reflection_capture.v2" else source
    if not isinstance(data, Mapping):
        raise ValueError("Capture requires an assembled candidate")
    _validate(source, data)
    return data


def read_handoff(source):
    if hasattr(source, "iter_agents") and hasattr(source, "iter_records"):
        header = source.metadata
        agents = (dict(a, decisions=list(source.iter_decisions(a["agent_id"]))) for a in source.iter_agents())
        return header, agents, source.iter_records, source.ref.raw_sha256
    if isinstance(source, Mapping):
        data = handoff_payload(source)
        context = data.get("simulation_context") or {}
        return data, iter(data["agents"]), lambda name: iter(context.get(name, [])), digest(source)
    path = Path(source)
    before = path.stat()
    def verify_file():
        current = path.stat()
        if (current.st_ino,current.st_size,current.st_mtime_ns) != (before.st_ino,before.st_size,before.st_mtime_ns):
            raise ValueError("Reflection handoff changed while it was being read")
    def items(key):
        verify_file()
        with path.open("rb") as stream:
            yield from ijson.items(stream, key, use_float=True)
        verify_file()
    def header(prefix):
        return {key: next(items(prefix + key), None) for key in ("schema_version", "contract_revision", "run_id")}
    outer = header("")
    prefix = "candidate_reflection_payload." if outer["schema_version"] == "simulation_reflection_capture.v2" else ""
    data = header(prefix) if prefix else outer
    _validate(outer, data)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return data, items(prefix + "agents.item"), lambda name: items(prefix + "simulation_context." + name + ".item"), h.hexdigest()


def _validate(outer, data):
    if outer.get("schema_version") not in {"simulation_reflection_capture.v2", "reflection_signals.v2"}:
        raise ValueError("Unsupported Reflection source schema")
    if data.get("schema_version") != "reflection_signals.v2" or not data.get("run_id"):
        raise ValueError("Expected a canonical Reflection Signals handoff with run_id")
    if any(outer.get(k) != data.get(k) for k in ("run_id", "contract_revision")):
        raise ValueError("Capture and candidate identities differ")
