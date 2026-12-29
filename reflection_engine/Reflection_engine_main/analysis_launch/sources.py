"""Accept original upload bytes or an already published Reflection import."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from shared_json_io import platform_io

from ..imported_dataset import open_dataset
from ..reflection_execution_store import canonical_sha256
from ..reflection_upload import parse_reflection_upload
from ...rule_distillation_system.handoff.reader import handoff_payload


def upload_source(workspace, data, filename, *, thematic, rules):
    if not isinstance(data, bytes):
        raise TypeError("Upload requires immutable original bytes")
    filename = Path(filename).name
    if thematic:
        parsed = parse_reflection_upload(data, filename)
        document = parsed.source_uploaded_json
        observations = parsed.comparability_index["observations"]
        types = {str(row.get("agent_type") or "").strip().casefold() for row in observations}
        if not types - {""}:
            raise ValueError("No agent types available for thematic analysis")
        source = dict(raw_sha256=parsed.file_hash, simulation_run_id=parsed.uploaded_json["run_id"],
                      source_json_sha256=parsed.source_json_sha256, execution_json_sha256=parsed.execution_json_sha256,
                      answer_count=parsed.answer_count, agent_type_count=len(types - {""}))
    else:
        document = json.loads(data.decode("utf-8"))
        source = dict(raw_sha256=hashlib.sha256(data).hexdigest())
    if rules:
        header = handoff_payload(document)
        if not isinstance(header.get("agents"), list):
            raise ValueError("Expected an array of simulation agents")
        source["simulation_run_id"] = header["run_id"]
    directory = workspace / "analysis_launch" / "uploads"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (source["raw_sha256"] + ".json")
    if not path.exists():
        stage = NamedTemporaryFile(dir=directory, delete=False)
        temporary = Path(stage.name)
        try:
            with stage:
                stage.write(data)
                stage.flush()
                os.fsync(stage.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass  # A concurrent acceptance published these same bytes.
            platform_io.sync_directory(directory)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(source, kind="upload", filename=filename, path=str(path))


def imported_source(reference, *, thematic):
    # The importer verified and published this source/index pair by rename.
    # Check its manifest now. Both workers perform their full hash verification off-client.
    with open_dataset(reference, verify=False) as reader:
        ref = reader.ref
        if reader.metadata["run_id"] != ref.run_id:
            raise ValueError("Imported run identity differs from manifest")
        if thematic and not ref.agent_types:
            raise ValueError("No agent types available for thematic analysis")
        descriptor = ref.to_dict()
        identity = canonical_sha256(descriptor)
        return dict(kind="import", dataset_ref=descriptor, filename=ref.source_filename,
                    raw_sha256=ref.raw_sha256, simulation_run_id=ref.run_id,
                    source_json_sha256=identity, execution_json_sha256=identity,
                    answer_count=ref.counts.get("task", 0), agent_type_count=len(ref.agent_types))


def thematic_upload_arguments(source):
    parsed = parse_reflection_upload(Path(source["path"]).read_bytes(), source["filename"])
    if (parsed.file_hash, parsed.source_json_sha256, parsed.execution_json_sha256) != (
        source["raw_sha256"], source["source_json_sha256"], source["execution_json_sha256"]
    ):
        raise ValueError("Frozen upload differs from accepted input")
    return dict(uploaded_file_name=parsed.file_name, uploaded_file_hash=parsed.file_hash,
                source_uploaded_json=parsed.source_uploaded_json, execution_json=parsed.uploaded_json)
