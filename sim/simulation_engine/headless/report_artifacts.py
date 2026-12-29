"""Durable report writes. Only completed files belong in the published stage."""
import hashlib
import json
import shutil
import tempfile

from functools import lru_cache

from simulation_engine.shared.report_stream import audit_value, scan_file
from .atomic_io import _atomic_writer, atomic_write_json, read_json_object, sha256_path


def receipt_path(stage):
    return stage.parent / ".simulation-report-writer.json"


@lru_cache(maxsize=2)
def _audited_envelope(path, checksum):
    # scan_file hashes the very stream it parses. A stale path or an intervening
    # replacement cannot populate this cache under another file's checksum.
    return scan_file(path, embedded=True, expected_checksum=checksum)


def read_evidence(stage, run_id, input_fingerprint):
    path = stage / "raw" / "computation_complete.json"
    receipt = receipt_path(stage)
    if receipt.is_symlink():
        raise ValueError("Report writer receipt may not be a symbolic link")
    checksum = sha256_path(path)
    saved = read_json_object(receipt) if receipt.is_file() else None
    if saved is not None and (saved.get("run_id") != run_id or
                              saved.get("input_fingerprint") != input_fingerprint or
                              saved.get("envelope_sha256") != checksum):
        raise ValueError("Completed computation report fingerprint mismatch")
    audit, metadata = _audited_envelope(path, checksum)
    if (metadata.get("schema_version") != "simulation_computation_complete.v1"
            or metadata.get("run_id") != run_id or metadata.get("input_fingerprint") != input_fingerprint):
        raise ValueError("Completed computation identity differs from frozen input")
    if metadata.get("report_fingerprint") != audit.fingerprint or (
            saved is not None and saved.get("report_sha256") != audit.pretty_hash):
        raise ValueError("Completed computation report fingerprint mismatch")
    return {**metadata, "audit": audit, "strict_bytes": saved is not None}


def persist_report(stage, canonical, report, run_id, input_fingerprint):
    raw = stage / "raw" / "run_report.json"
    scratch = stage.parent
    with tempfile.TemporaryFile(dir=scratch) as spool:
        audit, _ = audit_value(report, spool)
        if report.get("status") == "success":
            write_evidence(stage, spool, audit, run_id, input_fingerprint)
        for path in (raw, canonical):
            spool.seek(0)
            with _atomic_writer(path, scratch_dir=scratch) as output:
                shutil.copyfileobj(spool, output, 1024 * 1024)


def write_evidence(stage, spool, audit, run_id, input_fingerprint, *, writer_receipt=True):
    """Commit the byte receipt before making the recoverable envelope visible."""
    scratch = stage.parent
    envelope = stage / "raw" / "computation_complete.json"
    header = {"schema_version": "simulation_computation_complete.v1", "run_id": run_id,
              "input_fingerprint": input_fingerprint, "report_fingerprint": audit.fingerprint,
              "report": None}
    before, after = json.dumps(header, ensure_ascii=False, sort_keys=True,
                               indent=2).split('"report": null', 1)
    with _atomic_writer(envelope, scratch_dir=scratch) as output:
        digest = hashlib.sha256()
        def write(data):
            output.write(data)
            digest.update(data)
        write((before + '"report": ').encode())
        remaining = spool.tell() - 1  # the envelope has its own final LF
        spool.seek(0)
        while remaining:
            data = spool.read(min(1024 * 1024, remaining))
            write(data.replace(b"\n", b"\n  "))
            remaining -= len(data)
        write((after + "\n").encode())
        if writer_receipt:
            atomic_write_json(receipt_path(stage), {
                "run_id": run_id, "input_fingerprint": input_fingerprint,
                "envelope_sha256": digest.hexdigest(), "report_sha256": audit.pretty_hash,
            })
