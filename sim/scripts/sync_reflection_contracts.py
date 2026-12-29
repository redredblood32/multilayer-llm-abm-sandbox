#!/usr/bin/env python3
"""Validate, version, and vendor the canonical Reflection v2 contract bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from jsonschema import Draft202012Validator


REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_DIR = REPO_ROOT / "reflection_engine" / "contracts" / "reflection_signals_v2"
VENDORED_DIR = REPO_ROOT / "sim" / "simulation_engine" / "contracts" / "reflection_signals_v2"
INPUT_SCHEMA_VERSION = "reflection_signals.v2"
REVISION_FILES = (
    "reflection_signals.v2.schema.json",
    "simulation_reflection_signals.v2.schema.json",
    "simulation_reflection_decision.v2.schema.json",
    "simulation_reflection_capture.v2.schema.json",
    "evidence_families.v2.json",
)
MANIFEST_NAME = "contract_manifest.v2.json"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"contract file must contain an object: {path}")
    return value


def build_manifest() -> dict[str, Any]:
    parsed = {name: _read_json(CANONICAL_DIR / name) for name in REVISION_FILES}
    for name, value in parsed.items():
        if name.endswith(".schema.json"):
            Draft202012Validator.check_schema(value)

    file_digests = {
        name: "sha256:" + hashlib.sha256(_canonical_bytes(parsed[name])).hexdigest()
        for name in REVISION_FILES
    }
    revision_basis = (
        INPUT_SCHEMA_VERSION.encode("utf-8")
        + b"\0"
        + b"\0".join(_canonical_bytes(parsed[name]) for name in REVISION_FILES)
    )
    revision = "sha256:" + hashlib.sha256(revision_basis).hexdigest()

    previous = _read_json(CANONICAL_DIR / MANIFEST_NAME)
    accepted = list(previous.get("accepted_simulation_producer_revisions") or [])
    for item in (previous.get("current_simulation_producer_revision"), revision):
        if isinstance(item, str) and item not in accepted:
            accepted.append(item)
    return {
        "schema_version": "reflection_contract_manifest.v2",
        "input_schema_version": INPUT_SCHEMA_VERSION,
        "files": file_digests,
        "contract_revision": revision,
        "current_simulation_producer_revision": revision,
        "accepted_simulation_producer_revisions": accepted,
    }


def sync_contracts(*, check: bool) -> str:
    manifest = build_manifest()
    expected_manifest = _json_bytes(manifest)
    mismatches: list[str] = []

    current_manifest = (CANONICAL_DIR / MANIFEST_NAME).read_bytes()
    if current_manifest != expected_manifest:
        mismatches.append(str(CANONICAL_DIR / MANIFEST_NAME))
        if not check:
            (CANONICAL_DIR / MANIFEST_NAME).write_bytes(expected_manifest)

    for name in (*REVISION_FILES, MANIFEST_NAME):
        source = CANONICAL_DIR / name
        destination = VENDORED_DIR / name
        if not destination.is_file() or source.read_bytes() != destination.read_bytes():
            mismatches.append(str(destination))
            if not check:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)

    if check and mismatches:
        raise SystemExit(
            "Reflection contract bundle is not synchronized:\n- "
            + "\n- ".join(mismatches)
        )
    return str(manifest["contract_revision"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate and report drift without changing files.",
    )
    arguments = parser.parse_args()
    revision = sync_contracts(check=arguments.check)
    print(f"Reflection contract revision: {revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
