from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from sim.scripts.sync_reflection_contracts import (
    CANONICAL_DIR,
    MANIFEST_NAME,
    REVISION_FILES,
    VENDORED_DIR,
    build_manifest,
    sync_contracts,
)


LEGACY_CAPTURE_REVISION = (
    "sha256:5964d2c2db409d5a9455132058c73970ae40dc915089b2bfd1c04cee179db356"
)


def test_contract_bundle_is_schema_valid_and_deterministically_synchronized() -> None:
    for name in REVISION_FILES:
        canonical_path = CANONICAL_DIR / name
        assert canonical_path.read_bytes() == (VENDORED_DIR / name).read_bytes()
        if name.endswith(".schema.json"):
            Draft202012Validator.check_schema(
                json.loads(canonical_path.read_text(encoding="utf-8"))
            )

    manifest = json.loads(
        (CANONICAL_DIR / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert manifest == build_manifest()
    assert LEGACY_CAPTURE_REVISION in manifest[
        "accepted_simulation_producer_revisions"
    ]
    assert sync_contracts(check=True) == manifest["contract_revision"]
