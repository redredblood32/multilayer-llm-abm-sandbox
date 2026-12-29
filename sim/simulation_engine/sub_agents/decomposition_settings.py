"""Per-Agent retrieval controls; query counts are prompt guidance only."""
from collections.abc import Mapping
from typing import Any

DEFAULT_PATHWAY_RETENTION_LIMIT = 60


def normalize_decomposition_settings(values: Mapping[str, Any]) -> dict[str, Any]:
    retention = values.get("pathway_retention_limit", DEFAULT_PATHWAY_RETENTION_LIMIT)
    queries = values.get("decomposition_query_limit")
    for name, value in (("pathway_retention_limit", retention), ("decomposition_query_limit", queries)):
        if name == "decomposition_query_limit" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer" + (" or null" if name == "decomposition_query_limit" else ""))
    return {"pathway_retention_limit": retention, "decomposition_query_limit": queries}
