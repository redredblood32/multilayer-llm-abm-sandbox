"""Shared browser image-download settings and existing outcome colours."""
from __future__ import annotations

import hashlib
import re
from typing import Any

ACTION_COLOURS = {
    "STAY": "#B45309", "EVACUATE": "#DC2626", "NO_ACTION": "#64748B",
    "PREPARE_SUPPLIES": "#D97706", "EARLY_EVACUATE": "#7C3AED",
    "SHARING": "#0284C7", "NOT_SHARING": "#64748B", "YES": "#059669", "NO": "#E11D48",
}
ACTION_FALLBACK_PALETTE = ("#2563EB", "#9333EA", "#0891B2", "#0D9488", "#65A30D", "#CA8A04", "#EA580C", "#DB2777")


def outcome_colour(action_key: Any) -> str:
    key = str(action_key or "")
    return ACTION_COLOURS.get(key) or ACTION_FALLBACK_PALETTE[hashlib.sha256(key.encode("utf-8")).digest()[0] % len(ACTION_FALLBACK_PALETTE)]


def chart_download_config(name: str, **overrides: Any) -> dict[str, Any]:
    config = {
        "displayModeBar": True, "displaylogo": False, "responsive": True,
        "toImageButtonOptions": {"format": "png", "filename": re.sub(r"[^\w.-]+", "_", name).strip("_")[:180] or "reflection_chart", "height": None, "width": None, "scale": 2},
    }
    config.update(overrides)
    config["modeBarButtonsToRemove"] = [name for name in config.get("modeBarButtonsToRemove", []) if name != "toImage"]
    return config
