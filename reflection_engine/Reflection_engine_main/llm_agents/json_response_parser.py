"""Shared JSON extraction helpers for LLM agent responses."""
from __future__ import annotations

from typing import Any

from sim.simulation_engine.shared.json_repair import repair_json_object


def extract_first_json_object(text: Any) -> dict[str, Any]:
    """Repair and return the first JSON object embedded in an LLM response."""

    repaired = repair_json_object(text)
    if repaired is not None:
        return repaired
    if not str(text or "").strip():
        raise ValueError("empty response")
    raise ValueError("response did not contain a repairable JSON object")
