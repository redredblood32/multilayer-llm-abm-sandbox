"""Registry and safe renderer for fixed Network Builder prompt contracts."""

from __future__ import annotations

import re
from typing import Any, Callable

from .contract_cross_layer_custom import contract as cross_layer_custom
from .contract_cross_layer_heterophily import contract as cross_layer_heterophily
from .contract_cross_layer_homophily import contract as cross_layer_homophily
from .contract_isolated_layer_custom import contract as isolated_layer_custom
from .contract_isolated_layer_heterophily import contract as isolated_layer_heterophily
from .contract_isolated_layer_homophily import contract as isolated_layer_homophily


CONTRACT_NAMES = ("homophily", "heterophily", "custom", "no_llm", "no_network")
LLM_CONTRACT_NAMES = ("homophily", "heterophily", "custom")
TOPOLOGY_NAMES = ("isolated", "cross")
REQUIRED_PROMPT_TOKENS = {
    "agent_id",
    "agent_profile",
    "include_profiles",
    "neighbor_list",
    "neighbor_count",
    "editable_content",
}
_TOKEN_RE = re.compile(r"\{\{([a-z_][a-z0-9_]*)\}\}")

_CONTRACT_FACTORIES: dict[tuple[str, str], Callable[[], dict[str, str]]] = {
    ("isolated", "homophily"): isolated_layer_homophily,
    ("isolated", "heterophily"): isolated_layer_heterophily,
    ("isolated", "custom"): isolated_layer_custom,
    ("cross", "homophily"): cross_layer_homophily,
    ("cross", "heterophily"): cross_layer_heterophily,
    ("cross", "custom"): cross_layer_custom,
}


def validate_contract_spec(name: str, editable_content: str = "") -> str:
    normalized = str(name or "").strip().lower()
    if normalized == "none":
        normalized = "no_llm"
    if normalized == "manual":
        normalized = "custom"
    if normalized not in CONTRACT_NAMES:
        raise ValueError(f"Unknown connection contract: {name!r}")
    if normalized == "custom" and not str(editable_content or "").strip():
        raise ValueError("Custom connection criteria must not be empty.")
    return normalized


def contract_requires_llm(name: str) -> bool:
    return validate_contract_spec(
        name,
        "compatibility criteria" if str(name).strip().lower() in {"custom", "manual"} else "",
    ) in LLM_CONTRACT_NAMES


def get_contract(topology: str, name: str) -> dict[str, str]:
    normalized_topology = str(topology or "").strip().lower()
    normalized_name = validate_contract_spec(
        name,
        "contract lookup" if str(name).strip().lower() in {"custom", "manual"} else "",
    )
    if normalized_topology not in TOPOLOGY_NAMES:
        raise ValueError(f"Unknown network topology: {topology!r}")
    if normalized_name == "no_llm":
        raise ValueError("No-LLM connection policies do not have prompt contracts.")
    if normalized_name == "no_network":
        raise ValueError(
            "The no-network policy does not have a prompt contract; "
            "it generates no edges and exports agents as standalone nodes."
        )
    payload = dict(_CONTRACT_FACTORIES[(normalized_topology, normalized_name)]())
    if set(payload) != {"system", "prompt"}:
        raise ValueError(
            f"{normalized_topology}/{normalized_name} contract must return exactly system and prompt."
        )
    if not all(isinstance(payload[key], str) and payload[key].strip() for key in payload):
        raise ValueError(
            f"{normalized_topology}/{normalized_name} contract values must be non-empty strings."
        )
    prompt_tokens = set(_TOKEN_RE.findall(payload["prompt"]))
    if prompt_tokens != REQUIRED_PROMPT_TOKENS:
        missing = sorted(REQUIRED_PROMPT_TOKENS - prompt_tokens)
        extra = sorted(prompt_tokens - REQUIRED_PROMPT_TOKENS)
        raise ValueError(
            f"{normalized_topology}/{normalized_name} contract token mismatch; "
            f"missing={missing}, extra={extra}."
        )
    system_tokens = set(_TOKEN_RE.findall(payload["system"]))
    if system_tokens:
        raise ValueError(
            f"{normalized_topology}/{normalized_name} system message must not contain runtime tokens."
        )
    return payload


def render_contract_text(template: str, values: dict[str, Any]) -> str:
    """Replace allowlisted tokens in one pass so inserted values are never templates."""
    token_names = set(_TOKEN_RE.findall(str(template)))
    unknown = sorted(token_names - REQUIRED_PROMPT_TOKENS)
    missing = sorted(token_names - set(values))
    if unknown:
        raise ValueError(f"Unknown fixed contract token(s): {', '.join(unknown)}")
    if missing:
        raise ValueError(f"Missing fixed contract value(s): {', '.join(missing)}")
    return _TOKEN_RE.sub(lambda match: str(values[match.group(1)]), str(template))


__all__ = [
    "CONTRACT_NAMES",
    "LLM_CONTRACT_NAMES",
    "REQUIRED_PROMPT_TOKENS",
    "contract_requires_llm",
    "get_contract",
    "render_contract_text",
    "validate_contract_spec",
]
