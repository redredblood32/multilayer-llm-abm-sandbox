"""Compatibility import for the repository-wide Agent grounding contract."""

from simulation_engine.contracts.agent_grounding_contract import (
    AgentGroundingSchemaError,
    normalize_agent_pathways,
    validate_agent_profile,
)

__all__ = [
    "AgentGroundingSchemaError",
    "normalize_agent_pathways",
    "validate_agent_profile",
]
