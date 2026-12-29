NAMES = {"seeded": "Built in", "broadcast": "Announced", "self": "Own reasoning",
         "peer": "From other agents", "unknown": "Unknown"}
from .identity import is_identity_token, typed_identity_token

RULES = {"profile_fact": "seeded", "behavioral_pathway": "seeded",
         "abm_state": "broadcast", "network_state": "broadcast",
         "prior_self_decision": "self", "current_decision_answer": "self",
         "other_agent_report": "sender"}


def classify(source, sender, agent, agents, overrides=None):
    if source is None:  # Unresolved evidence can never be reclassified.
        return "unknown"
    rule = (overrides or {}).get(source, RULES.get(source, "unknown"))
    if rule != "sender":
        return rule
    if sender is None or typed_identity_token(sender) == typed_identity_token(agent):
        return "unknown"
    # Readers supply typed tokens. The raw fallback supports older pure callers;
    # compare by type as Python's set membership merges 1, 1.0 and True.
    token = typed_identity_token(sender)
    if token in agents:
        return "peer"
    if all(is_identity_token(value) for value in agents):
        return "broadcast"
    return "peer" if any(typed_identity_token(value) == token for value in agents) else "broadcast"

