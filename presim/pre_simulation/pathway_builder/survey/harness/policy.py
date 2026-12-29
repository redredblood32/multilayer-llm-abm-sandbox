"""Frozen survey evidence and responder policies; older requests stay unchanged."""
import hashlib

from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint

EVIDENCE_VERSION = "pathway_survey_evidence_context.v2"
RESPONDER_VERSION = "pathway_survey_responder.v2"
BOUNDARY_RESPONDER_VERSION = "pathway_survey_responder.v3"
# Chain-only variants: the model returns evidence_chain alone and the application
# derives reasoning_steps from chain position. v2/v3 surveys keep asking for steps.
CHAIN_RESPONDER_VERSION = "pathway_survey_responder.v4"
BOUNDARY_CHAIN_RESPONDER_VERSION = "pathway_survey_responder.v5"
STEP_VERSIONS = frozenset({RESPONDER_VERSION, BOUNDARY_RESPONDER_VERSION})
BOUNDARY_VERSIONS = frozenset({BOUNDARY_RESPONDER_VERSION, BOUNDARY_CHAIN_RESPONDER_VERSION})
QUESTION_TYPES = ("single_choice", "multi_select", "free_text")


def check_evidence_version(version):
    if version not in (None, EVIDENCE_VERSION):
        raise ValueError("Unsupported survey evidence context version")
    return version == EVIDENCE_VERSION


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def responder_version(*, boundary, steps):
    if steps:
        return BOUNDARY_RESPONDER_VERSION if boundary else RESPONDER_VERSION
    return BOUNDARY_CHAIN_RESPONDER_VERSION if boundary else CHAIN_RESPONDER_VERSION


def freeze_responder(*, boundary=False, steps=True):
    """steps=False freezes the chain-only responder used by new surveys."""
    from .prompts import responder_system
    prompts = {}
    for kind in QUESTION_TYPES:
        text = responder_system({"question_type": kind}, boundary=boundary, steps=steps)
        prompts[kind] = {"text": text, "sha256": text_hash(text)}
    value = {
        "version": responder_version(boundary=boundary, steps=steps),
        "prompts": prompts,
    }
    return {**value, "fingerprint": json_fingerprint(value)}


def validate_responder(value):
    from .prompts import BOUNDARY_OUTPUT_OPENING, LEGACY_OUTPUT_OPENING

    accepted_versions = STEP_VERSIONS | {CHAIN_RESPONDER_VERSION, BOUNDARY_CHAIN_RESPONDER_VERSION}
    if (not isinstance(value, dict) or set(value) != {"version", "prompts", "fingerprint"}
            or value["version"] not in accepted_versions
            or not isinstance(value["prompts"], dict)
            or set(value["prompts"]) != set(QUESTION_TYPES)):
        raise ValueError("Invalid frozen survey responder policy")
    boundary_variant = value["version"] in BOUNDARY_VERSIONS
    step_variant = value["version"] in STEP_VERSIONS
    for item in value["prompts"].values():
        if (not isinstance(item, dict) or set(item) != {"text", "sha256"}
                or not isinstance(item["text"], str) or not item["text"].strip()
                or item["sha256"] != text_hash(item["text"])):
            raise ValueError("Frozen survey responder prompt fingerprint changed")
        has_boundary_clause = BOUNDARY_OUTPUT_OPENING in item["text"]
        has_legacy_clause = LEGACY_OUTPUT_OPENING in item["text"]
        if boundary_variant and not has_boundary_clause:
            raise ValueError("Boundary responder policy is missing the boundary clause")
        if not boundary_variant and has_boundary_clause:
            raise ValueError("Legacy responder policy carries a boundary clause")
        if step_variant != ("reasoning_steps" in item["text"]):
            raise ValueError("Responder policy version does not match its reasoning_steps contract")
    if value["fingerprint"] != json_fingerprint({k: value[k] for k in ("version", "prompts")}):
        raise ValueError("Frozen survey responder policy fingerprint changed")
    return value


def validate_request(request):
    modern = check_evidence_version(request.get("evidence_context_version"))
    bundle = request.get("responder_policy")
    if modern:
        validate_responder(bundle)
    elif bundle is not None:
        raise ValueError("Frozen responder policy requires survey evidence context v2")
    return modern


def requests_steps(bundle):
    """Whether this frozen responder asks the model for reasoning_steps."""
    return bundle is None or validate_responder(bundle)["version"] in STEP_VERSIONS


def system_for(question, bundle):
    if bundle is None:
        from .legacy_prompts import responder_system
        return responder_system(question)
    return validate_responder(bundle)["prompts"][question["question_type"]]["text"]


def binding(deps):
    """Small identity used in prepared evidence and immutable answer contexts."""
    if not check_evidence_version(deps.evidence_context_version):
        if deps.responder_policy is not None:
            raise ValueError("Frozen responder policy requires survey evidence context v2")
        return None
    bundle = validate_responder(deps.responder_policy)
    return {"evidence_context_version": deps.evidence_context_version,
            "responder_policy_fingerprint": bundle["fingerprint"]}
