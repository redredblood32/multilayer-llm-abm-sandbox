"""Frozen respondent design and deterministic full-profile evidence."""
import copy

from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from .evidence import is_metadata, project

DESIGN_VERSION = "pathway_survey_respondent_design.v1"
PATHWAY = "pathway"
PROFILE_ONLY = "profile_only"
KEY_SUFFIX = "::profile_only"
MODES = {PATHWAY: (PATHWAY,), "paired": (PATHWAY, PROFILE_ONLY), PROFILE_ONLY: (PROFILE_ONLY,)}
TYPE_LABELS = {PATHWAY: "Pathways", PROFILE_ONLY: "Profile only"}


def variant_of(source):
    return source.get("harness_variant", PATHWAY)


def base_id(source):
    return str(source.get("base_agent_id", source["agent_id"]))


def design(mode, base_count):
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Unknown respondent type.")
    if mode == PATHWAY:
        return None
    return {"version": DESIGN_VERSION, "mode": mode, "arms": list(MODES[mode]), "base_agent_count": base_count}


def respondent_sources(source, arms):
    result = []
    for arm in arms:
        if arm == PATHWAY:
            result.append(source)
        elif arm == PROFILE_ONLY:
            aid = str(source["agent_id"])
            item = {"agent_id": aid + KEY_SUFFIX, "base_agent_id": aid, "harness_variant": arm,
                    "profile": copy.deepcopy(source["profile"]), "variable_names": list(source["variable_names"]),
                    "pathways": []}
            item["fingerprint"] = json_fingerprint(item)
            result.append(item)
        else:
            raise ValueError("Unknown respondent arm")
    return result


def check_request(request):
    agents = request["agents"]
    if "respondent_design" not in request:
        if any(variant_of(source) != PATHWAY for source in agents):
            raise ValueError("Profile-only respondents require a respondent design")
        return PATHWAY
    value = request["respondent_design"]
    mode = value.get("mode") if isinstance(value, dict) else None
    if (not isinstance(mode, str) or mode not in MODES or mode == PATHWAY
            or value.get("version") != DESIGN_VERSION or value.get("arms") != list(MODES[mode])):
        raise ValueError("Unsupported survey respondent design")
    arms = MODES[mode]
    count = value.get("base_agent_count")
    if type(count) is not int or count < 1 or len(agents) != count * len(arms):
        raise ValueError("Respondent count does not match the respondent design")
    # The coordinator indexes work by respondent ID; collisions would silently drop a respondent.
    seen = set()
    for index, source in enumerate(agents):
        arm = arms[index % len(arms)]
        if not isinstance(source, dict) or variant_of(source) != arm:
            raise ValueError("Respondent order does not match the respondent design")
        aid = source.get("agent_id")
        if not isinstance(aid, str) or not aid or aid in seen:
            raise ValueError("Respondent design requires unique respondent IDs")
        seen.add(aid)
        if arm == PATHWAY and base_id(source) != aid:
            raise ValueError("Pathway respondent has a mismatched base agent ID")
        if arm == PROFILE_ONLY:
            base = source.get("base_agent_id")
            if not isinstance(base, str) or not base or aid != base + KEY_SUFFIX or source.get("pathways") != []:
                raise ValueError("Invalid profile-only respondent source")
            if mode == "paired":
                partner = agents[index - 1]
                if (partner["agent_id"] != base or partner["profile"] != source["profile"]
                        or partner["variable_names"] != source["variable_names"]):
                    raise ValueError("Paired respondents must share the same base agent and profile")
    return mode


def full_profile_evidence(owner, source):
    if variant_of(source) != PROFILE_ONLY or source.get("pathways") != []:
        raise ValueError("Full-profile evidence requires a profile-only respondent without pathways")
    selected = [{"domain": name, "role": "context"} for name in source["variable_names"] if not is_metadata(name)]
    if not selected:
        raise ValueError("Profile-only respondent has no profile variables")
    diagnostics = {"mode": PROFILE_ONLY, "profile_fact_count": len(selected), "retrieved_pathways": []}
    return project(owner, source, selected, [], diagnostics, enriched=True)
