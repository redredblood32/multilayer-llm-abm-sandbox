"""Survey-only full evidence projection after the unchanged retrieval ranking."""
import copy
import json

from pre_simulation.shared.worker_runtime.atomic_io import json_fingerprint
from pre_simulation.shared.contracts.profile_variable_contract import is_reserved_profile_metadata_field
from pre_simulation.pathway_builder.retrieval.chat_rag import enumerate_pathways

# Source metadata is never a respondent characteristic, even in older source lists.
def is_metadata(name):
    return is_reserved_profile_metadata_field(name) or name.casefold() == "agent_id"


def explanation_for(path, source):
    """Use the enumerator's original positions, including its dictionary filtering."""
    item = source["pathways"][path["source_item_index"]]
    if path["kind"] == "edge":
        entry = item
    else:
        entries = item.get("entries", [])
        if not isinstance(entries, list) or not entries:
            return ""  # Legacy reasonings-only paths have no authored explanation.
        entries = [entry for entry in entries if isinstance(entry, dict)]
        entry = entries[path["mechanism_index"]]
    mechanism = str(entry.get("mechanism", entry.get("reasoning", ""))).strip()
    if mechanism != path["reasoning"]:
        raise ValueError("Pathway explanation does not match its frozen mechanism")
    explanation = entry.get("explanation")
    if explanation is None:
        return ""
    if not isinstance(explanation, str):
        raise ValueError("Pathway explanation must be source text")
    return explanation


def project(owner, source, selected, paths, diagnostics, *, enriched):
    canonical = {p["pid"]: p for p in enumerate_pathways(source["pathways"])}
    if any(path != canonical.get(path.get("pid")) for path in paths):
        raise ValueError("Retrieved evidence does not belong to this frozen respondent source")
    fields = copy.deepcopy(selected)
    if enriched:
        fields = [f for f in fields if not is_metadata(f["domain"])]
        chosen = {f["domain"] for f in fields}
        supporting = {name for path in paths for name in path["variables"] if not is_metadata(name)}
        fields.extend({"domain": name, "role": "context"} for name in source["variable_names"]
                      if name in supporting and name not in chosen)
    catalogue, facts, projected = {}, [], []
    for selected_field in fields:
        name = selected_field["domain"]
        alias = f"V{source['variable_names'].index(name) + 1}"
        fact = {"fact_id": alias, "domain": name, "value": copy.deepcopy(source["profile"].get(name)),
                "role": selected_field["role"]}
        catalogue[alias] = {"family": "V", "owner": owner, "source": fact, "fingerprint": json_fingerprint(fact)}
        facts.append({"id": alias, "field": name, "value": fact["value"], "role": fact["role"]})
    ids = {f["field"]: f["id"] for f in facts}
    for path in paths:
        alias = f"P{path['pid']}"
        material = copy.deepcopy(path)
        value = {"id": alias, "mechanism": path.get("reasoning", path.get("mechanism", "")),
                 **({"label": path["label"]} if path.get("label") else {})}
        if enriched:
            extra = {"explanation": explanation_for(path, source),
                     "profile_fact_ids": list(dict.fromkeys(ids[v] for v in path["variables"] if v in ids))}
            material.update(extra)
            value.update(copy.deepcopy(extra))
        catalogue[alias] = {"family": "P", "owner": owner, "source": material,
                            "fingerprint": json_fingerprint(material)}
        projected.append(value)
    diagnostics = copy.deepcopy(diagnostics)
    if enriched:
        # This inspection field must describe the actual model input, not the
        # shared ChatRAG formatter's shorter mechanism-only projection.
        diagnostics["retrieved_pathways"] = [{
            "pid": path["pid"], "kind": path["kind"], "depth": path["group_size"],
            "variables": path["variables"], **copy.deepcopy(value),
            "llm_input": json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        } for path, value in zip(paths, projected)]
    return {"profile_facts": facts, "pathways": projected, "catalogue": catalogue, "diagnostics": diagnostics}


def validate_projection(evidence, owner, source):
    """Verify full source content and model/catalogue alignment on package reuse."""
    try:
        canonical = {f"P{p['pid']}": p for p in enumerate_pathways(source["pathways"])}
        facts = evidence["profile_facts"]
        selected = [{"domain": f["field"], "role": f["role"]} for f in facts]
        if len({f["domain"] for f in selected}) != len(selected):
            raise ValueError("Duplicate profile fields in prepared evidence")
        if any(f["role"] not in {"context", "direct_candidate"} for f in selected):
            raise ValueError("Invalid prepared profile role")
        paths = [canonical[p["id"]] for p in evidence["pathways"]]
        if len({p["pid"] for p in paths}) != len(paths):
            raise ValueError("Duplicate pathways in prepared evidence")
        expected = project(owner, source, selected, paths, evidence["diagnostics"], enriched=True)
        if evidence != expected:
            raise ValueError("Prepared evidence differs from the frozen source or model projection")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Invalid prepared evidence source reference") from exc
