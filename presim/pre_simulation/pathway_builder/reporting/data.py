"""One report model and CSV projections from frozen requests and final results."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys

from pre_simulation.pathway_builder.agents.chat_agent import enumerate_pathways
from pre_simulation.pathway_builder.algorithms.variable_graph import connection_density
from pre_simulation.shared.contracts.profile_variable_contract import flattened_profile_variable_names
from .source import selected_values

DENSITY_COLUMNS = ["Agent ID", "Agent type", "Connection density (%)", "Parameters used for that agent type"]
IDENTITY = ["project_id", "run_id", "order_id", "agent_type"]
SECRET_KEY = re.compile(r"api[_-]?key|authorization|access[_-]?token|execution_token|secret|password|bearer", re.I)
SECRET_VALUE = re.compile(r"(?i)\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{8,}|(?:api[_-]?key|access[_-]?token|execution_token|password|secret)\s*[=:]\s*[^\s,;]+")
SCOPES = r"(?:final_flat_full_audit|(?:calibration_algo2_results_by_depth|algo2_results_by_depth)\.[^.]+)"
AGENT_SCOPE = re.compile(rf"^({SCOPES})\.agents\.item$")
AUDIT_ROW = re.compile(rf"^({SCOPES})\.agents\.item\.(raw_records|retained_records|removed_records|pair_scores)\.item$")


def clean(value):
    if isinstance(value, dict):
        return {key: clean(child) for key, child in value.items() if not SECRET_KEY.search(str(key))}
    if isinstance(value, (list, tuple)):
        return [clean(child) for child in value]
    return SECRET_VALUE.sub("[REDACTED]", value) if isinstance(value, str) else value


def cell(value):
    value = clean(value)
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value


class CSV:
    def __init__(self, path, fields):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("w", encoding="utf-8-sig", newline="")
        self.writer = csv.DictWriter(self.stream, fields, extrasaction="ignore")
        self.writer.writeheader()
        self.count = 0

    def row(self, value):
        self.writer.writerow({key: cell(item) for key, item in value.items()})
        self.count += 1

    def close(self):
        self.stream.close()


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    writer = CSV(path, fields)
    try:
        for row in rows:
            writer.row(row)
    finally:
        writer.close()


def flat_parameters(value, prefix=""):
    for key, child in clean(value).items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(child, dict) and child:
            yield from flat_parameters(child, name)
        else:
            yield name, child


def read_diagnostics(order):
    """Capture only compact metrics; never materialise pair-score arrays."""
    if "output.bundle_json" not in order["artifacts"]:
        return {}, {}, []
    small = {"calibration", "algo2_settings", "llm_task_descriptors_memory_pathway", "sampler_variable_names",
             "depth_permission_by_depth", "pathway_order"}
    values, agents, agent_metrics, indices = {}, {}, [], {}

    def visit(prefix, event, value):
        match = AGENT_SCOPE.fullmatch(prefix)
        if match and event == "start_map":
            scope = match[1]
            indices[scope] = indices.get(scope, -1) + 1

    def wanted(prefix):
        return (prefix in small or prefix == "final_flat_full_audit.aggregate_metrics"
                or re.fullmatch(r"sampler_results_by_depth\.[^.]+", prefix)
                or re.fullmatch(r"(?:calibration_algo2_results_by_depth|algo2_results_by_depth)\.[^.]+\.metrics", prefix)
                or re.fullmatch(rf"{SCOPES}\.agents\.item\.(?:agent_id|metrics)", prefix))

    for prefix, value in selected_values(order["artifacts"]["output.bundle_json"], wanted, visit):
        if ".agents.item." in prefix:
            scope, field = prefix.split(".agents.item.")
            index = indices[scope]
            if field == "agent_id":
                agents[(scope, index)] = str(value)
            else:
                agent_metrics.append((scope, index, value))
        else:
            values[prefix] = value
    return values, agents, agent_metrics


def parameter_summary(order, diagnostics):
    frozen = order["frozen"]
    requested = order["definition"].get("requirements", {})
    settings = diagnostics.get("algo2_settings") or frozen.get("algo2_settings") or requested.get("algo2_settings", {})
    models = diagnostics.get("llm_task_descriptors_memory_pathway") or frozen.get("llm_task_descriptors_memory_pathway", {})
    def model(role):
        value = models.get(role) or {}
        return " / ".join(str(value.get(key)) for key in ("provider", "model") if value.get(key)) or "Not recorded"
    values = {
        "Order": order["order_id"], "Sampling budget": frozen.get("sample_budget", requested.get("sample_budget")),
        "Maximum depth": frozen.get("var_depth", requested.get("max_depth_ceiling")),
        "Calibration fraction": frozen.get("calibration_fraction", requested.get("calibration_fraction")),
        "Pathways per group": settings.get("max_reasonings_per_group"),
        "Review thresholds": [settings.get("theta_mu"), settings.get("theta_mu_upper")],
        "Stopping rule": settings.get("depth_stop_rule"),
        "Embedding model": settings.get("bi_encoder_model_name"),
        "Population review": ("Embedding only" if settings.get("population_qwen_only") else "Embedding and adjudicator")
            if "population_qwen_only" in settings else None,
        "Generation model": model("pathway_builder"), "Review model": model("redundancy_adjudicator"),
    }
    return "; ".join(f"{key}: {cell(value) if value is not None else 'Not recorded'}" for key, value in values.items())


def csv_rows(path):
    # One agent's serialised pathways can exceed the stdlib's 128 KiB default.
    csv.field_size_limit(sys.maxsize)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def export_audit(order, diagnostics, agents, directory, identity):
    record_fields = ["agent_id", "scope", "depth", "record_set", "record_id", "group", "mechanism", "reasoning",
                     "explanation", "removal_stage", "matched_record_id", "similarity_score", "similarity_source", "original_json"]
    pair_fields = ["agent_id", "scope", "left_id", "right_id", "left_depth", "right_depth", "stage", "similarity_score",
                   "similarity_source", "is_redundant", "llm_adjudicated", "llm_decision", "llm_error",
                   "comparison_status", "skip_reason", "original_json"]
    records = CSV(directory / "pathway_records.csv", IDENTITY + record_fields)
    pairs = CSV(directory / "comparisons.csv", IDENTITY + pair_fields)
    indices = {}
    def visit(prefix, event, value):
        match = AGENT_SCOPE.fullmatch(prefix)
        if match and event == "start_map":
            indices[match[1]] = indices.get(match[1], -1) + 1
    try:
        if "output.bundle_json" not in order["artifacts"]:
            return {"pathway_record_rows": 0, "comparison_rows": 0}
        for prefix, value in selected_values(order["artifacts"]["output.bundle_json"], AUDIT_ROW.fullmatch, visit):
            match = AUDIT_ROW.fullmatch(prefix)
            scope, record_set = match[1], match[2]
            agent_id = agents.get((scope, indices[scope]))
            if agent_id is None:
                raise ValueError("Audit record has no saved agent identity")
            row = {**value, **identity, "agent_id": agent_id, "scope": scope,
                   "record_set": record_set, "original_json": value}
            (pairs if record_set == "pair_scores" else records).row(row)
    finally:
        records.close()
        pairs.close()
    return {"pathway_record_rows": records.count, "comparison_rows": pairs.count}


def build_model(catalog, directory, project_id, project_name, progress=lambda message: None):
    directory = Path(directory)
    parent = catalog["parent"]
    model = {"project_id": str(project_id), "project_name": project_name, "run_id": parent["run_id"],
             "batch_id": catalog["batch_id"], "completed_at": parent["checkpoint"]["saved_at"],
             "source_run_id": parent["frozen"].get("source_run_id"), "gaps": list(catalog["gaps"]),
             "density": [], "orders": [], "parameters": [], "agents": [], "depths": [], "sampling": [],
             "coverage": [], "trace": []}
    membership = {}
    for order in catalog["orders"]:
        path = order["artifacts"].get("output.pathways_csv")
        if path is None and sum(item["agent_type"] == order["agent_type"] for item in catalog["orders"]) != 1:
            raise ValueError("Missing child results prevent an unambiguous agent-to-order mapping")
        for row in csv_rows(path or parent["artifacts"]["output.pathways_csv"]):
            if path is None and row.get("agent_type") != order["agent_type"]:
                continue
            aid = str(row["id"])
            if aid in membership:
                raise ValueError(f"Agent {aid} occurs in more than one child run")
            membership[aid] = order["order_id"]
    for order in catalog["orders"]:
        progress(f"Reading diagnostics for {order['order_id']}")
        diagnostics, agent_ids, metrics = read_diagnostics(order)
        linkage = diagnostics.get("pathway_order") or {}
        if order.get("child") and ((linkage.get("order_id") and linkage["order_id"] != order["order_id"])
                or (linkage.get("agent_type") and linkage["agent_type"] != order["agent_type"])):
            raise ValueError("Child diagnostics belong to a different saved order")
        identity = dict(project_id=str(project_id), run_id=parent["run_id"], order_id=order["order_id"], agent_type=order["agent_type"])
        item = {**identity, "child_run_id": order["run_id"], "summary": parameter_summary(order, diagnostics),
                "requested": clean(order["definition"].get("requirements", {})), "effective": clean(order["frozen"]),
                "calibration": diagnostics.get("calibration", {}),
                "metrics": diagnostics.get("final_flat_full_audit.aggregate_metrics", {}),
                "metadata": order["metadata"], "requested_agents": order["summary"].get("requested_count")}
        # Bundle settings describe the actual completed review, including overrides.
        for key in ("algo2_settings", "llm_task_descriptors_memory_pathway"):
            if diagnostics.get(key):
                item["effective"][key] = clean(diagnostics[key])
        model["orders"].append(item)
        for scope in ("requested", "effective"):
            for name, value in flat_parameters(item[scope]):
                model["parameters"].append({**identity, "scope": scope, "parameter": name, "value": value,
                                             "source_run_id": order["run_id"]})
        for scope, index, values in metrics:
            aid = agent_ids.get((scope, index))
            if aid is None:
                raise ValueError("Agent metric has no saved agent identity")
            model["agents"].append({**identity, "agent_id": aid, "scope": scope,
                                     **{k: v for k, v in values.items() if not isinstance(v, (dict, list))}})
        for key, value in diagnostics.items():
            if key.endswith(".metrics"):
                model["depths"].append({**identity, "scope": key.rsplit(".", 2)[0], "depth": key.split(".")[1],
                                       **{k: v for k, v in value.items() if not isinstance(v, (list, dict))}})
            elif key.startswith("sampler_results_by_depth."):
                depth = key.split(".")[1]
                model["sampling"].append({**identity, "depth": depth,
                    **{k: v for k, v in value.items() if not isinstance(v, (list, dict))}})
                model["trace"].extend({**identity, "depth": depth, **row} for row in value.get("iteration_trace", []))
                model["coverage"].extend({**identity, "depth": depth, "variable": var, "selected_group_frequency": count}
                                         for var, count in value.get("variable_frequencies", {}).items())
        progress(f"Exporting recorded comparisons for {order['order_id']}")
        item["audit_counts"] = export_audit(order, diagnostics, agent_ids,
                                            directory / "audit" / order["order_id"], identity)
        if not item["metrics"]:
            model["gaps"].append(f"{order['order_id']}: final-review metrics were not recorded; earlier review counts are reported separately.")
    by_order = {item["order_id"]: item for item in model["orders"]}
    seen = set()
    for row in csv_rows(parent["artifacts"]["output.pathways_csv"]):
        aid = str(row["id"])
        if aid in seen or aid not in membership:
            raise ValueError(f"Final agent {aid} has duplicate or missing order membership")
        seen.add(aid)
        order = by_order[membership[aid]]
        agent_type = row.get("agent_type") or order["agent_type"]
        if order["agent_type"] != "Not recorded" and agent_type != order["agent_type"]:
            raise ValueError(f"Final agent {aid} has a different type from its saved order")
        profile = json.loads(row["vars_and_values"])
        pathways = json.loads(row.get("pathways") or "[]")
        values = connection_density(pathways, flattened_profile_variable_names(profile))
        model["density"].append({"agent_id": aid, "agent_type": agent_type, "order_id": order["order_id"],
                                 "parameters": order["summary"], "retained_pathways": len(enumerate_pathways(pathways)), **values})
    if seen != set(membership):
        raise ValueError("Final population and child-run population do not match")
    model["density"].sort(key=lambda row: (row["agent_type"], -(row["density_percent"] if row["density_percent"] is not None else -1), row["agent_id"]))
    for order in model["orders"]:
        rows = [row for row in model["density"] if row["order_id"] == order["order_id"]]
        order["produced_agents"] = len(rows)
        order["retained_pathways"] = sum(row["retained_pathways"] for row in rows)
        order["variable_counts"] = sorted({row["variable_count"] for row in rows})
        if order["metrics"].get("retained_count") is not None and order["metrics"]["retained_count"] != order["retained_pathways"]:
            raise ValueError(f"Final retained pathway count differs from the final audit for {order['order_id']}")
        for row in rows:
            matched = [metric for metric in model["agents"] if metric["order_id"] == order["order_id"]
                       and metric["agent_id"] == row["agent_id"] and metric["scope"] == "final_flat_full_audit"]
            if matched and matched[0].get("retained_count") != row["retained_pathways"]:
                raise ValueError(f"Final retained pathways differ from agent {row['agent_id']}'s audit")
    write_csv(directory / "agent_density.csv", [dict(zip(DENSITY_COLUMNS,
        [row["agent_id"], row["agent_type"], row["density_percent"], row["parameters"]])) for row in model["density"]], DENSITY_COLUMNS)
    write_csv(directory / "density_components.csv", [{"project_id": str(project_id), "run_id": parent["run_id"],
        **{k: v for k, v in row.items() if k != "parameters"}} for row in model["density"]])
    for name, key, required in (("request_parameters", "parameters", ["scope", "parameter", "value", "source_run_id"]),
                      ("agent_summary", "agents", ["agent_id", "scope", "raw_count", "removed_count", "retained_count"]),
                      ("depth_diagnostics", "depths", ["scope", "depth", "raw_count", "removed_count", "retained_count"]),
                      ("sampling_summary", "sampling", ["depth", "candidate_count", "selected_count"]),
                      ("sampling_trace", "trace", ["depth", "iteration", "event", "average_overlap"]),
                      ("variable_coverage", "coverage", ["depth", "variable", "selected_group_frequency"])):
        fields = list(dict.fromkeys(IDENTITY + required + [field for row in model[key] for field in row]))
        write_csv(directory / f"{name}.csv", model[key], fields)
    write_csv(directory / "request_summary.csv", [{**{k: order[k] for k in IDENTITY},
        "child_run_id": order["child_run_id"], "requested_agents": order["requested_agents"],
        "produced_agents": order["produced_agents"], "retained_pathways": order["retained_pathways"],
        **{k: v for k, v in order["metrics"].items() if not isinstance(v, (dict, list))},
        **{f"calibration_{k}": v for k, v in order["calibration"].items()}} for order in model["orders"]])
    return model
