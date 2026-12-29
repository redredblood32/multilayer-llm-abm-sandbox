"""Export the data behind existing charts and already-computed statistical fits."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import json
from typing import Any

from reflection_engine.Reflection_engine_UI.components.measurement_view import MeasurementViewIndex
from reflection_engine.Reflection_engine_UI.components.cohort_semantic_plots import (
    BLUE, GREEN, ORANGE, PINK, TEAL, PLOT_BASE, PLOT_NEUTRAL, FOREGROUND,
    build_cohort_semantic_projection,
)
from reflection_engine.Reflection_engine_UI.components.consolidation_dendrogram import build_consolidation_dendrogram_outcome
from reflection_engine.Reflection_engine_main.result_export_workbook import (
    ERROR, TASK_KEYS, Column, ExportIssue, ExportSheet, make_sheet,
)


def build_chart_sheets(*, measurement: Mapping[str, Any], result: Mapping[str, Any] | None, source: Any, statistical_results: Mapping[str, Any], issues: list[ExportIssue], reference_numbers=None) -> list[ExportSheet]:
    index = MeasurementViewIndex.build(measurement, result=result)
    run_id = measurement["run_id"]
    type_labels = {o["agent_type_id"]: o["agent_type"] for o in measurement["observations"]}
    charts: list[dict[str, Any]] = []
    cohorts: list[dict[str, Any]] = []
    members: list[dict[str, Any]] = []
    distributions: list[dict[str, Any]] = []
    theme_stats: list[dict[str, Any]] = []
    cooccurrence: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    tables = measurement["tables"]
    export_refs = reference_numbers or {}
    category_map = {row["highlevel_id"]: row for row in tables["high_level_category_table"]}
    theme_refs = {key: export_refs.get('themes', {}).get(key, f"Theme {i}") for i, key in enumerate(sorted(category_map), 1)}
    category_rows = sorted(tables["high_level_category_table"], key=lambda r: (r["highlevel_id"], r["agent_type_id"]))
    source_aware = bool(measurement.get("codebook_sha256"))
    signal_metadata = ("codebook_key", "category_key", "signal_kind", "label_origin", "fallback_reason") if source_aware else ()
    category_metadata = ("category_key", "category_origin") if source_aware else ()
    signals = {row["signal_id"]: row for row in tables["low_level_signal_table"]}
    signal_refs = {key: export_refs.get('signals', {}).get(key, f"Signal {i}") for i, key in enumerate(sorted(signals), 1)}
    cohort_refs: dict[str, str] = {}
    outcome_catalog = (measurement.get("identity_catalogues") or {}).get("action_space_catalog", {})
    instructions = {obs["context"].get("routed_task_id"): obs["context"].get("task_instruction") for obs in measurement["observations"]}

    def task_keys(observation_id: str) -> dict[str, Any]:
        values = source.shared[source.observation_sources[observation_id]]
        return {key: values[key] for key in (*TASK_KEYS, "agent_type")}

    def outcome_scope(space_id: str) -> Any:
        entry = outcome_catalog.get(space_id)
        if entry is not None:
            return {key: entry[key] for key in ("mode", "options") if key in entry}
        # Older catalogues may be absent, but each source assignment still
        # owns the outcome contract. Require agreement among matching tasks.
        contracts = [source.tasks[source.observation_sources[obs["observation_id"]]].get("outcome_contract") for obs in measurement["observations"] if obs["realised_action"]["action_space_id"] == space_id]
        if contracts and all(value == contracts[0] for value in contracts):
            return contracts[0]
        raise ValueError("A chart action space has no unambiguous outcome contract.")

    def metadata(family: str, agent_type: str, scope: str, sheets: str, x: str, y: str, ordering: str, colours: Any, aggregation: str, status: str = "available") -> None:
        charts.append({"simulation_run_id": run_id, "chart": f"{agent_type}: {family} ({scope})", "family": family, "agent_type": agent_type, "scope": scope, "source_sheets": sheets, "x_axis": x, "y_axis": y, "ordering": ordering, "colours": colours, "aggregation": aggregation, "chart_status": status})

    # Raw support is exported once. It can reconstruct any selected union of
    # cohorts without enumerating every possible combination of UI filters.
    presence_rows: list[dict[str, Any]] = []
    presence_sets: dict[str, set[str]] = defaultdict(set)
    seen_presence: set[tuple[str, str]] = set()
    for raw in tables["category_presence_table"]:
        obs_id, theme_id = raw["observation_id"], raw["highlevel_id"]
        key = obs_id, theme_id
        if key in seen_presence:
            raise ValueError("Duplicate observation/theme presence in chart data.")
        seen_presence.add(key)
        present = raw["category_present"]
        if present:
            presence_sets[theme_id].add(obs_id)
        obs = index.observations_by_id[obs_id]
        presence_rows.append({**task_keys(obs_id), "outcome_scope": outcome_scope(obs["realised_action"]["action_space_id"]), "theme_number": theme_refs[theme_id], "theme": category_map[theme_id]["highlevel_label"], "present": int(present)})
    signal_rows = [{**task_keys(raw["observation_id"]), "signal_number": signal_refs[key], "label": raw.get("low_level_label"), "direction": raw.get("direction"), "signal_type": raw.get("signal_type"), "atomic_note": raw.get("atomic_note"), **{k: raw.get(k) for k in signal_metadata}} for key, raw in sorted(signals.items())]
    mapping_rows: list[dict[str, Any]] = []
    seen_mappings: dict[tuple[str, str, str], str] = {}
    for raw in tables.get("low_to_high_mapping_table", []):
        key = raw["observation_id"], raw["signal_id"], raw["highlevel_id"]
        if key in seen_mappings:
            if seen_mappings[key] != raw["direction"]:
                raise ValueError("Conflicting signal/theme direction mapping.")
            continue
        seen_mappings[key] = raw["direction"]
        mapping_rows.append({**task_keys(key[0]), "signal_number": signal_refs[key[1]], "theme_number": theme_refs[key[2]], "theme": category_map[key[2]]["highlevel_label"], "direction": raw["direction"]})

    type_results = result.get("cohort_results", {}) if result is not None else dict.fromkeys(type_labels, {})
    for type_id, type_result in sorted(type_results.items()):
        type_label = type_labels[type_id]
        catalog = type_result.get("cohort_catalog", {})
        selected_all: list[str] = []
        for cohort_id, cohort in sorted(catalog.items()):
            ref = f"Cohort {export_refs.get('cohort_offset', 0) + len(cohort_refs) + 1}"
            cohort_refs[cohort_id] = ref
            selected_all.append(cohort_id)
            observation_ids = [str(o["observation_id"]) for o in index.cohort_slots_by_id.get(cohort_id, ())]
            if len(set(observation_ids)) != len(observation_ids):
                raise ValueError("Duplicate cohort observation membership.")
            distinct_agents = {task_keys(obs_id)["agent_id"] for obs_id in observation_ids}
            if len(observation_ids) != cohort["observation_count"] or len(distinct_agents) != cohort["distinct_agent_count"]:
                raise ValueError("Saved cohort counts disagree with observation membership.")
            row = {"simulation_run_id": run_id, "agent_type": type_label, "cohort_number": ref, "observation_count": len(observation_ids), "agent_count": len(distinct_agents)}
            for key, value in cohort.get("context_values", {}).items():
                if key == "action_space_id":
                    row["control__available_outcomes"] = outcome_scope(value)
                elif key == "routed_task_id":
                    row["control__task_content"] = instructions.get(value, ERROR)
                else:
                    row[f"control__{key}"] = value
            for theme_id, value in cohort.get("category_states", {}).items():
                row[f"control__{theme_refs[theme_id]}__{category_map[theme_id]['highlevel_label']}"] = value
            cohorts.append(row)
            for obs_id in observation_ids:
                obs = index.observations_by_id[obs_id]
                members.append({**task_keys(obs_id), "cohort_number": ref, "outcome_scope": outcome_scope(obs["realised_action"]["action_space_id"]), "answer_key": obs["realised_action"]["key"], "answer_label": obs["realised_action"]["label"]})
            actual = Counter((index.observations_by_id[o]["realised_action"]["action_space_id"], index.observations_by_id[o]["realised_action"]["key"]) for o in observation_ids)
            totals = Counter(index.observations_by_id[o]["realised_action"]["action_space_id"] for o in observation_ids)
            saved_rows = [r for r in type_result.get("action_distributions", []) if r["cohort_id"] == cohort_id]
            if sum(int(r["count"]) for r in saved_rows) != len(observation_ids):
                raise ValueError("Saved action distribution does not cover its cohort.")
            for raw in saved_rows:
                space = raw["action_space_id"]
                if actual[space, raw["action_key"]] != raw["count"]:
                    raise ValueError("Saved action count disagrees with the source observations.")
                denominator = totals[space]
                distributions.append({"simulation_run_id": run_id, "agent_type": type_label, "cohort_number": ref, "outcome_scope": outcome_scope(space), "answer_key": raw["action_key"], "answer_label": raw["action_label"], "count": raw["count"], "denominator": denominator, "proportion": raw["count"] / denominator if denominator else None})
            metadata("Action distribution", type_label, ref, "Action distributions; Cohort members", "Answer category", "Share of responses", "Answer key ascending", "UI outcome palette; see outcome_colour in Action distributions", "Count distinct task observations per answer within the cohort and outcome scope.")

        if selected_all:
            metadata("Cohort distribution", type_label, "All cohorts", "Cohorts", "Cohort", "Distinct agents", "Cohort catalogue order", "#9CA3AF", "An agent is counted once within each cohort and may occur in multiple cohorts.")
        scopes = [("All cohorts", selected_all), *((cohort_refs[c], [c]) for c in selected_all)]
        for scope_name, selected in scopes:
            if not selected:
                continue
            try:
                projection = build_cohort_semantic_projection(measurement, selected, agent_type_id=type_id, index=index)
            except ValueError as exc:
                issues.append(ExportIssue("chart_data.xlsx", "Theme statistics", f"{type_label} / {scope_name}", "semantic_charts", str(exc)))
                metadata("Semantic charts", type_label, scope_name, "Observation themes; Signal themes", "ERROR", "ERROR", "ERROR", "ERROR", "Saved semantic projection unavailable.", ERROR)
                continue
            population = set(projection.observation_ids)
            for category in projection.categories:
                values = {"simulation_run_id": run_id, "agent_type": type_label, "scope": scope_name, "theme_number": theme_refs[category.highlevel_id], "theme": category.label, "denominator": projection.observation_count, "presence_count": category.observation_count, "prevalence_percent": category.prevalence_percent, "signal_count": category.signal_count, "positive_count": category.positive_count, "negative_count": category.negative_count, "mixed_count": category.mixed_count, "direction_entropy": category.direction_entropy}
                theme_stats.append({**values, "outcome_scope": "All outcome scopes"})
                for j, space in enumerate(projection.action_spaces):
                    # Direction counts belong to the whole cohort selection;
                    # never repeat them as if they were space-specific values.
                    theme_stats.append({**{k: v for k, v in values.items() if k not in {"signal_count", "positive_count", "negative_count", "mixed_count", "direction_entropy"}}, "outcome_scope": outcome_scope(space.action_space_id), "denominator": space.observation_count, "presence_count": category.presence_count_by_action_space[j], "prevalence_percent": category.prevalence_by_action_space[j]})
            for i, left in enumerate(projection.categories):
                a = presence_sets[left.highlevel_id] & population
                for j in range(i, len(projection.categories)):
                    right = projection.categories[j]
                    b = presence_sets[right.highlevel_id] & population
                    cooccurrence.append({"simulation_run_id": run_id, "agent_type": type_label, "scope": scope_name, "theme_left": theme_refs[left.highlevel_id], "theme_right": theme_refs[right.highlevel_id], "denominator": len(population), "both": len(a & b), "left_only": len(a - b), "right_only": len(b - a), "neither": len(population - a - b), "phi": projection.phi_matrix[i][j]})
            palettes = {
                "Theme prevalence": {"scale": [[0, PLOT_BASE], [1, BLUE]], "minimum": 0, "maximum": 100, "highlight_outline": FOREGROUND},
                "Theme directions": {"positive": BLUE, "negative": ORANGE, "mixed": GREEN, "highlight_outline": FOREGROUND},
                "Theme cooccurrence": {"scale": [[0, ORANGE], [0.5, PLOT_NEUTRAL], [1, BLUE]], "minimum": -1, "midpoint": 0, "maximum": 1, "highlight_outline": FOREGROUND},
                "Semantic footprint": {"ordinary": PINK, "highlighted": TEAL, "ordinary_opacity": 0.72, "size_mode": "area", "size_reference": "2 × maximum signal_count / 42²; 1 if no support", "minimum_size": 6, "highlighted_minimum_size": 9},
            }
            for family, sheets, x, y, aggregation in (
                ("Theme prevalence", "Theme statistics", "Outcome scope", "Theme", "Presence / eligible observations × 100, separately within each action space."),
                ("Theme directions", "Theme statistics; Signal themes", "Share of mapped signals (%)", "Theme", "100 × direction count / total mapped signal count within each theme; use All outcome scopes rows. Count each observation/signal/theme mapping once."),
                ("Theme cooccurrence", "Theme cooccurrence; Observation themes", "Theme", "Theme", "Symmetric phi matrix. Export contains the upper triangle including the diagonal. Constant marginals are undefined, not zero."),
                ("Semantic footprint", "Theme statistics", "Prevalence (%)", "Direction entropy (bits)", "One bubble per theme; bubble area encodes mapped signal support. Use All outcome scopes rows."),
            ):
                metadata(family, type_label, scope_name, sheets, x, y, "Presence count descending, then theme label", palettes[family], aggregation)

        lineage = build_consolidation_dendrogram_outcome(measurement, type_id)
        if lineage.figure is None:
            issues.append(ExportIssue("chart_data.xlsx", "Hierarchy nodes", type_label, "lineage", lineage.diagnostic or "; ".join(lineage.warnings)))
            metadata("Theme hierarchy", type_label, "All themes", "Hierarchy nodes; Hierarchy edges", "Atomic signals", "Grouping operation", "Saved grouping order", None, "Saved lineage could not be rendered.", ERROR)
        else:
            refs = {node["node_id"]: f"Node {export_refs.get('node_offset', 0) + len(nodes) + i}" for i, node in enumerate(lineage.nodes, 1)}
            for raw in lineage.nodes:
                nodes.append({"simulation_run_id": run_id, "agent_type": type_label, "node_number": refs[raw["node_id"]], "signal_number": signal_refs.get(raw["node_id"]), **{key: value for key, value in raw.items() if key != "node_id"}})
            edges.extend({"simulation_run_id": run_id, "agent_type": type_label, "parent": refs[raw["parent"]], "child": refs[raw["child"]], "operation_kind": raw["operation_kind"], "opacity": raw["opacity"]} for raw in lineage.edges)
            metadata("Theme hierarchy", type_label, "All themes", "Hierarchy nodes; Hierarchy edges", "Saved x coordinate", "Saved y coordinate", "Exact saved renderer positions", "Per-node colour; per-edge opacity", "Draw vertical child-to-parent-height segments and a horizontal bar spanning each parent's children. Group roots use diamonds; retained operations use open markers. Leaf markers are circles.")

    # Share the palette function with the rendered outcome charts.
    from reflection_engine.Reflection_engine_UI.components.chart_download import outcome_colour
    for row in distributions:
        row["outcome_colour"] = outcome_colour(row["answer_key"])
    cohort_headers = ["simulation_run_id", "agent_type", "cohort_number", "observation_count", "agent_count"]
    cohort_headers.extend(sorted({k for row in cohorts for k in row if k.startswith("control__")}))
    sheets = [
        make_sheet("Charts", charts, "One row per available chart family and exported scope. Filtered unions can be recreated using the observation support sheets.", columns=("simulation_run_id", "chart", "family", "agent_type", "scope", "source_sheets", "x_axis", "y_axis", "ordering", "colours", "aggregation", "chart_status")),
        make_sheet("Cohorts", cohorts, "One row per cohort; agent counts are distinct within a cohort, not across cohorts.", columns=cohort_headers),
        make_sheet("Cohort members", members, "One row per cohort membership of a task observation.", keys=TASK_KEYS, columns=(*TASK_KEYS, "agent_type", "cohort_number", "outcome_scope", "answer_key", "answer_label")),
        make_sheet("Action distributions", distributions, "One row per recorded cohort/outcome category. Denominators are specific to each outcome scope.", columns=("simulation_run_id", "agent_type", "cohort_number", "outcome_scope", "answer_key", "answer_label", "count", "denominator", "proportion", "outcome_colour"), definitions={"outcome_colour": "Hex colour used for this answer key by the Reflection outcome chart renderer."}),
        make_sheet("Themes", [{"simulation_run_id": run_id, "agent_type": row.get("agent_type", type_labels.get(row["agent_type_id"])), "theme_number": theme_refs[row["highlevel_id"]], "theme": row["highlevel_label"], "definition": row.get("definition"), **{k: row.get(k) for k in category_metadata}} for row in category_rows], "One row per high-level theme definition.", columns=("simulation_run_id", "agent_type", "theme_number", "theme", "definition", *category_metadata)),
        make_sheet("Theme statistics", theme_stats, "One row per theme, cohort selection and outcome scope. Direction counts/entropy are supplied only for All outcome scopes rows.", columns=("simulation_run_id", "agent_type", "scope", "theme_number", "theme", "denominator", "presence_count", "prevalence_percent", "signal_count", "positive_count", "negative_count", "mixed_count", "direction_entropy", "outcome_scope")),
        make_sheet("Theme cooccurrence", cooccurrence, "Upper triangle of each symmetric theme-pair matrix, including diagonal. Mirror off-diagonal rows to recreate the full matrix.", columns=("simulation_run_id", "agent_type", "scope", "theme_left", "theme_right", "denominator", "both", "left_only", "right_only", "neither", "phi")),
        make_sheet("Observation themes", presence_rows, "One row per measured task/theme presence; join cohort memberships to reconstruct filtered selections.", keys=TASK_KEYS, columns=(*TASK_KEYS, "agent_type", "outcome_scope", "theme_number", "theme", "present"), numeric_flags=True),
        make_sheet("Observation signals", signal_rows, "One row per low-level signal occurrence in a task response.", keys=TASK_KEYS, columns=(*TASK_KEYS, "agent_type", "signal_number", "label", "direction", "signal_type", "atomic_note", *signal_metadata)),
        make_sheet("Signal themes", mapping_rows, "One row per unique task/signal/theme mapping; the source of directional counts.", keys=TASK_KEYS, columns=(*TASK_KEYS, "agent_type", "signal_number", "theme_number", "theme", "direction")),
        make_sheet("Hierarchy nodes", nodes, "One row per graph node/leaf at the exact position computed by the existing dendrogram renderer.", columns=("simulation_run_id", "agent_type", "node_number", "signal_number", "node_kind", "label", "definition", "operation_kind", "operation_status", "pyramid_level", "x", "y", "colour", "is_root", "support_count"), definitions={"x": "Exact horizontal chart coordinate from the saved-lineage renderer.", "y": "Exact vertical chart coordinate from the saved-lineage renderer.", "node_kind": "group, signal or inventory leaf.", "colour": "Hex branch colour from the chart renderer.", "is_root": "True for a final grouping root, drawn with a diamond marker.", "support_count": "Number of descendant signals, or recorded inventory support for an inventory leaf."}),
        make_sheet("Hierarchy edges", edges, "One row per directed grouping relationship; child and parent reference Hierarchy nodes.", columns=("simulation_run_id", "agent_type", "parent", "child", "operation_kind", "opacity"), definitions={"opacity": "Line opacity applied to the grouping operation, from 0 to 1."}),
    ]
    if result is None:
        for sheet in sheets:
            if sheet.name in {"Cohorts", "Cohort members", "Action distributions", "Theme statistics", "Theme cooccurrence"}:
                sheet.grain += " This sheet requires finalized cohorts."
    sheets.extend(_statistical_sheets(statistical_results, measurement, source, type_labels, outcome_scope, issues))
    if measurement.get("atomic_reuse_accounting"):
        sheets.append(make_sheet("Execution audit",[dict(measurement["atomic_reuse_accounting"])],
            "One row per derived Reflection execution; new requests and reused requests are distinguished, and total lineage includes prior failed semantic retries."))
    return sheets


STAT_NAMES = {
    "analysis_scope_table": "Model scopes", "variable_catalog_table": "Model variables",
    "outcome_level_table": "Model outcomes", "model_specification_table": "Model specifications",
    "sample_membership_table": "Model samples", "support_table": "Model support",
    "fit_summary_table": "Model fits", "coefficient_table": "Coefficients",
    "predictor_test_table": "Predictor tests", "probability_contrast_table": "Probability contrasts",
    "classification_metric_table": "Classification metrics", "diagnostic_curve_table": "Diagnostic curves",
    "confusion_matrix_table": "Confusion matrices", "warning_table": "Model warnings",
}
STAT_DEFINITIONS = {
    "analysis_number": "Export-local analysis reference connecting a fitted specification to its scope, variable catalogue and outcomes.",
    "estimate": "Fitted coefficient on the model's link scale (log odds for logistic models).",
    "coefficient": "Fitted regression coefficient on the model's link scale.",
    "std_error": "Estimated standard error of the fitted coefficient.",
    "standard_error": "Estimated standard error of the fitted coefficient.",
    "p_value": "Reported p-value for the test identified by this row.",
    "z_value": "Reported coefficient estimate divided by its standard error.",
    "ci_lower": "Lower endpoint of the reported confidence interval.",
    "ci_upper": "Upper endpoint of the reported confidence interval.",
    "odds_ratio": "Exponentiated coefficient; odds multiplier relative to the reference level.",
    "variable": "Human-readable predictor/control label from the fitted model's variable catalogue.",
    "reference_levels": "Predictor reference categories used in fitting, keyed by readable variable label.",
    "key_predictors": "Predictors designated as focal/key variables in the saved model specification.",
    "adjustment_controls": "Variables designated as adjustment controls in the saved model specification.",
    "included": "Whether this observation was included in the fitted model's analysis sample.",
    "log_likelihood": "Model log likelihood evaluated at the fitted parameters.",
    "aic": "Akaike information criterion reported for the fitted model.",
    "bic": "Bayesian information criterion reported for the fitted model.",
    "converged": "Whether the model fitting procedure reported convergence.",
    "model_family": "Statistical model family that produced this result.",
    "threshold": "Decision threshold corresponding to this diagnostic-curve point.",
    "true_positive_rate": "Sensitivity at the diagnostic threshold: true positives / all actual positives.",
    "false_positive_rate": "False positives / all actual negatives at this diagnostic threshold.",
    "probability_difference": "Reported adjusted probability difference for the specified contrast.",
    "display_label": "Predictor name supplied by the saved variable catalogue.",
    "source_kind": "Predictor source: context control or measured theme presence.",
    "source_field": "Context field name or readable theme reference supplying this predictor.",
    "data_type": "Recorded predictor type: binary or categorical.",
    "eligible_as_predictor": "Whether the saved scope has enough distinct observed levels to use this predictor.",
    "observed_count": "Number of nonmissing task observations for this variable/outcome in the saved scope.",
    "missing_count": "Number of scope observations without this predictor measurement.",
    "distinct_level_count": "Number of distinct observed predictor categories.",
    "levels": "Observed predictor values and their task-observation counts, encoded as JSON.",
    "level_labels": "Saved readable category labels, keyed by level, encoded as JSON.",
    "default_reference": "Default comparison category proposed by the catalogue; the fitted reference is in the model tables.",
    "authorized": "Whether this outcome is allowed by the saved task outcome contract.",
    "authorized_outcome_count": "Number of allowed outcome categories in this analysis scope.",
    "distinct_agent_count": "Number of distinct agents in the analysis scope.",
    "frozen_profile_count": "Scope observations with a completed Reflection semantic measurement.",
    "semantic_failure_count": "Scope observations whose Reflection semantic measurement failed.",
    "observed_outcome_count": "Number of outcome categories actually observed in the scope.",
    "observed_action_counts": "Recorded outcome counts before model-specific missing-data exclusions, encoded as JSON.",
    "classification_threshold": "Predicted probability cutoff used for binary classification.",
    "confidence_level": "Coverage level for reported confidence intervals, such as 0.95.",
    "alpha": "Significance threshold for tests, such as 0.05.",
    "covariance": "Saved uncertainty-estimation specification, including covariance method and optional clustering.",
    "covariance_type": "Covariance estimator used for reported uncertainty.",
    "extreme_coefficient_threshold": "Absolute coefficient magnitude above which the fitter reports an extreme-estimate warning.",
    "max_iterations": "Maximum fitting iterations in the saved specification.",
    "minimum_cell_count": "Cell-count threshold used by the saved sparsity diagnostics.",
    "minimum_required": "Minimum support required for the cell represented by this diagnostic row.",
    "support_kind": "Whether the support count describes an outcome or a predictor/outcome cell.",
    "sparse": "Whether the recorded cell count falls below the saved minimum support requirement.",
    "zero_cell": "Whether the recorded support cell has no observations.",
    "level": "Predictor category associated with this support cell; blank for an outcome-only count.",
    "missing_variables": "Predictors unavailable for this task observation, using readable catalogue references.",
    "reason": "Saved explanation of exclusion, unavailable inference or fitting status; blank when no reason applies.",
    "status": "Saved fitting/result status; no fitting occurs during export.",
    "focal_action_key": "Outcome treated as the focal event in a binary model.",
    "outcome_reference_action_key": "Reference outcome category for a multinomial model.",
    "outcome_key": "Outcome category to which this coefficient, probability or diagnostic applies.",
    "outcome_reference": "Reference outcome for this model equation; __NOT_FOCAL__ combines all non-focal binary outcomes.",
    "action_key": "Saved categorical outcome code.",
    "action_label": "Saved readable outcome label.",
    "observations": "Number of task observations used for fitting, after model-specific exclusions.",
    "distinct_agents": "Number of distinct simulation agents in the fitted sample.",
    "focal_event_count": "Fitted-sample observations with the focal binary outcome.",
    "non_focal_event_count": "Fitted-sample observations with any non-focal binary outcome.",
    "observed_outcome_counts": "Outcome counts in the fitted sample, encoded as JSON.",
    "outcome_order": "Outcome-category order used by the fitted model.",
    "null_log_likelihood": "Log likelihood of the corresponding intercept-only model.",
    "mcfadden_pseudo_r_squared": "McFadden pseudo-R-squared: 1 minus fitted log likelihood divided by null log likelihood.",
    "parameter_count": "Number of estimated model parameters.",
    "design_column_count": "Number of columns in the encoded model design matrix, including the intercept.",
    "design_columns": "Ordered encoded design terms, using readable predictor references.",
    "references_used": "Actual predictor reference categories used by the fitter.",
    "iterations": "Number of iterations recorded by the fitter.",
    "denominator_degrees_freedom": "Denominator degrees of freedom for applicable finite-sample inference; blank when not used.",
    "degrees_freedom": "Degrees of freedom for the recorded predictor test.",
    "reference_distribution": "Reference distribution used to calculate uncertainty and p-values.",
    "term_index": "Zero-based position of the encoded coefficient in the design matrix.",
    "term_name": "Encoded predictor term; __intercept__ denotes the intercept.",
    "variable_role": "Role in the saved model: intercept, key predictor or adjustment control.",
    "comparison_level": "Predictor category compared with reference_level.",
    "reference_level": "Baseline predictor category for this coefficient or adjusted probability contrast.",
    "test_statistic": "Reported coefficient test statistic under reference_distribution.",
    "wald_statistic": "Reported joint Wald statistic for the predictor's encoded coefficients.",
    "test": "Saved statistical test family.",
    "available": "Whether the requested test could be calculated from the fitted model.",
    "significant_at_alpha": "Whether the saved p-value is below the model's alpha threshold.",
    "probability_reference": "Average adjusted predicted probability with the predictor set to its reference category.",
    "probability_comparison": "Average adjusted predicted probability with the predictor set to its comparison category.",
    "probability_change": "Adjusted comparison probability minus reference probability; multiply by 100 for percentage points.",
    "evaluation_scope": "Population used for diagnostic evaluation; in_sample means the fitted observations.",
    "metric_scope": "Whether classification metrics describe the overall prediction or one outcome category.",
    "support": "Number of observations supporting the classification metric.",
    "accuracy": "Fraction of evaluated observations whose predicted outcome matches the actual outcome.",
    "precision": "True positives divided by all predicted positives for the outcome category.",
    "sensitivity": "True positives divided by all actual positives for the outcome category.",
    "specificity": "True negatives divided by all actual negatives for the outcome category.",
    "f1_score": "Harmonic mean of precision and sensitivity.",
    "roc_auc": "Area under the receiver-operating-characteristic curve for the outcome category.",
    "curve": "Diagnostic curve family, such as roc.",
    "point_index": "Saved zero-based ordering of points along the diagnostic curve.",
    "actual_outcome_key": "Recorded outcome category in the confusion matrix.",
    "predicted_outcome_key": "Predicted outcome category in the confusion matrix.",
}
for _metric in ("coefficient", "odds_ratio", "probability_reference", "probability_comparison", "probability_change"):
    for _suffix, _meaning in (("ci_lower", "Lower confidence-interval endpoint"), ("ci_upper", "Upper confidence-interval endpoint"), ("standard_error", "Estimated standard error")):
        STAT_DEFINITIONS[f"{_metric}_{_suffix}"] = f"{_meaning} for {_metric.replace('_', ' ')}; interval coverage is confidence_level."


def _statistical_sheets(results: Mapping[str, Any], measurement: Mapping[str, Any], source: Any, type_labels: Mapping[str, str], outcome_scope: Any, issues: list[ExportIssue]) -> list[ExportSheet]:
    from reflection_engine.Reflection_engine_main.reflection_regression import validate_reflection_regression_result
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    sequence = 0
    if not results:
        issues.append(ExportIssue("chart_data.xlsx", "Charts", str(measurement["run_id"]), "statistical_results", "No computed statistical results are available in the active session. Models were not fitted during export."))
    for _, raw in sorted(results.items(), key=lambda item: str(item[0])):
        try:
            fit = validate_reflection_regression_result(raw)
        except (TypeError, ValueError) as exc:
            issues.append(ExportIssue("chart_data.xlsx", "Charts", str(measurement["run_id"]), "statistical_results", f"A session result is invalid and was omitted: {exc}"))
            continue
        if fit.get("run_id") != measurement["run_id"] or fit.get("measurement_sha256") != measurement.get("measurement_sha256"):
            issues.append(ExportIssue("chart_data.xlsx", "Charts", str(measurement["run_id"]), "statistical_results", "A session result belongs to a different measurement and was omitted."))
            continue
        if fit["analysis_id"] in seen:
            continue
        seen.add(fit["analysis_id"])
        refs = {}
        for spec in fit["tables"]["model_specification_table"]:
            sequence += 1
            refs[spec["model_id"]] = f"Model {sequence}"
        variables = {row["variable_id"]: f"Variable {i}: {row['display_label']}" for i, row in enumerate(fit["tables"]["variable_catalog_table"], 1)}
        replacements = {**variables, **refs}
        for row in fit["tables"]["variable_catalog_table"]:
            if row.get("source_kind") == "theme_presence":
                replacements[row["source_field"]] = variables[row["variable_id"]]
        for obs in measurement["observations"]:
            context = obs["context"]
            if context.get("routed_task_id"):
                replacements[context["routed_task_id"]] = context.get("task_instruction") or context.get("task_title") or "Routed task"

        def readable(value: Any) -> Any:
            if isinstance(value, str):
                if value in replacements:
                    return replacements[value]
                for key, label in replacements.items():
                    value = value.replace(key, str(label))
                return value
            if isinstance(value, list):
                return [readable(item) for item in value]
            if isinstance(value, Mapping):
                return {str(readable(key)): readable(item) for key, item in value.items() if not str(key).endswith(("_sha256", "_fingerprint", "_digest"))}
            return value

        for table_name, raw_rows in fit["tables"].items():
            name = STAT_NAMES.get(table_name)
            if name is None:
                continue
            for raw_row in raw_rows:
                row: dict[str, Any] = {"simulation_run_id": measurement["run_id"], "analysis_number": f"Analysis {len(seen)}"}
                for key, value in raw_row.items():
                    if key in {"run_id", "table_schema", "analysis_id", "scope_id"} or key.endswith(("_sha256", "_fingerprint", "_digest")):
                        continue
                    if key == "observation_id":
                        if value not in source.observation_sources:
                            raise ValueError("Statistical sample contains an unknown observation.")
                        shared = source.shared[source.observation_sources[value]]
                        row.update({k: shared[k] for k in (*TASK_KEYS, "agent_type")})
                    elif key == "agent_id":
                        row[key] = str(value)
                    elif key == "agent_type_id":
                        row["agent_type"] = type_labels[value]
                    elif key == "action_space_id":
                        row["outcome_scope"] = outcome_scope(value)
                    elif key == "model_id":
                        row["model_number"] = refs[value]
                    elif key == "variable_id":
                        row["variable"] = readable(value)
                    elif key in {"key_predictor_ids", "adjustment_control_ids", "missing_variable_ids"}:
                        row[{"key_predictor_ids": "key_predictors", "adjustment_control_ids": "adjustment_controls", "missing_variable_ids": "missing_variables"}[key]] = readable(value)
                    else:
                        row[key] = readable(value)
                grouped[name].append(row)
    sheets = []
    for name, rows in grouped.items():
        if not rows:
            continue
        sheet = make_sheet(name, rows, "Rows from an already-computed Statistical Testing result. Join analysis_number to Model scopes and model_number to Model specifications; variable references are local to that analysis. No model was fitted during export.", definitions=STAT_DEFINITIONS)
        for i, spec in enumerate(sheet.columns):
            values = [row[spec.name] for row in rows if row.get(spec.name) is not None]
            units = spec.type_and_units
            if values and all(isinstance(value, bool) for value in values):
                units = "Boolean, TRUE/FALSE"
            elif values and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                units = "Numeric value; see definition"
            elif values and all(isinstance(value, (dict, list)) for value in values):
                units = "JSON text"
            sheet.columns[i] = Column(spec.name, spec.definition, units, spec.coding)
        sheets.append(sheet)
    return sheets
