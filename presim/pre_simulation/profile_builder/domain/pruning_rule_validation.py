from __future__ import annotations

from typing import Any

from .category_labels import resolve_category_label


def validate_live_pruning_rule_assignments(
    assignments: tuple[tuple[str, str], ...],
    *,
    context: str,
) -> None:
    if len(assignments) < 2:
        raise ValueError(f"{context} must contain at least two assignments.")


def validate_persisted_rule_shape(
    assignments: tuple[tuple[str, str], ...],
    source_path: tuple[str, ...] | None,
    *,
    context: str,
) -> None:
    if len(assignments) != 1:
        return
    if source_path is not None and len(source_path) <= 1:
        return
    raise ValueError(f"{context} contains an invalid single-assignment pruning rule.")


def parse_predefined_pruning_rules(
    payloads: list[dict[str, Any]],
    config: Any,
) -> list[Any]:
    """Validate designer payloads and return canonical runtime PruningRules."""
    from .state import PruningRule

    variables = list(config.population.variables)
    domains = {
        str(variable.variable): {
            str(value.value) for value in variable.values
        }
        for variable in variables
    }
    variable_order = [str(variable.variable) for variable in variables]
    seen: set[tuple[tuple[str, str], ...]] = set()
    parsed_rules = []

    for rule_index, payload in enumerate(payloads or []):
        if not isinstance(payload, dict):
            raise ValueError(f"Rule {rule_index + 1} must be an object.")
        raw_assignments = payload.get("assignments")
        if not isinstance(raw_assignments, list) or not raw_assignments:
            raise ValueError(f"Rule {rule_index + 1} requires assignments.")
        assignment_map: dict[str, str] = {}
        for item in raw_assignments:
            if not isinstance(item, dict):
                raise ValueError(f"Rule {rule_index + 1} assignments must be objects.")
            variable = item.get("variable")
            value = item.get("value")
            if not isinstance(variable, str) or not isinstance(value, str):
                raise ValueError(
                    f"Rule {rule_index + 1} assignments require string variable/value fields."
                )
            if variable not in domains:
                raise ValueError(f"Rule {rule_index + 1} has unknown variable {variable!r}.")
            resolved_value = resolve_category_label(value, domains[variable])
            if resolved_value is None:
                raise ValueError(
                    f"Rule {rule_index + 1} value {value!r} is not configured for {variable!r}."
                )
            if variable in assignment_map:
                raise ValueError(
                    f"Rule {rule_index + 1} repeats variable {variable!r}."
                )
            assignment_map[variable] = resolved_value

        assignments = tuple(
            (variable, assignment_map[variable])
            for variable in variable_order
            if variable in assignment_map
        )
        validate_live_pruning_rule_assignments(
            assignments, context=f"Pre-run rule {rule_index + 1}"
        )
        reason = payload.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Rule {rule_index + 1} requires a non-empty reason.")
        if assignments in seen:
            continue
        seen.add(assignments)
        parsed_rules.append(PruningRule(
            assignments=assignments,
            source_path=None,
            reason=reason.strip(),
            step_found=0,
        ))
    return parsed_rules


def audit_predefined_pruning_rules(
    rules: list[Any], config: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Apply rules to a fresh path space and report non-blocking support loss."""
    from .constraint_pathspace import ConstraintPathSpace

    space = ConstraintPathSpace.from_config(config)
    rows: list[dict[str, Any]] = []
    for index, rule in enumerate(rules or []):
        before = space.alive_count()
        space.apply_rule(rule)
        after = space.alive_count()
        rows.append({
            "rule_number": index + 1,
            "rule_expression": " AND ".join(
                f"{variable}={value}" for variable, value in rule.assignments
            ),
            "n_constraints": len(rule.assignments),
            "reason": str(rule.reason or ""),
            "paths_removed": before - after,
            "paths_remaining": after,
        })

    if space.alive_count() <= 0:
        raise ValueError("Confirmed rules would exhaust the entire candidate path space.")

    support = space.compute_support_counts()
    unsupported: list[str] = []
    for variable in config.population.variables:
        for value in variable.values:
            has_positive_target = (
                float(getattr(value, "target_proportion", 0.0) or 0.0) > 0.0
                or int(getattr(value, "target_count", 0) or 0) > 0
            )
            key = (str(variable.variable), str(value.value))
            if has_positive_target and int(support.get(key, 0) or 0) <= 0:
                unsupported.append(f"{key[0]}={key[1]}")
    return rows, unsupported


def simulate_predefined_pruning_rules(rules: list[Any], config: Any) -> list[dict[str, Any]]:
    """Compatibility surface returning rows; zero-support targets are allowed."""
    rows, _unsupported = audit_predefined_pruning_rules(rules, config)
    return rows
