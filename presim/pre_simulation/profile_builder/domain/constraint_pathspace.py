"""
constraint_pathspace.py — Sparse exact alive-set runtime for Stage 1.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import math
from typing import Any, TYPE_CHECKING

from .config import Config
from .constraint_pathspace_reference import (
    CacheWarmer as ReferenceCacheWarmer,
    ConstraintPathSpace as ReferenceConstraintPathSpace,
)

if TYPE_CHECKING:
    from .state import PruningRule


_NEG_INF = float("-inf")
_EXPLORATION_EPSILON = 1e-12
_FALSE_NODE_ID = 0
_TRUE_NODE_ID = 1
_mpz = None


def _make_mask(val: int) -> int:
    return int(val)


@dataclass(frozen=True, slots=True)
class _RuleRecord:
    compiled_assignments: tuple[tuple[int, int], ...]
    serialised_assignments: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class PreparedConstraintPathQuery:
    root_node_id: int
    alive_count: int
    has_masses: bool
    weight_signature: tuple[float, ...]
    beta: float
    variable_names: tuple[str, ...]
    variable_domains: tuple[tuple[str, ...], ...]
    node_children: dict[int, tuple[int, ...]]
    node_depth: dict[int, int]
    count_cache: dict[int, int]
    weighted_log_rows: tuple[tuple[float, ...], ...]
    exploration_log_rows: tuple[tuple[float, ...], ...]
    weighted_mass_table: dict[int, float]
    exploration_mass_table: dict[int, float]
    log_weighted_mass_total: float
    log_weighted_mass_sq_total: float
    log_exploration_mass_total: float
    support_counts: dict[tuple[str, str], int] | None = None

    def log_total_weight_mass(self, power: int = 1) -> float:
        if power == 1:
            return self.log_weighted_mass_total
        if power == 2:
            return self.log_weighted_mass_sq_total
        raise ValueError("Prepared query only stores weight masses for powers 1 and 2.")

    def total_weight_mass(self, power: int = 1) -> float:
        log_mass = self.log_total_weight_mass(power=power)
        if log_mass == _NEG_INF:
            return 0.0
        if log_mass >= math.log(float.fromhex("0x1.fffffffffffffp1023")):
            return float("inf")
        return math.exp(log_mass)

    def sample(self, lambda_t: float, rng: Any) -> tuple[str, ...]:
        if not (0.0 <= lambda_t <= 1.0):
            raise ValueError("lambda_t must be between 0 and 1 inclusive.")
        if self.alive_count <= 0:
            raise ValueError("Cannot sample from an empty alive space.")

        current_node_id = self.root_node_id
        current_mass = 1.0
        threshold = float(rng.random()) * current_mass
        current_weighted_log_prefix = 0.0
        current_exploration_log_prefix = 0.0
        selected: list[str] = []

        for depth, domain in enumerate(self.variable_domains):
            if current_node_id in (_FALSE_NODE_ID, _TRUE_NODE_ID):
                raise ValueError("Encountered terminal node before completing the path.")

            variable_name = self.variable_names[depth]
            children = self.node_children[current_node_id]
            choices: list[tuple[str, int, float, float, float]] = []

            for value_index, child_id in enumerate(children):
                if child_id == _FALSE_NODE_ID:
                    continue

                value = domain[value_index]
                branch_mass = 0.0

                if lambda_t < 1.0 and self.log_exploration_mass_total != _NEG_INF:
                    exploration_suffix = self.exploration_mass_table.get(child_id, _NEG_INF)
                    if exploration_suffix != _NEG_INF:
                        branch_log = (
                            current_exploration_log_prefix
                            + self.exploration_log_rows[depth][value_index]
                            + exploration_suffix
                        )
                        branch_mass += (1.0 - lambda_t) * math.exp(
                            branch_log - self.log_exploration_mass_total
                        )

                if lambda_t > 0.0 and self.log_weighted_mass_total != _NEG_INF:
                    weighted_suffix = self.weighted_mass_table.get(child_id, _NEG_INF)
                    if weighted_suffix != _NEG_INF:
                        branch_log = (
                            current_weighted_log_prefix
                            + self.weighted_log_rows[depth][value_index]
                            + weighted_suffix
                        )
                        branch_mass += lambda_t * math.exp(
                            branch_log - self.log_weighted_mass_total
                        )

                if branch_mass <= 0.0:
                    continue

                choices.append(
                    (
                        value,
                        child_id,
                        current_weighted_log_prefix + self.weighted_log_rows[depth][value_index],
                        current_exploration_log_prefix + self.exploration_log_rows[depth][value_index],
                        branch_mass,
                    )
                )

            if not choices:
                raise ValueError("Unable to sample a valid proposal path.")

            total_mass = math.fsum(branch_mass for _, _, _, _, branch_mass in choices)
            if not math.isclose(
                total_mass,
                current_mass,
                rel_tol=0.0,
                abs_tol=1e-12 * max(1.0, current_mass),
            ):
                raise ValueError("Proposal branch masses do not close over the parent mass.")

            cumulative = 0.0
            selected_choice_index: int | None = None
            selected_mass = 0.0
            for idx, (_, _, _, _, branch_mass) in enumerate(choices):
                effective_mass = branch_mass
                if idx == len(choices) - 1:
                    effective_mass = current_mass - cumulative
                next_cumulative = cumulative + effective_mass
                if threshold <= next_cumulative:
                    selected_choice_index = idx
                    selected_mass = effective_mass
                    cumulative = next_cumulative
                    break
                cumulative = next_cumulative

            if selected_choice_index is None:
                raise ValueError("Proposal threshold escaped the parent mass interval.")

            value, current_node_id, current_weighted_log_prefix, current_exploration_log_prefix, _ = choices[
                selected_choice_index
            ]
            mass_before_selected = cumulative - selected_mass

            selected.append(value)
            current_mass = selected_mass

            if depth + 1 < len(self.variable_domains):
                threshold = max(0.0, threshold - mass_before_selected)
                if current_mass > 0.0 and threshold > current_mass:
                    threshold = current_mass

        return tuple(selected)


@dataclass(slots=True)
class ConstraintPathSpace:
    variable_names: tuple[str, ...]
    variable_domains: tuple[tuple[str, ...], ...]
    _domain_lookup: tuple[frozenset[str], ...]
    _variable_depth: dict[str, int]
    _value_to_index: tuple[dict[str, int], ...]
    _target_log_priors: tuple[tuple[float, ...], ...] = field(default_factory=tuple)
    _rules: list[_RuleRecord] = field(default_factory=list)
    exhausted: bool = False
    _node_children: dict[int, tuple[int, ...]] = field(default_factory=dict)
    _node_depth: dict[int, int] = field(default_factory=dict)
    _node_intern: dict[tuple[int, tuple[int, ...]], int] = field(default_factory=dict)
    _universal_node_ids: tuple[int, ...] = field(default_factory=tuple)
    _next_node_id: int = 2
    _root_node_id: int = _TRUE_NODE_ID
    _count_cache: dict[int, int] = field(default_factory=dict)
    _support_cache: dict[tuple[str, str], int] | None = field(default=None)
    _support_cache_version: int = -1
    _mass_cache_store: dict[str, tuple[int, tuple[float, ...], dict[int, float], int, float]] = field(
        default_factory=dict
    )
    _prepare_cache: dict[tuple[int, tuple[float, ...], float, bool], PreparedConstraintPathQuery] = field(
        default_factory=dict
    )
    _structure_version: int = 0

    def __post_init__(self) -> None:
        if not self._node_depth:
            self._node_depth[_FALSE_NODE_ID] = len(self.variable_domains)
            self._node_depth[_TRUE_NODE_ID] = len(self.variable_domains)
        if not self._universal_node_ids:
            self._initialise_universal_diagram()
        if self.exhausted:
            self._root_node_id = _FALSE_NODE_ID

    @classmethod
    def from_config(cls, config: Config) -> ConstraintPathSpace:
        variable_names = tuple(variable_cfg.variable for variable_cfg in config.population.variables)
        variable_domains = tuple(
            tuple(value_cfg.value for value_cfg in variable_cfg.values)
            for variable_cfg in config.population.variables
        )
        target_log_priors = tuple(
            tuple(
                math.log(max(float(value_cfg.target_proportion) + _EXPLORATION_EPSILON, 1e-300))
                for value_cfg in variable_cfg.values
            )
            for variable_cfg in config.population.variables
        )
        return cls(
            variable_names=variable_names,
            variable_domains=variable_domains,
            _domain_lookup=tuple(frozenset(domain) for domain in variable_domains),
            _variable_depth={variable_name: depth for depth, variable_name in enumerate(variable_names)},
            _value_to_index=tuple(
                {value: index for index, value in enumerate(domain)}
                for domain in variable_domains
            ),
            _target_log_priors=target_log_priors,
        )

    @classmethod
    def from_serialized(cls, config: Config, payload: dict[str, Any] | None) -> ConstraintPathSpace:
        space = cls.from_config(config)
        if not payload:
            return space

        exhausted = bool(payload.get("exhausted", False))
        rules_payload = payload.get("rules", [])
        if not isinstance(rules_payload, list):
            raise TypeError("alive_space.rules must be a list.")

        for raw_rule in rules_payload:
            if not isinstance(raw_rule, list):
                raise TypeError("alive_space.rules[] must be a list.")
            assignments = tuple(
                (str(item[0]), str(item[1]))
                for item in raw_rule
                if isinstance(item, list) and len(item) == 2
            )
            normalised = space._normalise_rule_assignments(assignments)
            if normalised is None:
                continue
            space._append_rule(normalised)
        if exhausted:
            space.clear()
        return space

    @classmethod
    def from_explicit_paths(
        cls,
        config: Config,
        paths: Any,
    ) -> ConstraintPathSpace:
        space = cls.from_config(config)
        canonical_paths = [
            tuple(str(value) for value in tuple(path))
            for path in list(paths or [])
        ]
        if not canonical_paths:
            space.clear()
            return space

        root_id = space._build_explicit_node(0, canonical_paths)
        space._root_node_id = root_id
        space.exhausted = root_id == _FALSE_NODE_ID
        space._structure_version += 1
        space._clear_runtime_caches()
        return space

    def to_serializable(self) -> dict[str, Any]:
        return {
            "exhausted": self.exhausted,
            "rules": [
                [[variable_name, value] for variable_name, value in rule.serialised_assignments]
                for rule in self._rules
            ],
        }

    def alive_count(self) -> int:
        if self.exhausted:
            return 0
        return self._count_node(self._root_node_id)

    def is_empty(self) -> bool:
        return self.alive_count() <= 0

    def contains(self, path: tuple[str, ...]) -> bool:
        if self.exhausted:
            return False
        if len(path) != len(self.variable_domains):
            return False

        node_id = self._root_node_id
        for depth, raw_value in enumerate(path):
            value = str(raw_value)
            value_index = self._value_to_index[depth].get(value)
            if value_index is None:
                return False
            if node_id == _FALSE_NODE_ID:
                return False
            if node_id == _TRUE_NODE_ID:
                return False
            node_id = self._node_children[node_id][value_index]

        return node_id == _TRUE_NODE_ID

    def discard_path(self, path: tuple[str, ...]) -> None:
        canonical = tuple(str(value) for value in path)
        if not self.contains(canonical):
            return
        assignments = tuple(zip(self.variable_names, canonical))
        self._append_rule(assignments)

    def apply_rule(self, rule: "PruningRule") -> None:
        if self.exhausted:
            return
        normalised = self._normalise_rule_assignments(rule.assignments)
        if normalised is None:
            return
        self._append_rule(normalised)

    def clear(self) -> None:
        self.exhausted = True
        self._root_node_id = _FALSE_NODE_ID
        self._structure_version += 1
        self._clear_runtime_caches()

    def prepare(
        self,
        value_weights: dict[tuple[str, str], float] | None,
        *,
        beta: float = 0.0,
        need_support: bool = False,
        need_masses: bool = True,
    ) -> PreparedConstraintPathQuery:
        if not (0.0 <= beta <= 1.0):
            raise ValueError("beta must be between 0 and 1 inclusive.")

        weight_signature: tuple[float, ...] = tuple()
        weight_rows: tuple[tuple[float, ...], ...] = tuple()
        if need_masses:
            weight_rows, weight_signature = self._build_weight_rows(value_weights)
        cache_key = (
            self._root_node_id,
            weight_signature,
            float(beta),
            bool(need_support),
            bool(need_masses),
        )
        cached_query = self._prepare_cache.get(cache_key)
        if cached_query is not None:
            return cached_query

        if need_masses:
            weighted_sq_rows = tuple(
                tuple(log_weight * 2.0 for log_weight in row)
                for row in weight_rows
            )
            exploration_rows = self._build_exploration_log_rows(beta)

            weighted_mass_table, log_weighted_mass_total = self._get_or_compute_mass_table(
                "w1",
                weight_signature,
                weight_rows,
            )
            weighted_sq_signature = tuple(log_weight * 2.0 for log_weight in weight_signature)
            _, log_weighted_mass_sq_total = self._get_or_compute_mass_table(
                "w2",
                weighted_sq_signature,
                weighted_sq_rows,
            )
            exploration_signature = tuple(log_weight for row in exploration_rows for log_weight in row)
            exploration_mass_table, log_exploration_mass_total = self._get_or_compute_mass_table(
                f"explore:{beta:.12f}",
                exploration_signature,
                exploration_rows,
            )
        else:
            exploration_rows = tuple()
            weighted_mass_table = {}
            exploration_mass_table = {}
            log_weighted_mass_total = _NEG_INF
            log_weighted_mass_sq_total = _NEG_INF
            log_exploration_mass_total = _NEG_INF

        support_counts = self.compute_support_counts() if need_support else None

        prepared = PreparedConstraintPathQuery(
            root_node_id=self._root_node_id,
            alive_count=self.alive_count(),
            has_masses=bool(need_masses),
            weight_signature=weight_signature,
            beta=float(beta),
            variable_names=self.variable_names,
            variable_domains=self.variable_domains,
            node_children=self._node_children,
            node_depth=self._node_depth,
            count_cache=self._count_cache,
            weighted_log_rows=weight_rows,
            exploration_log_rows=exploration_rows,
            weighted_mass_table=weighted_mass_table,
            exploration_mass_table=exploration_mass_table,
            log_weighted_mass_total=log_weighted_mass_total,
            log_weighted_mass_sq_total=log_weighted_mass_sq_total,
            log_exploration_mass_total=log_exploration_mass_total,
            support_counts=support_counts,
        )
        self._prepare_cache[cache_key] = prepared
        return prepared

    def compute_support_counts(self) -> dict[tuple[str, str], int]:
        version = self._structure_version
        if (
            self._support_cache is not None
            and self._support_cache_version == version
            and not self.exhausted
        ):
            return dict(self._support_cache)

        support_counts: dict[tuple[str, str], int] = {
            (variable_name, value): 0
            for variable_name, domain in zip(self.variable_names, self.variable_domains)
            for value in domain
        }
        if self.exhausted:
            self._support_cache = support_counts
            self._support_cache_version = version
            return support_counts

        forward: dict[int, int] = {self._root_node_id: 1}
        for depth, domain in enumerate(self.variable_domains):
            next_forward: dict[int, int] = defaultdict(int)
            variable_name = self.variable_names[depth]
            for node_id, prefix_count in list(forward.items()):
                if prefix_count <= 0 or node_id in (_FALSE_NODE_ID, _TRUE_NODE_ID):
                    continue
                children = self._node_children[node_id]
                for value_index, child_id in enumerate(children):
                    suffix_count = self._count_node(child_id)
                    if suffix_count <= 0:
                        continue
                    support_counts[(variable_name, domain[value_index])] += prefix_count * suffix_count
                    if child_id not in (_FALSE_NODE_ID, _TRUE_NODE_ID):
                        next_forward[child_id] += prefix_count
            forward = next_forward

        self._support_cache = dict(support_counts)
        self._support_cache_version = version
        return support_counts

    def total_weight_mass(self, value_weights: dict[tuple[str, str], float], power: int = 1) -> float:
        return self.prepare(value_weights, beta=0.0, need_support=False).total_weight_mass(power=power)

    def log_total_weight_mass(
        self,
        value_weights: dict[tuple[str, str], float],
        *,
        power: int = 1,
    ) -> float:
        return self.prepare(value_weights, beta=0.0, need_support=False).log_total_weight_mass(power=power)

    def sample_proposal(
        self,
        lambda_t: float,
        value_weights: dict[tuple[str, str], float],
        rng: Any,
        *,
        beta: float = 0.0,
    ) -> tuple[str, ...]:
        return self.prepare(value_weights, beta=beta, need_support=False).sample(lambda_t, rng)

    def __len__(self) -> int:
        return self.alive_count()

    def __bool__(self) -> bool:
        return not self.is_empty()

    def __contains__(self, path: object) -> bool:
        if not isinstance(path, tuple):
            return False
        return self.contains(tuple(str(value) for value in path))

    @property
    def _mass_cache_version(self) -> int:
        return self._structure_version

    @property
    def _root_active_rule_ids(self) -> tuple[int, ...]:
        return (self._root_node_id,)

    def _matches_any_rule(self, path: tuple[str, ...]) -> bool:
        if len(path) != len(self.variable_domains):
            return False
        for depth, raw_value in enumerate(path):
            if str(raw_value) not in self._domain_lookup[depth]:
                return False
        return not self.contains(path)

    def _coerce_node_id(self, active_rule_ids: int | tuple[int, ...]) -> int:
        if isinstance(active_rule_ids, int):
            return active_rule_ids
        if not active_rule_ids:
            return _FALSE_NODE_ID
        if len(active_rule_ids) != 1:
            raise ValueError("Sparse backend compatibility path expects a single node id.")
        return int(active_rule_ids[0])

    def _transition(
        self,
        active_rule_ids: int | tuple[int, ...],
        depth: int,
        value: str,
    ) -> tuple[int, ...] | None:
        node_id = self._coerce_node_id(active_rule_ids)
        value_index = self._value_to_index[depth].get(str(value))
        if value_index is None:
            return None
        if node_id in (_FALSE_NODE_ID, _TRUE_NODE_ID):
            return None
        child_id = self._node_children[node_id][value_index]
        if child_id == _FALSE_NODE_ID:
            return None
        return (child_id,)

    def _count_state(self, depth: int, active_rule_ids: int | tuple[int, ...]) -> int:
        del depth
        return self._count_node(self._coerce_node_id(active_rule_ids))

    def _build_log_weights(
        self,
        value_weights: dict[tuple[str, str], float],
        *,
        power: int,
    ) -> dict[tuple[str, str], float]:
        return {
            (variable_name, value): math.log(max(float(value_weights.get((variable_name, value), 1.0)), 1e-300))
            * float(power)
            for variable_name, domain in zip(self.variable_names, self.variable_domains)
            for value in domain
        }

    def _build_free_suffix_log_masses(
        self,
        log_weights: dict[tuple[str, str], float],
    ) -> tuple[float, ...]:
        output = [_NEG_INF] * (len(self.variable_domains) + 1)
        output[len(self.variable_domains)] = 0.0
        running = 0.0
        for depth in range(len(self.variable_domains) - 1, -1, -1):
            variable_name = self.variable_names[depth]
            branch_terms = [
                log_weights[(variable_name, value)]
                for value in self.variable_domains[depth]
            ]
            running += _logsumexp(branch_terms)
            output[depth] = running
        return tuple(output)

    def _log_mass_state(
        self,
        depth: int,
        active_rule_ids: int | tuple[int, ...],
        log_weights: dict[tuple[str, str], float],
        free_suffix_log_masses: tuple[float, ...],
        mass_cache: dict[tuple[int, tuple[int, ...]], float],
    ) -> float:
        node_ids = active_rule_ids if isinstance(active_rule_ids, tuple) else (int(active_rule_ids),)
        cache_key = (depth, node_ids)
        cached = mass_cache.get(cache_key)
        if cached is not None:
            return cached

        node_id = self._coerce_node_id(active_rule_ids)
        result = self._log_mass_node(node_id, log_weights, free_suffix_log_masses, {})
        mass_cache[cache_key] = result
        return result

    def _initialise_universal_diagram(self) -> None:
        universal_nodes = [_TRUE_NODE_ID] * (len(self.variable_domains) + 1)
        for depth in range(len(self.variable_domains) - 1, -1, -1):
            child_id = universal_nodes[depth + 1]
            universal_nodes[depth] = self._intern_node(
                depth,
                tuple(child_id for _ in self.variable_domains[depth]),
            )
        self._universal_node_ids = tuple(universal_nodes)
        self._root_node_id = self._universal_node_ids[0]

    def _build_explicit_node(self, depth: int, paths: list[tuple[str, ...]]) -> int:
        if not paths:
            return _FALSE_NODE_ID
        if depth >= len(self.variable_domains):
            return _TRUE_NODE_ID

        grouped: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for path in paths:
            if len(path) != len(self.variable_domains):
                continue
            value = str(path[depth])
            if value not in self._domain_lookup[depth]:
                continue
            grouped[value].append(path)

        children = tuple(
            self._build_explicit_node(depth + 1, grouped.get(value, []))
            for value in self.variable_domains[depth]
        )
        return self._intern_node(depth, children)

    def _normalise_rule_assignments(
        self,
        assignments: tuple[tuple[str, str], ...],
    ) -> tuple[tuple[str, str], ...] | None:
        if not assignments:
            return None

        assignment_map: dict[str, str] = {}
        for variable_name, value in assignments:
            variable_text = str(variable_name)
            if variable_text in assignment_map:
                return None
            assignment_map[variable_text] = str(value)

        normalised: list[tuple[str, str]] = []
        seen_variables: set[str] = set()
        for depth, variable_name in enumerate(self.variable_names):
            if variable_name not in assignment_map:
                continue
            value = assignment_map[variable_name]
            if value not in self._domain_lookup[depth]:
                return None
            normalised.append((variable_name, value))
            seen_variables.add(variable_name)

        if len(seen_variables) != len(assignment_map):
            return None
        if not normalised:
            return None
        return tuple(normalised)

    def _compile_assignments(
        self,
        assignments: tuple[tuple[str, str], ...],
    ) -> tuple[tuple[int, int], ...]:
        return tuple(
            (self._variable_depth[variable_name], self._value_to_index[self._variable_depth[variable_name]][value])
            for variable_name, value in assignments
        )

    def _append_rule(self, assignments: tuple[tuple[str, str], ...]) -> None:
        compiled_assignments = self._compile_assignments(assignments)
        self._rules.append(
            _RuleRecord(
                compiled_assignments=compiled_assignments,
                serialised_assignments=tuple(assignments),
            )
        )
        self._root_node_id = self._subtract_cube(self._root_node_id, compiled_assignments, 0, {})
        self.exhausted = self._root_node_id == _FALSE_NODE_ID
        self._structure_version += 1
        self._clear_runtime_caches()

    def _subtract_cube(
        self,
        node_id: int,
        compiled_assignments: tuple[tuple[int, int], ...],
        assignment_index: int,
        memo: dict[tuple[int, int], int],
    ) -> int:
        if node_id == _FALSE_NODE_ID:
            return _FALSE_NODE_ID
        if assignment_index >= len(compiled_assignments):
            return _FALSE_NODE_ID

        key = (node_id, assignment_index)
        cached = memo.get(key)
        if cached is not None:
            return cached

        if node_id == _TRUE_NODE_ID:
            result = _FALSE_NODE_ID if assignment_index >= len(compiled_assignments) else _TRUE_NODE_ID
            memo[key] = result
            return result

        depth = self._node_depth[node_id]
        next_depth, next_value_index = compiled_assignments[assignment_index]
        children = self._node_children[node_id]

        if next_depth == depth:
            new_children = list(children)
            new_children[next_value_index] = self._subtract_cube(
                children[next_value_index],
                compiled_assignments,
                assignment_index + 1,
                memo,
            )
            result = self._intern_node(depth, tuple(new_children))
        else:
            new_children = tuple(
                self._subtract_cube(child_id, compiled_assignments, assignment_index, memo)
                for child_id in children
            )
            result = self._intern_node(depth, new_children)

        memo[key] = result
        return result

    def _intern_node(self, depth: int, children: tuple[int, ...]) -> int:
        if all(child_id == _FALSE_NODE_ID for child_id in children):
            return _FALSE_NODE_ID

        key = (depth, children)
        cached = self._node_intern.get(key)
        if cached is not None:
            return cached

        node_id = self._next_node_id
        self._next_node_id += 1
        self._node_intern[key] = node_id
        self._node_depth[node_id] = depth
        self._node_children[node_id] = children
        return node_id

    def _count_node(self, node_id: int) -> int:
        if node_id == _FALSE_NODE_ID:
            return 0
        if node_id == _TRUE_NODE_ID:
            return 1

        cached = self._count_cache.get(node_id)
        if cached is not None:
            return cached

        total = 0
        for child_id in self._node_children[node_id]:
            total += self._count_node(child_id)
        self._count_cache[node_id] = total
        return total

    def _build_weight_rows(
        self,
        value_weights: dict[tuple[str, str], float] | None,
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
        rows: list[tuple[float, ...]] = []
        signature: list[float] = []
        for depth, domain in enumerate(self.variable_domains):
            variable_name = self.variable_names[depth]
            row: list[float] = []
            for value in domain:
                weight = 1.0
                if value_weights is not None:
                    weight = float(value_weights.get((variable_name, value), 1.0))
                log_weight = math.log(max(weight, 1e-300))
                row.append(log_weight)
                signature.append(log_weight)
            rows.append(tuple(row))
        return tuple(rows), tuple(signature)

    def _build_exploration_log_rows(self, beta: float) -> tuple[tuple[float, ...], ...]:
        if beta <= 0.0:
            return tuple(
                tuple(0.0 for _ in domain)
                for domain in self.variable_domains
            )
        return tuple(
            tuple(beta * log_prior for log_prior in row)
            for row in self._target_log_priors
        )

    def _get_or_compute_mass_table(
        self,
        cache_label: str,
        signature: tuple[float, ...],
        log_rows: tuple[tuple[float, ...], ...],
    ) -> tuple[dict[int, float], float]:
        cached = self._mass_cache_store.get(cache_label)
        if cached is not None:
            version, cached_signature, cached_table, root_node_id, cached_root = cached
            if (
                version == self._structure_version
                and root_node_id == self._root_node_id
                and cached_signature == signature
            ):
                return cached_table, cached_root

        table: dict[int, float] = {
            _FALSE_NODE_ID: _NEG_INF,
            _TRUE_NODE_ID: 0.0,
        }

        def recurse(node_id: int) -> float:
            cached_value = table.get(node_id)
            if cached_value is not None:
                return cached_value

            depth = self._node_depth[node_id]
            branch_terms: list[float] = []
            for value_index, child_id in enumerate(self._node_children[node_id]):
                suffix_log = recurse(child_id)
                if suffix_log == _NEG_INF:
                    continue
                branch_terms.append(log_rows[depth][value_index] + suffix_log)

            result = _logsumexp(branch_terms)
            table[node_id] = result
            return result

        root_result = recurse(self._root_node_id) if not self.exhausted else _NEG_INF
        self._mass_cache_store[cache_label] = (
            self._structure_version,
            signature,
            table,
            self._root_node_id,
            root_result,
        )
        return table, root_result

    def _log_mass_node(
        self,
        node_id: int,
        log_weights: dict[tuple[str, str], float],
        free_suffix_log_masses: tuple[float, ...],
        cache: dict[int, float],
    ) -> float:
        cached = cache.get(node_id)
        if cached is not None:
            return cached

        if node_id == _FALSE_NODE_ID:
            return _NEG_INF
        if node_id == _TRUE_NODE_ID:
            return 0.0

        depth = self._node_depth[node_id]
        if depth < len(self._universal_node_ids) and node_id == self._universal_node_ids[depth]:
            result = free_suffix_log_masses[depth]
            cache[node_id] = result
            return result

        variable_name = self.variable_names[depth]
        branch_terms: list[float] = []
        for value_index, child_id in enumerate(self._node_children[node_id]):
            suffix_log = self._log_mass_node(
                child_id,
                log_weights,
                free_suffix_log_masses,
                cache,
            )
            if suffix_log == _NEG_INF:
                continue
            branch_terms.append(
                log_weights[(variable_name, self.variable_domains[depth][value_index])] + suffix_log
            )

        result = _logsumexp(branch_terms)
        cache[node_id] = result
        return result

    def _clear_runtime_caches(self) -> None:
        self._support_cache = None
        self._support_cache_version = -1
        self._mass_cache_store.clear()
        self._prepare_cache.clear()


def _logsumexp(values: list[float]) -> float:
    if not values:
        return _NEG_INF
    max_value = max(values)
    if max_value == _NEG_INF:
        return _NEG_INF
    return max_value + math.log(sum(math.exp(value - max_value) for value in values))


class CacheWarmer:
    """Pre-computes the alive-count DP in a background thread."""

    def __init__(self, space: ConstraintPathSpace) -> None:
        self._space = space
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future: Future[int] | None = None

    def warm_after_rule_added(self) -> None:
        if self._future is not None and not self._future.done():
            return
        self._future = self._executor.submit(self._space.alive_count)

    def wait(self) -> None:
        if self._future is not None:
            self._future.result()
            self._future = None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)


__all__ = [
    "CacheWarmer",
    "ConstraintPathSpace",
    "PreparedConstraintPathQuery",
    "ReferenceCacheWarmer",
    "ReferenceConstraintPathSpace",
]
