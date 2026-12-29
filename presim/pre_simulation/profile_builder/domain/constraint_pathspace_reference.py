"""
constraint_pathspace_reference.py — Reference implicit alive-set runtime for Stage 1.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import product
import math
from typing import Any, Callable, TYPE_CHECKING

try:
    from gmpy2 import mpz as _mpz
except ImportError:
    _mpz = None

from .config import Config

if TYPE_CHECKING:
    from .state import PruningRule


_NEG_INF = float("-inf")
_EXPLORATION_EPSILON = 1e-12


def _make_mask(val: int) -> int:
    if _mpz is None:
        return int(val)
    return _mpz(val)


def _is_mask_instance(value: object) -> bool:
    if isinstance(value, int):
        return True
    return _mpz is not None and isinstance(value, _mpz)


@dataclass(slots=True)
class _IndexedRule:
    assignments_by_depth: dict[int, str]
    max_depth: int
    serialised_assignments: tuple[tuple[str, str], ...]
    rule_bit: int


@dataclass(slots=True)
class ConstraintPathSpace:
    variable_names: tuple[str, ...]
    variable_domains: tuple[tuple[str, ...], ...]
    _domain_lookup: tuple[frozenset[str], ...]
    _variable_depth: dict[str, int]
    _target_log_priors: dict[tuple[str, str], float] = field(default_factory=dict)
    _rules: list[_IndexedRule] = field(default_factory=list)
    exhausted: bool = False
    _count_cache: dict[tuple[int, int], int] = field(default_factory=dict)
    _root_active_mask: int = field(default_factory=lambda: _make_mask(0))
    _root_active_rule_ids: tuple[int, ...] = field(default_factory=tuple)
    _suffix_domain_products: tuple[int, ...] = field(default_factory=tuple)
    _support_cache: dict[tuple[str, str], int] | None = field(default=None)
    _support_cache_version: int = -1
    _required_at_depth_mask: dict[int, int] = field(default_factory=dict)
    _required_value_mask: dict[tuple[int, str], int] = field(default_factory=dict)
    _terminal_value_mask: dict[tuple[int, str], int] = field(default_factory=dict)
    _rule_key_to_ids: dict[tuple[tuple[int, str], ...], tuple[int, ...]] = field(default_factory=dict)
    _active_tuple_to_mask_cache: dict[tuple[int, ...], int] = field(default_factory=dict)
    _rule_index: dict[tuple[int, str], set[int]] = field(default_factory=dict)
    _mass_cache_store: dict[str, tuple[int, tuple[float, ...], dict[tuple[int, int], float], tuple[float, ...], float]] = field(
        default_factory=dict
    )
    _mass_cache_version: int = 0

    def __post_init__(self) -> None:
        self._root_active_mask = self._coerce_active_mask(self._root_active_mask)
        self._required_at_depth_mask = {
            depth: self._coerce_active_mask(mask)
            for depth, mask in self._required_at_depth_mask.items()
        }
        self._required_value_mask = {
            key: self._coerce_active_mask(mask)
            for key, mask in self._required_value_mask.items()
        }
        self._terminal_value_mask = {
            key: self._coerce_active_mask(mask)
            for key, mask in self._terminal_value_mask.items()
        }
        self._active_tuple_to_mask_cache = {
            active_rule_ids: self._coerce_active_mask(mask)
            for active_rule_ids, mask in self._active_tuple_to_mask_cache.items()
        }
        self._active_tuple_to_mask_cache.setdefault((), _make_mask(0))
        if self._root_active_rule_ids:
            self._active_tuple_to_mask_cache[self._root_active_rule_ids] = self._root_active_mask

    @classmethod
    def from_config(cls, config: Config) -> ConstraintPathSpace:
        variable_names = tuple(variable_cfg.variable for variable_cfg in config.population.variables)
        variable_domains = tuple(
            tuple(value_cfg.value for value_cfg in variable_cfg.values)
            for variable_cfg in config.population.variables
        )
        target_log_priors = {
            (variable_cfg.variable, value_cfg.value): math.log(
                max(float(value_cfg.target_proportion) + _EXPLORATION_EPSILON, 1e-300)
            )
            for variable_cfg in config.population.variables
            for value_cfg in variable_cfg.values
        }
        suffix_products: list[int] = [1] * (len(variable_domains) + 1)
        running = 1
        for depth in range(len(variable_domains) - 1, -1, -1):
            running *= len(variable_domains[depth])
            suffix_products[depth] = running

        return cls(
            variable_names=variable_names,
            variable_domains=variable_domains,
            _domain_lookup=tuple(frozenset(domain) for domain in variable_domains),
            _variable_depth={variable_name: depth for depth, variable_name in enumerate(variable_names)},
            _target_log_priors=target_log_priors,
            _suffix_domain_products=tuple(suffix_products),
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
        space.exhausted = exhausted
        if exhausted:
            space._clear_caches()
        return space

    @classmethod
    def from_explicit_paths(
        cls,
        config: Config,
        paths: Any,
    ) -> ConstraintPathSpace:
        space = cls.from_config(config)
        allowed_paths = {
            tuple(str(value) for value in tuple(path))
            for path in list(paths or [])
        }
        if not allowed_paths:
            space.clear()
            return space

        for path in product(*space.variable_domains):
            canonical = tuple(str(value) for value in path)
            if canonical not in allowed_paths:
                space.discard_path(canonical)
        return space

    def to_serializable(self) -> dict[str, Any]:
        return {
            "exhausted": self.exhausted,
            "rules": [
                [[variable_name, value] for variable_name, value in indexed_rule.serialised_assignments]
                for indexed_rule in self._rules
            ],
        }

    def alive_count(self) -> int:
        if self.exhausted:
            return 0
        return self._count_state_mask(0, self._root_active_mask)

    def is_empty(self) -> bool:
        return self.alive_count() <= 0

    def contains(self, path: tuple[str, ...]) -> bool:
        if self.exhausted:
            return False
        if len(path) != len(self.variable_domains):
            return False
        active_mask = self._root_active_mask
        for depth, raw_value in enumerate(path):
            value = str(raw_value)
            if value not in self._domain_lookup[depth]:
                return False
            active_mask = self._transition_mask(active_mask, depth, value)
            if active_mask is None:
                return False
        return True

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
        self._clear_caches()

    def compute_support_counts(self) -> dict[tuple[str, str], int]:
        version = len(self._rules)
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

        root_state = (0, self._root_active_mask)
        forward: dict[tuple[int, int], int] = {root_state: 1}

        for depth, domain in enumerate(self.variable_domains):
            next_forward: dict[tuple[int, int], int] = defaultdict(int)
            variable_name = self.variable_names[depth]
            for (state_depth, active_mask), prefix_count in list(forward.items()):
                if prefix_count <= 0 or state_depth != depth:
                    continue
                for value in domain:
                    next_mask = self._transition_mask(active_mask, depth, value)
                    if next_mask is None:
                        continue
                    suffix_count = self._count_state_mask(depth + 1, next_mask)
                    if suffix_count <= 0:
                        continue
                    support_counts[(variable_name, value)] += prefix_count * suffix_count
                    next_forward[(depth + 1, next_mask)] += prefix_count
            forward = next_forward

        self._support_cache = dict(support_counts)
        self._support_cache_version = version
        return support_counts

    def total_weight_mass(self, value_weights: dict[tuple[str, str], float], power: int = 1) -> float:
        log_mass = self._log_total_weight_mass(value_weights, power=power)
        if log_mass == _NEG_INF:
            return 0.0
        if log_mass >= math.log(float.fromhex("0x1.fffffffffffffp1023")):
            return float("inf")
        return math.exp(log_mass)

    def log_total_weight_mass(
        self,
        value_weights: dict[tuple[str, str], float],
        *,
        power: int = 1,
    ) -> float:
        return self._log_total_weight_mass(value_weights, power=power)

    def sample_proposal(
        self,
        lambda_t: float,
        value_weights: dict[tuple[str, str], float],
        rng: Any,
        *,
        beta: float = 0.0,
    ) -> tuple[str, ...]:
        if not (0.0 <= beta <= 1.0):
            raise ValueError("beta must be between 0 and 1 inclusive.")

        if self.alive_count() <= 0:
            raise ValueError("Cannot sample from an empty alive space.")

        current_depth = 0
        current_mask = self._root_active_mask
        current_mass = 1.0
        current_weighted_log_prefix = 0.0
        current_exploration_log_prefix = 0.0
        threshold = float(rng.random()) * current_mass
        selected: list[str] = []

        weighted_log_weights: dict[tuple[str, str], float] = {}
        weighted_free_suffix_log_masses: tuple[float, ...] = tuple()
        weighted_mass_cache: dict[tuple[int, int], float] = {}
        log_total_weight = _NEG_INF
        if lambda_t > 0.0:
            (
                log_total_weight,
                weighted_log_weights,
                weighted_free_suffix_log_masses,
                weighted_mass_cache,
            ) = self._get_or_compute_mass_dp(
                "w1",
                lambda: self._build_log_weights(value_weights, power=1),
            )

        exploration_log_weights: dict[tuple[str, str], float] = {}
        exploration_free_suffix_log_masses: tuple[float, ...] = tuple()
        exploration_mass_cache: dict[tuple[int, int], float] = {}
        log_total_exploration = _NEG_INF
        if lambda_t < 1.0:
            (
                log_total_exploration,
                exploration_log_weights,
                exploration_free_suffix_log_masses,
                exploration_mass_cache,
            ) = self._get_or_compute_mass_dp(
                "explore",
                lambda: self._build_exploration_log_weights(beta),
            )

        while current_depth < len(self.variable_domains):
            variable_name = self.variable_names[current_depth]
            choices: list[tuple[str, int, float, float, float]] = []
            for value in self.variable_domains[current_depth]:
                next_mask = self._transition_mask(current_mask, current_depth, value)
                if next_mask is None:
                    continue
                count_branch = self._count_state_mask(current_depth + 1, next_mask)
                if count_branch <= 0:
                    continue
                proposal_mass = self._proposal_branch_global_mass(
                    depth=current_depth,
                    value=value,
                    next_mask=next_mask,
                    lambda_t=lambda_t,
                    log_total_exploration=log_total_exploration,
                    exploration_log_prefix_weight=current_exploration_log_prefix,
                    exploration_log_weights=exploration_log_weights,
                    exploration_free_suffix_log_masses=exploration_free_suffix_log_masses,
                    exploration_mass_cache=exploration_mass_cache,
                    log_total_weight=log_total_weight,
                    weighted_log_prefix_weight=current_weighted_log_prefix,
                    weighted_log_weights=weighted_log_weights,
                    weighted_free_suffix_log_masses=weighted_free_suffix_log_masses,
                    weighted_mass_cache=weighted_mass_cache,
                )
                if proposal_mass <= 0.0:
                    continue
                next_weighted_log_prefix = current_weighted_log_prefix + weighted_log_weights.get(
                    (variable_name, value),
                    0.0,
                )
                next_exploration_log_prefix = current_exploration_log_prefix + exploration_log_weights.get(
                    (variable_name, value),
                    0.0,
                )
                choices.append(
                    (
                        value,
                        next_mask,
                        next_weighted_log_prefix,
                        next_exploration_log_prefix,
                        proposal_mass,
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
            selected_idx: int | None = None
            selected_mass = 0.0
            for idx, (_, _, _, _, branch_mass) in enumerate(choices):
                effective_mass = branch_mass
                if idx == len(choices) - 1:
                    effective_mass = current_mass - cumulative
                next_cumulative = cumulative + effective_mass
                if threshold <= next_cumulative:
                    selected_idx = idx
                    selected_mass = effective_mass
                    cumulative = next_cumulative
                    break
                cumulative = next_cumulative

            if selected_idx is None:
                raise ValueError("Proposal threshold escaped the parent mass interval.")

            (
                selected_value,
                selected_mask,
                next_weighted_log_prefix,
                next_exploration_log_prefix,
                _,
            ) = choices[selected_idx]
            mass_before_selected = cumulative - selected_mass

            selected.append(selected_value)
            current_depth += 1
            current_mask = selected_mask
            current_mass = selected_mass
            current_weighted_log_prefix = next_weighted_log_prefix
            current_exploration_log_prefix = next_exploration_log_prefix
            if current_depth < len(self.variable_domains):
                threshold = max(0.0, threshold - mass_before_selected)
                if current_mass > 0.0 and threshold > current_mass:
                    threshold = current_mass

        return tuple(selected)

    def __len__(self) -> int:
        return self.alive_count()

    def __bool__(self) -> bool:
        return not self.is_empty()

    def __contains__(self, path: object) -> bool:
        if not isinstance(path, tuple):
            return False
        return self.contains(tuple(str(value) for value in path))

    def _normalise_rule_assignments(
        self,
        assignments: tuple[tuple[str, str], ...],
    ) -> tuple[tuple[str, str], ...] | None:
        if not assignments:
            return None

        assignment_map = {str(variable_name): str(value) for variable_name, value in assignments}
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

    def _append_rule(self, assignments: tuple[tuple[str, str], ...]) -> None:
        indexed_assignments: dict[int, str] = {}
        max_depth = -1
        canonical_key: list[tuple[int, str]] = []
        zero_mask = _make_mask(0)
        for variable_name, value in assignments:
            depth = self._variable_depth[variable_name]
            indexed_assignments[depth] = value
            max_depth = max(max_depth, depth)
            canonical_key.append((depth, value))

        rule_id = len(self._rules)
        rule_bit = _make_mask(1) << rule_id
        self._rules.append(
            _IndexedRule(
                assignments_by_depth=indexed_assignments,
                max_depth=max_depth,
                serialised_assignments=tuple(assignments),
                rule_bit=rule_bit,
            )
        )
        for depth, value in indexed_assignments.items():
            key = (depth, value)
            self._required_at_depth_mask[depth] = self._required_at_depth_mask.get(depth, zero_mask) | rule_bit
            self._required_value_mask[key] = self._required_value_mask.get(key, zero_mask) | rule_bit
            if depth == max_depth:
                self._terminal_value_mask[key] = self._terminal_value_mask.get(key, zero_mask) | rule_bit
            if key not in self._rule_index:
                self._rule_index[key] = set()
            self._rule_index[key].add(rule_id)
        canonical_key_tuple = tuple(sorted(canonical_key))
        existing_ids = self._rule_key_to_ids.get(canonical_key_tuple, ())
        self._rule_key_to_ids[canonical_key_tuple] = existing_ids + (rule_id,)
        self._root_active_mask |= rule_bit
        self._root_active_rule_ids = tuple(range(len(self._rules)))
        self._active_tuple_to_mask_cache[self._root_active_rule_ids] = self._root_active_mask
        self._support_cache = None
        self._mass_cache_store.clear()
        self._mass_cache_version += 1

    def _clear_caches(self) -> None:
        self._count_cache.clear()
        self._support_cache = None
        self._support_cache_version = -1
        self._mass_cache_store.clear()

    def _count_state(self, depth: int, active_rule_ids: int | tuple[int, ...]) -> int:
        return self._count_state_mask(depth, self._coerce_active_mask(active_rule_ids))

    def _count_state_mask(self, depth: int, active_mask: int) -> int:
        if self.exhausted:
            return 0
        if depth >= len(self.variable_domains):
            return 1
        if active_mask == 0:
            return self._suffix_domain_products[depth]

        cache_key = (depth, active_mask)
        cached = self._count_cache.get(cache_key)
        if cached is not None:
            return cached

        total = 0
        for value in self.variable_domains[depth]:
            next_mask = self._transition_mask(active_mask, depth, value)
            if next_mask is None:
                continue
            total += self._count_state_mask(depth + 1, next_mask)

        self._count_cache[cache_key] = total
        return total

    def _transition(
        self,
        active_rule_ids: int | tuple[int, ...],
        depth: int,
        value: str,
    ) -> int | None:
        return self._transition_mask(self._coerce_active_mask(active_rule_ids), depth, value)

    def _transition_mask(
        self,
        active_mask: int,
        depth: int,
        value: str,
    ) -> int | None:
        if self.exhausted:
            return None
        if active_mask == 0:
            return _make_mask(0)

        zero_mask = _make_mask(0)
        required_mask = active_mask & self._required_at_depth_mask.get(depth, zero_mask)
        if required_mask == 0:
            return active_mask

        if active_mask & self._terminal_value_mask.get((depth, value), zero_mask):
            return None

        matching_mask = active_mask & self._required_value_mask.get((depth, value), zero_mask)
        return (active_mask & ~required_mask) | matching_mask

    def _matches_any_rule(self, path: tuple[str, ...]) -> bool:
        if not self._rules:
            return False
        if len(path) != len(self.variable_domains):
            return False

        active_mask = self._root_active_mask
        for depth, raw_value in enumerate(path):
            value = str(raw_value)
            if value not in self._domain_lookup[depth]:
                return False
            active_mask = self._transition_mask(active_mask, depth, value)
            if active_mask is None:
                return True
        return False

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

    def _build_exploration_log_weights(self, beta: float) -> dict[tuple[str, str], float]:
        if beta <= 0.0:
            return {
                key: 0.0
                for key in self._target_log_priors
            }

        return {
            key: beta * base_log_prior
            for key, base_log_prior in self._target_log_priors.items()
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

    def _build_log_weights_key(
        self,
        log_weights: dict[tuple[str, str], float],
    ) -> tuple[float, ...]:
        return tuple(
            log_weights[(variable_name, value)]
            for variable_name, domain in zip(self.variable_names, self.variable_domains)
            for value in domain
        )

    def _get_or_compute_mass_dp(
        self,
        cache_label: str,
        log_weights_builder: Callable[[], dict[tuple[str, str], float]],
    ) -> tuple[float, dict[tuple[str, str], float], tuple[float, ...], dict[tuple[int, int], float]]:
        if self.exhausted:
            return _NEG_INF, {}, tuple(), {}

        log_weights = log_weights_builder()
        log_weights_key = self._build_log_weights_key(log_weights)
        cached_entry = self._mass_cache_store.get(cache_label)
        if cached_entry is not None:
            cached_version, cached_key, mass_cache, free_suffix_log_masses, root_result = cached_entry
            if cached_version == self._mass_cache_version and cached_key == log_weights_key:
                return root_result, log_weights, free_suffix_log_masses, mass_cache

        free_suffix_log_masses = self._build_free_suffix_log_masses(log_weights)
        mass_cache: dict[tuple[int, int], float] = {}
        root_result = self._log_mass_state_mask(
            0,
            self._root_active_mask,
            log_weights,
            free_suffix_log_masses,
            mass_cache,
        )
        self._mass_cache_store[cache_label] = (
            self._mass_cache_version,
            log_weights_key,
            mass_cache,
            free_suffix_log_masses,
            root_result,
        )
        return root_result, log_weights, free_suffix_log_masses, mass_cache

    def _log_total_weight_mass(
        self,
        value_weights: dict[tuple[str, str], float],
        *,
        power: int,
    ) -> float:
        if self.exhausted:
            return _NEG_INF
        root_result, _, _, _ = self._get_or_compute_mass_dp(
            f"w{power}",
            lambda: self._build_log_weights(value_weights, power=power),
        )
        return root_result

    def _log_mass_state(
        self,
        depth: int,
        active_rule_ids: int | tuple[int, ...],
        log_weights: dict[tuple[str, str], float],
        free_suffix_log_masses: tuple[float, ...],
        mass_cache: dict[tuple[int, int], float],
    ) -> float:
        return self._log_mass_state_mask(
            depth,
            self._coerce_active_mask(active_rule_ids),
            log_weights,
            free_suffix_log_masses,
            mass_cache,
        )

    def _log_mass_state_mask(
        self,
        depth: int,
        active_mask: int,
        log_weights: dict[tuple[str, str], float],
        free_suffix_log_masses: tuple[float, ...],
        mass_cache: dict[tuple[int, int], float],
    ) -> float:
        if self.exhausted:
            return _NEG_INF
        if depth >= len(self.variable_domains):
            return 0.0
        if active_mask == 0:
            return free_suffix_log_masses[depth]

        cache_key = (depth, active_mask)
        cached = mass_cache.get(cache_key)
        if cached is not None:
            return cached

        variable_name = self.variable_names[depth]
        branch_terms: list[float] = []
        for value in self.variable_domains[depth]:
            next_mask = self._transition_mask(active_mask, depth, value)
            if next_mask is None:
                continue
            suffix_log = self._log_mass_state_mask(
                depth + 1,
                next_mask,
                log_weights,
                free_suffix_log_masses,
                mass_cache,
            )
            if suffix_log == _NEG_INF:
                continue
            branch_terms.append(log_weights[(variable_name, value)] + suffix_log)

        result = _logsumexp(branch_terms)
        mass_cache[cache_key] = result
        return result

    def _proposal_branch_global_mass(
        self,
        *,
        depth: int,
        value: str,
        next_mask: int,
        lambda_t: float,
        log_total_exploration: float,
        exploration_log_prefix_weight: float,
        exploration_log_weights: dict[tuple[str, str], float],
        exploration_free_suffix_log_masses: tuple[float, ...],
        exploration_mass_cache: dict[tuple[int, int], float],
        log_total_weight: float,
        weighted_log_prefix_weight: float,
        weighted_log_weights: dict[tuple[str, str], float],
        weighted_free_suffix_log_masses: tuple[float, ...],
        weighted_mass_cache: dict[tuple[int, int], float],
    ) -> float:
        exploration_mass = 0.0
        weighted_mass = 0.0
        variable_name = self.variable_names[depth]

        if lambda_t < 1.0 and log_total_exploration != _NEG_INF:
            suffix_log = self._log_mass_state_mask(
                depth + 1,
                next_mask,
                exploration_log_weights,
                exploration_free_suffix_log_masses,
                exploration_mass_cache,
            )
            if suffix_log != _NEG_INF:
                branch_log = (
                    exploration_log_prefix_weight
                    + exploration_log_weights[(variable_name, value)]
                    + suffix_log
                )
                exploration_mass = (1.0 - lambda_t) * math.exp(branch_log - log_total_exploration)

        if lambda_t > 0.0 and log_total_weight != _NEG_INF:
            suffix_log = self._log_mass_state_mask(
                depth + 1,
                next_mask,
                weighted_log_weights,
                weighted_free_suffix_log_masses,
                weighted_mass_cache,
            )
            if suffix_log != _NEG_INF:
                branch_log = (
                    weighted_log_prefix_weight
                    + weighted_log_weights[(variable_name, value)]
                    + suffix_log
                )
                weighted_mass = lambda_t * math.exp(branch_log - log_total_weight)

        return exploration_mass + weighted_mass

    def _coerce_active_mask(self, active_rule_ids: int | tuple[int, ...]) -> int:
        if _is_mask_instance(active_rule_ids):
            return _make_mask(int(active_rule_ids))
        if not active_rule_ids:
            return _make_mask(0)
        cached = self._active_tuple_to_mask_cache.get(active_rule_ids)
        if cached is not None:
            return cached
        mask = _make_mask(0)
        for rule_id in active_rule_ids:
            mask |= _make_mask(1) << int(rule_id)
        self._active_tuple_to_mask_cache[active_rule_ids] = mask
        return mask


def _logsumexp(values: list[float]) -> float:
    if not values:
        return _NEG_INF
    max_value = max(values)
    if max_value == _NEG_INF:
        return _NEG_INF
    return max_value + math.log(sum(math.exp(value - max_value) for value in values))


class CacheWarmer:
    """Pre-computes the count-cache DP in a background thread."""

    def __init__(self, space: ConstraintPathSpace) -> None:
        self._space = space
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future: Future[int] | None = None

    def warm_after_rule_added(self) -> None:
        """Kick off a background traversal from the current root."""
        if self._future is not None and not self._future.done():
            return
        root_mask = self._space._root_active_mask
        self._future = self._executor.submit(self._space._count_state_mask, 0, root_mask)

    def wait(self) -> None:
        """Block until the background warm-up is complete."""
        if self._future is not None:
            self._future.result()
            self._future = None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)


__all__ = ["ConstraintPathSpace", "CacheWarmer"]
