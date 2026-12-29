from __future__ import annotations

from dataclasses import dataclass
from typing import Any


VALID_ACTIONS = {"activate", "terminate"}


@dataclass(frozen=True)
class TemporaryExitRule:
    """One ordered researcher-authored temporary-exit row.

    ``condition`` stays opaque text: the Tool Planner evaluates it against
    completed narrated actions, while the runtime owns only the colour gates.
    """

    rule_id: str
    exit_colors: tuple[str, ...]
    return_colors: tuple[str, ...]
    condition: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("TemporaryExitRule.rule_id must be a non-empty string")
        object.__setattr__(self, "rule_id", self.rule_id.strip())
        for field_name in ("exit_colors", "return_colors"):
            value = getattr(self, field_name)
            if not isinstance(value, tuple) or not value:
                raise ValueError(
                    f"TemporaryExitRule.{field_name} must be a non-empty tuple"
                )
            for color in value:
                if not isinstance(color, str) or not color.strip():
                    raise ValueError(
                        f"TemporaryExitRule.{field_name} colours must be "
                        "non-empty strings"
                    )
            object.__setattr__(
                self, field_name, tuple(color.strip().lower() for color in value)
            )
        if not isinstance(self.condition, str) or not self.condition.strip():
            raise ValueError("TemporaryExitRule.condition must be a non-empty string")


@dataclass(frozen=True)
class LifeCycleRule:
    rule_id: str
    target_element_type: str = "agent"
    layer_id: int | None = None
    trigger_color: str | None = None
    budget: int = 1
    reason: str = ""
    action: str = "activate"
    agent_type: str | None = "*"

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("LifeCycleRule.rule_id must be a non-empty string")
        object.__setattr__(self, "rule_id", self.rule_id.strip())
        if self.action not in VALID_ACTIONS:
            raise ValueError(f"LifeCycleRule.action must be one of {VALID_ACTIONS}")
        if not isinstance(self.budget, int) or self.budget < 0:
            raise ValueError("LifeCycleRule.budget must be a non-negative integer")
        if self.agent_type is not None:
            if not isinstance(self.agent_type, str) or not self.agent_type.strip():
                raise ValueError(
                    "LifeCycleRule.agent_type must be '*', a non-empty string, or None"
                )
            object.__setattr__(self, "agent_type", self.agent_type.strip())


def _validate_unique_rule_ids(rules: list[LifeCycleRule]) -> None:
    seen: set[str] = set()
    for position, rule in enumerate(rules, start=1):
        if rule.rule_id in seen:
            raise ValueError(
                "Duplicate lifecycle rule_id after normalization "
                f"at position {position}: {rule.rule_id!r}"
            )
        seen.add(rule.rule_id)


def _validate_unique_temporary_rule_ids(rules: list[TemporaryExitRule]) -> None:
    seen: set[str] = set()
    for position, rule in enumerate(rules, start=1):
        if rule.rule_id in seen:
            raise ValueError(
                "Duplicate temporary-exit rule_id "
                f"at position {position}: {rule.rule_id!r}"
            )
        seen.add(rule.rule_id)


@dataclass
class LifecycleDecision:
    action: str = "none"
    rule_id: str | None = None
    reason: str = ""
    matched_rule_id: str | None = None
    previous_matched_rule_id: str | None = None
    configured_budget: int = 0
    remaining_executions: int = 0
    current_rule_entry_decision_point: int | None = None
    last_execution_decision_point: int | None = None
    lifecycle_status: str = "inactive"
    element_active_for_current_dp: bool = False

    @classmethod
    def none(
        cls,
        *,
        matched_rule_id: str | None,
        previous_matched_rule_id: str | None,
        configured_budget: int,
        remaining_executions: int,
        current_rule_entry_decision_point: int | None,
        last_execution_decision_point: int | None,
        lifecycle_status: str,
        element_active_for_current_dp: bool,
        reason: str = "",
    ) -> "LifecycleDecision":
        return cls(
            action="none",
            rule_id=None,
            reason=reason,
            matched_rule_id=matched_rule_id,
            previous_matched_rule_id=previous_matched_rule_id,
            configured_budget=configured_budget,
            remaining_executions=remaining_executions,
            current_rule_entry_decision_point=current_rule_entry_decision_point,
            last_execution_decision_point=last_execution_decision_point,
            lifecycle_status=lifecycle_status,
            element_active_for_current_dp=element_active_for_current_dp,
        )


@dataclass
class LifecycleConsumption:
    action: str = "none"
    rule_id: str | None = None
    reason: str = ""
    configured_budget: int = 0
    remaining_executions: int = 0
    current_rule_entry_decision_point: int | None = None
    last_execution_decision_point: int | None = None
    lifecycle_status: str = "inactive"
    element_active_for_current_dp: bool = False


class LifeCycleRuntime:
    """
    Deterministic runtime for one lifecycle-managed element.

    A matched rule grants an execution budget to the element when it enters a
    new matched segment. The budget is not consumed at DP boundary. It is
    consumed only after the processor actually runs that element's scheduled
    execution slot.
    """

    def __init__(
        self,
        element_id: Any,
        rules: list[LifeCycleRule] | None = None,
        temporary_rules: list[TemporaryExitRule] | None = None,
    ) -> None:
        self.element_id = element_id
        self.rules = list(rules or [])
        _validate_unique_rule_ids(self.rules)
        self.temporary_rules = list(temporary_rules or [])
        _validate_unique_temporary_rule_ids(self.temporary_rules)

        self.status = "inactive"
        self.terminated = False

        self.current_rule_id: str | None = None
        self.previous_matched_rule_id: str | None = None

        self.configured_budget = 0
        self.remaining_executions = 0
        self.current_rule_entry_decision_point: int | None = None
        self.last_execution_decision_point: int | None = None

        self.element_active_for_current_dp = False
        self.last_trigger_color: str | None = None
        self.last_layer_ids: list[int] = []

        # Temporary-exit hold state. While the hold is active the element is
        # suspended: ordinary activation stays suppressed until a return
        # colour is observed, and permanent termination still outranks it.
        self.temporarily_exited = False
        self.hold_rule_id: str | None = None
        self.hold_exit_color: str | None = None
        self.hold_entry_decision_point: int | None = None
        self.hold_departed_exit_color = False

    def _temporary_rule(self, rule_id: str | None) -> TemporaryExitRule | None:
        if rule_id is None:
            return None
        for rule in self.temporary_rules:
            if rule.rule_id == rule_id:
                return rule
        return None

    def enter_temporary_exit(
        self,
        *,
        rule_id: str,
        decision_point: int | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Suspend the element under one configured temporary-exit rule.

        Any leftover budget from the current activation rule is discarded;
        later DP boundaries matching that rule cannot run it again.
        """
        rule = self._temporary_rule(rule_id)
        if self.terminated:
            return {
                "ok": False,
                "changed": False,
                "status": self.status,
                "reason": "element_terminated",
            }
        if rule is None:
            return {
                "ok": False,
                "changed": False,
                "status": self.status,
                "reason": "unknown_temporary_exit_rule",
            }
        if self.temporarily_exited:
            return {
                "ok": False,
                "changed": False,
                "status": self.status,
                "reason": "already_temporarily_exited",
            }
        if self.last_trigger_color not in rule.exit_colors:
            return {
                "ok": False,
                "changed": False,
                "status": self.status,
                "reason": "temporary_exit_color_not_eligible",
            }

        self.status = "temporarily_exited"
        self.element_active_for_current_dp = False
        self.current_rule_id = None
        self.configured_budget = 0
        self.remaining_executions = 0
        self.current_rule_entry_decision_point = None
        self.previous_matched_rule_id = None

        self.temporarily_exited = True
        self.hold_rule_id = rule.rule_id
        self.hold_exit_color = self.last_trigger_color
        self.hold_entry_decision_point = decision_point
        self.hold_departed_exit_color = False
        return {
            "ok": True,
            "changed": True,
            "status": self.status,
            "reason": reason or f"temporary_exit:{rule.rule_id}",
            "rule_id": rule.rule_id,
            "exit_color": self.hold_exit_color,
            "exit_colors": list(rule.exit_colors),
            "return_colors": list(rule.return_colors),
            "hold_entry_decision_point": decision_point,
        }

    def calculate(
        self,
        snapshot_bundle: dict[str, Any],
        decision_point: int,
    ) -> LifecycleDecision:
        matched_rules = self._matched_rules(snapshot_bundle)
        chosen_rule = self._select_rule(matched_rules)

        if self.terminated:
            terminated_previous = self.previous_matched_rule_id
            self.previous_matched_rule_id = (
                chosen_rule.rule_id if chosen_rule is not None else None
            )
            self.status = "terminated"
            self.element_active_for_current_dp = False
            return LifecycleDecision.none(
                matched_rule_id=self.previous_matched_rule_id,
                previous_matched_rule_id=terminated_previous,
                configured_budget=self.configured_budget,
                remaining_executions=self.remaining_executions,
                current_rule_entry_decision_point=self.current_rule_entry_decision_point,
                last_execution_decision_point=self.last_execution_decision_point,
                lifecycle_status=self.status,
                element_active_for_current_dp=False,
                reason="element_terminated",
            )

        # Permanent termination outranks an active temporary hold and return.
        terminate_rule = (
            chosen_rule
            if chosen_rule is not None and chosen_rule.action == "terminate"
            else None
        )
        released_rule_id: str | None = None
        if self.temporarily_exited and terminate_rule is None:
            hold_rule = self._temporary_rule(self.hold_rule_id)
            trigger_color = self.last_trigger_color
            release = False
            if (
                hold_rule is not None
                and trigger_color is not None
                and (
                    self.hold_entry_decision_point is None
                    or decision_point > self.hold_entry_decision_point
                )
            ):
                if trigger_color != self.hold_exit_color:
                    self.hold_departed_exit_color = True
                if trigger_color in hold_rule.return_colors:
                    release = (
                        self.hold_departed_exit_color
                        if trigger_color == self.hold_exit_color
                        else True
                    )
            if not release:
                # Suppress ordinary activation while waiting for a return
                # colour. Rule/budget tracking stays frozen so the release
                # boundary can re-enter the matching rule as a fresh entry.
                self.status = "temporarily_exited"
                self.element_active_for_current_dp = False
                return LifecycleDecision.none(
                    matched_rule_id=None,
                    previous_matched_rule_id=self.previous_matched_rule_id,
                    configured_budget=0,
                    remaining_executions=0,
                    current_rule_entry_decision_point=None,
                    last_execution_decision_point=self.last_execution_decision_point,
                    lifecycle_status=self.status,
                    element_active_for_current_dp=False,
                    reason=(
                        f"temporary_exit_waiting:{self.hold_rule_id}"
                        if hold_rule is not None
                        else "temporary_exit_waiting"
                    ),
                )
            released_rule_id = self.hold_rule_id
            self.temporarily_exited = False
            self.hold_rule_id = None
            self.hold_exit_color = None
            self.hold_entry_decision_point = None
            self.hold_departed_exit_color = False
            self.status = "inactive"
            self.element_active_for_current_dp = False

        current_rule_id = chosen_rule.rule_id if chosen_rule is not None else None
        previous_rule_id = self.previous_matched_rule_id
        is_entry = current_rule_id is not None and current_rule_id != previous_rule_id

        action = "none"
        reason = ""
        rule_id: str | None = None

        if chosen_rule is None:
            if self.status == "active" or self.element_active_for_current_dp:
                action = "deactivate"
                reason = "segment_ended"
            else:
                reason = "no_matching_rule"
            self.status = "inactive"
            self.element_active_for_current_dp = False
            self.current_rule_id = None
            self.configured_budget = 0
            self.remaining_executions = 0
            self.current_rule_entry_decision_point = None
        elif chosen_rule.action == "terminate":
            action = "terminate"
            reason = chosen_rule.reason or f"rule:{chosen_rule.rule_id}"
            rule_id = chosen_rule.rule_id
            self.status = "terminated"
            self.terminated = True
            self.element_active_for_current_dp = False
            self.current_rule_id = chosen_rule.rule_id
            self.configured_budget = 0
            self.remaining_executions = 0
            self.temporarily_exited = False
            self.hold_rule_id = None
            self.hold_exit_color = None
            self.hold_entry_decision_point = None
            self.hold_departed_exit_color = False
            if is_entry:
                self.current_rule_entry_decision_point = decision_point
        else:
            if is_entry:
                was_active = (
                    self.status == "active" or self.element_active_for_current_dp
                )
                self.current_rule_id = chosen_rule.rule_id
                self.configured_budget = chosen_rule.budget
                self.remaining_executions = chosen_rule.budget
                self.current_rule_entry_decision_point = decision_point
                if chosen_rule.budget > 0:
                    action = "activate"
                    reason = chosen_rule.reason or f"rule:{chosen_rule.rule_id}"
                    rule_id = chosen_rule.rule_id
                    self.status = "active"
                    self.element_active_for_current_dp = True
                else:
                    action = "deactivate" if was_active else "none"
                    reason = (
                        chosen_rule.reason
                        or f"zero_budget:{chosen_rule.rule_id}"
                    )
                    rule_id = chosen_rule.rule_id if was_active else None
                    self.status = "inactive"
                    self.element_active_for_current_dp = False
            else:
                self.current_rule_id = chosen_rule.rule_id
                self.configured_budget = chosen_rule.budget
                if self.remaining_executions > 0:
                    self.status = "active"
                    self.element_active_for_current_dp = True
                    reason = "budget_available"
                else:
                    if self.status == "active" or self.element_active_for_current_dp:
                        action = "deactivate"
                        rule_id = chosen_rule.rule_id
                        reason = chosen_rule.reason or f"budget_exhausted:{chosen_rule.rule_id}"
                    else:
                        reason = "budget_exhausted"
                    self.status = "inactive"
                    self.element_active_for_current_dp = False

        self.previous_matched_rule_id = current_rule_id

        if released_rule_id is not None:
            # Report the release distinctly alongside the ordinary outcome.
            reason = (
                f"temporary_exit_released:{released_rule_id}:{reason}"
                if reason
                else f"temporary_exit_released:{released_rule_id}"
            )

        if action == "none":
            return LifecycleDecision.none(
                matched_rule_id=current_rule_id,
                previous_matched_rule_id=previous_rule_id,
                configured_budget=self.configured_budget,
                remaining_executions=self.remaining_executions,
                current_rule_entry_decision_point=self.current_rule_entry_decision_point,
                last_execution_decision_point=self.last_execution_decision_point,
                lifecycle_status=self.status,
                element_active_for_current_dp=self.element_active_for_current_dp,
                reason=reason,
            )

        return LifecycleDecision(
            action=action,
            rule_id=rule_id,
            reason=reason,
            matched_rule_id=current_rule_id,
            previous_matched_rule_id=previous_rule_id,
            configured_budget=self.configured_budget,
            remaining_executions=self.remaining_executions,
            current_rule_entry_decision_point=self.current_rule_entry_decision_point,
            last_execution_decision_point=self.last_execution_decision_point,
            lifecycle_status=self.status,
            element_active_for_current_dp=self.element_active_for_current_dp,
        )

    def consume_execution(
        self,
        *,
        decision_point: int,
        reason: str = "scheduled_execution_attempt",
    ) -> LifecycleConsumption:
        if self.terminated:
            self.status = "terminated"
            self.element_active_for_current_dp = False
            return LifecycleConsumption(
                action="none",
                rule_id=self.current_rule_id,
                reason="element_terminated",
                configured_budget=self.configured_budget,
                remaining_executions=self.remaining_executions,
                current_rule_entry_decision_point=self.current_rule_entry_decision_point,
                last_execution_decision_point=self.last_execution_decision_point,
                lifecycle_status=self.status,
                element_active_for_current_dp=False,
            )

        if self.temporarily_exited:
            # Fail closed: a held element cannot consume ordinary budget.
            self.status = "temporarily_exited"
            self.element_active_for_current_dp = False
            return LifecycleConsumption(
                action="none",
                rule_id=None,
                reason="temporarily_exited",
                configured_budget=0,
                remaining_executions=0,
                current_rule_entry_decision_point=None,
                last_execution_decision_point=self.last_execution_decision_point,
                lifecycle_status=self.status,
                element_active_for_current_dp=False,
            )

        if self.current_rule_id is None:
            self.status = "inactive"
            self.element_active_for_current_dp = False
            return LifecycleConsumption(
                action="none",
                rule_id=None,
                reason="no_active_rule_budget",
                configured_budget=0,
                remaining_executions=0,
                current_rule_entry_decision_point=None,
                last_execution_decision_point=self.last_execution_decision_point,
                lifecycle_status=self.status,
                element_active_for_current_dp=False,
            )

        if self.remaining_executions <= 0:
            self.status = "inactive"
            self.element_active_for_current_dp = False
            return LifecycleConsumption(
                action="none",
                rule_id=self.current_rule_id,
                reason="budget_exhausted",
                configured_budget=self.configured_budget,
                remaining_executions=self.remaining_executions,
                current_rule_entry_decision_point=self.current_rule_entry_decision_point,
                last_execution_decision_point=self.last_execution_decision_point,
                lifecycle_status=self.status,
                element_active_for_current_dp=False,
            )

        self.remaining_executions -= 1
        self.last_execution_decision_point = decision_point

        if self.remaining_executions <= 0:
            self.status = "inactive"
            self.element_active_for_current_dp = False
            return LifecycleConsumption(
                action="deactivate",
                rule_id=self.current_rule_id,
                reason=reason,
                configured_budget=self.configured_budget,
                remaining_executions=self.remaining_executions,
                current_rule_entry_decision_point=self.current_rule_entry_decision_point,
                last_execution_decision_point=self.last_execution_decision_point,
                lifecycle_status=self.status,
                element_active_for_current_dp=False,
            )

        self.status = "active"
        self.element_active_for_current_dp = True
        return LifecycleConsumption(
            action="none",
            rule_id=self.current_rule_id,
            reason="budget_remaining",
            configured_budget=self.configured_budget,
            remaining_executions=self.remaining_executions,
            current_rule_entry_decision_point=self.current_rule_entry_decision_point,
            last_execution_decision_point=self.last_execution_decision_point,
            lifecycle_status=self.status,
            element_active_for_current_dp=True,
        )

    def activate(self, reason: str = "policy_activation") -> dict[str, Any]:
        if self.terminated:
            return {
                "ok": False,
                "changed": False,
                "status": self.status,
                "reason": "cannot_activate_terminated_element",
            }
        if self.temporarily_exited:
            # A temporary hold outranks ordinary activation requests.
            return {
                "ok": False,
                "changed": False,
                "status": self.status,
                "reason": "cannot_activate_temporarily_exited_element",
            }

        changed = self.status != "active" or not self.element_active_for_current_dp
        self.status = "active"
        self.element_active_for_current_dp = True
        return {
            "ok": True,
            "changed": changed,
            "status": self.status,
            "reason": reason,
        }

    def deactivate(self, reason: str = "policy_deactivation") -> dict[str, Any]:
        if self.terminated:
            return {
                "ok": False,
                "changed": False,
                "status": self.status,
                "reason": "already_terminated",
            }

        changed = self.status != "inactive" or self.element_active_for_current_dp
        self.status = (
            "temporarily_exited" if self.temporarily_exited else "inactive"
        )
        self.element_active_for_current_dp = False
        return {
            "ok": True,
            "changed": changed,
            "status": self.status,
            "reason": reason,
        }

    def terminate(self, reason: str = "policy_termination") -> dict[str, Any]:
        changed = not self.terminated or self.status != "terminated"
        self.status = "terminated"
        self.terminated = True
        self.element_active_for_current_dp = False
        # Permanent termination dissolves any temporary hold.
        self.temporarily_exited = False
        self.hold_rule_id = None
        self.hold_exit_color = None
        self.hold_entry_decision_point = None
        self.hold_departed_exit_color = False
        return {
            "ok": True,
            "changed": changed,
            "status": self.status,
            "reason": reason,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "terminated": self.terminated,
            "temporarily_exited": self.temporarily_exited,
            "hold_rule_id": self.hold_rule_id,
            "hold_exit_color": self.hold_exit_color,
            "hold_entry_decision_point": self.hold_entry_decision_point,
            "hold_departed_exit_color": self.hold_departed_exit_color,
            "currentRuleId": self.current_rule_id,
            "previousMatchedRuleId": self.previous_matched_rule_id,
            "configuredBudget": self.configured_budget,
            "remainingExecutions": self.remaining_executions,
            "currentRuleEntryDecisionPoint": self.current_rule_entry_decision_point,
            "lastExecutionDecisionPoint": self.last_execution_decision_point,
            "elementActiveForCurrentDp": self.element_active_for_current_dp,
            "lastTriggerColor": self.last_trigger_color,
            "lastLayerIds": list(self.last_layer_ids),
        }

    def import_state(self, state: dict[str, Any]) -> None:
        """Restore committed lifecycle runtime state (incl. temporary exits).

        Callers must pass an exact :meth:`export_state` payload; unknown keys
        are rejected so schema drift fails closed instead of silently losing
        budget or temporary-exit state.
        """
        expected = set(self.export_state())
        observed = set(state or {})
        if observed != expected:
            raise ValueError(
                "Lifecycle runtime state schema mismatch: "
                f"missing={sorted(expected - observed)} "
                f"unknown={sorted(observed - expected)}"
            )
        self.status = str(state["status"])
        self.terminated = bool(state["terminated"])
        self.temporarily_exited = bool(state["temporarily_exited"])
        self.hold_rule_id = state["hold_rule_id"]
        self.hold_exit_color = state["hold_exit_color"]
        hold_entry = state["hold_entry_decision_point"]
        self.hold_entry_decision_point = (
            int(hold_entry) if hold_entry is not None else None
        )
        self.hold_departed_exit_color = state["hold_departed_exit_color"]
        self.current_rule_id = state["currentRuleId"]
        self.previous_matched_rule_id = state["previousMatchedRuleId"]
        self.configured_budget = int(state["configuredBudget"] or 0)
        self.remaining_executions = int(state["remainingExecutions"] or 0)
        entry_dp = state["currentRuleEntryDecisionPoint"]
        self.current_rule_entry_decision_point = (
            int(entry_dp) if entry_dp is not None else None
        )
        last_exec = state["lastExecutionDecisionPoint"]
        self.last_execution_decision_point = (
            int(last_exec) if last_exec is not None else None
        )
        self.element_active_for_current_dp = bool(
            state["elementActiveForCurrentDp"]
        )
        trigger = state["lastTriggerColor"]
        self.last_trigger_color = str(trigger) if trigger is not None else None
        self.last_layer_ids = list(state["lastLayerIds"])

    def _select_rule(self, matched_rules: list[LifeCycleRule]) -> LifeCycleRule | None:
        if not matched_rules:
            return None

        for rule in matched_rules:
            if rule.action == "terminate":
                return rule
        return matched_rules[0]

    def _matched_rules(self, snapshot_bundle: dict[str, Any]) -> list[LifeCycleRule]:
        trigger_color = self._extract_trigger_color(snapshot_bundle)
        layer_ids = self._extract_layer_ids(snapshot_bundle)
        element_type = self._extract_element_type(snapshot_bundle)
        agent_type = self._extract_agent_type(snapshot_bundle)

        self.last_trigger_color = trigger_color
        self.last_layer_ids = list(layer_ids)

        matched: list[LifeCycleRule] = []
        for rule in self.rules:
            if rule.target_element_type and rule.target_element_type != element_type:
                continue
            if rule.agent_type != "*" and rule.agent_type != agent_type:
                continue
            if rule.layer_id is not None and rule.layer_id not in layer_ids:
                continue
            if rule.trigger_color is not None and rule.trigger_color != trigger_color:
                continue
            matched.append(rule)
        return matched

    def _extract_element_type(self, snapshot_bundle: dict[str, Any]) -> str:
        element_snapshot = snapshot_bundle.get("element_snapshot", {})
        raw = ""
        if isinstance(element_snapshot, dict):
            raw = str(element_snapshot.get("element_type", "")).strip().lower()
        return raw or "agent"

    def _extract_agent_type(self, snapshot_bundle: dict[str, Any]) -> str | None:
        element_snapshot = snapshot_bundle.get("element_snapshot", {})
        if not isinstance(element_snapshot, dict):
            return None
        raw = element_snapshot.get("agent_type")
        if raw is None or isinstance(raw, bool):
            return None
        normalized = str(raw).strip()
        return normalized or None

    def _extract_trigger_color(self, snapshot_bundle: dict[str, Any]) -> str | None:
        abm_snapshot = snapshot_bundle.get("abm_snapshot")
        element_snapshot = snapshot_bundle.get("element_snapshot", {})

        if not isinstance(abm_snapshot, dict):
            return None

        raw_color = abm_snapshot.get("color")
        if isinstance(raw_color, str) and raw_color.strip():
            return raw_color.strip().lower()

        subgrid_colors = abm_snapshot.get("subgrid_colors")
        if not isinstance(subgrid_colors, dict):
            return None

        subgrid_id = abm_snapshot.get("subgrid")
        if subgrid_id is None and isinstance(element_snapshot, dict):
            subgrid_id = element_snapshot.get("subgrid")

        if subgrid_id in subgrid_colors:
            color = subgrid_colors[subgrid_id]
            if isinstance(color, str) and color.strip():
                return color.strip().lower()

        return None

    def _extract_layer_ids(self, snapshot_bundle: dict[str, Any]) -> list[int]:
        network_snapshot = snapshot_bundle.get("network_snapshot")
        out: list[int] = []

        if not isinstance(network_snapshot, dict):
            return out

        layers = network_snapshot.get("layers", [])
        if not isinstance(layers, list):
            return out

        for layer in layers:
            if not isinstance(layer, dict):
                continue
            if layer.get("present") is False:
                continue

            layer_id = layer.get("layer_id")
            if layer_id is None:
                continue

            try:
                out.append(int(layer_id))
            except (TypeError, ValueError):
                continue

        return out
