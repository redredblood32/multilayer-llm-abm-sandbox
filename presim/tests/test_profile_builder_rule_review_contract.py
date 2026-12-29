from __future__ import annotations

import copy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.profile_builder.agents.pre_step_rule_designer_agent import (
    PreStepRuleDesignerAgent,
)
from pre_simulation.profile_builder.orchestration.order_scheduler import (
    ORDER_SCHEMA_VERSION,
    ProfileOrderError,
    build_profile_order,
    normalize_profile_order,
)


class _SessionState(dict):
    def __getattr__(self, key: str):
        return self[key]

    def __setattr__(self, key: str, value) -> None:
        self[key] = value


def _contract(name: str, task: str | None = None) -> dict[str, object]:
    task_text = task or f"Review {name}."
    return {
        "template_id": f"{name}_v1",
        "draft": {"task": task_text},
        "compiled_markdown": f"# {name}\n{task_text}",
        "runtime_preview_markdown": f"# {name}\n{task_text}\n\n# Runtime",
    }


def _order() -> dict[str, object]:
    return build_profile_order(
        order_id="O1",
        agent_type="Residents",
        optimizer_input={"population": {"N": 2}},
        viability_contract=_contract("Viability Task"),
        rule_review_contract=_contract("Rule Review Task"),
        builder_contract=_contract("Builder Task"),
        confirmed_pruning_rules=[],
    )


class RuleReviewPromptTests(unittest.TestCase):
    def test_supplied_contract_is_the_rule_designer_task(self) -> None:
        contract = "# Rule Review Task\nOnly reject logically impossible combinations."
        prompt = PreStepRuleDesignerAgent._build_analysis_prompt(
            marginals_csv="variable,value,proportion\nage,18-24,1.0",
            agent_type="Residents",
            rule_review_contract=contract,
        )

        self.assertTrue(prompt.startswith(contract))
        self.assertIn("# Profile Order\nAgent type: Residents", prompt)
        self.assertIn("# Marginals CSV", prompt)
        self.assertNotIn("# Task\nPerform one complete review", prompt)

    def test_missing_contract_preserves_the_legacy_fallback_prompt(self) -> None:
        prompt = PreStepRuleDesignerAgent._build_analysis_prompt(
            marginals_csv="variable,value,proportion\nage,18-24,1.0"
        )

        self.assertIn("# Marginals CSV", prompt)
        self.assertIn("# Task\nPerform one complete review", prompt)
        self.assertNotIn("# Rule Review Task", prompt)

    def test_analyze_rules_sends_the_contract_in_the_llm_prompt(self) -> None:
        agent = object.__new__(PreStepRuleDesignerAgent)
        agent.agent_type = "Residents"
        agent.max_parse_retries = 0
        agent._call_llm = mock.Mock(return_value='{"rules":[]}')

        result = agent.analyze_rules(
            marginals_csv="variable,value,proportion\nage,18-24,1.0",
            rule_review_contract="# Rule Review Task\nUse the authored policy.",
        )

        self.assertEqual(result.rules, [])
        sent_prompt = agent._call_llm.call_args.args[0]
        self.assertIn("# Rule Review Task\nUse the authored policy.", sent_prompt)


class ProfileOrderRuleReviewContractTests(unittest.TestCase):
    def test_order_round_trip_retains_rule_review_contract(self) -> None:
        order = _order()

        normalized = normalize_profile_order(copy.deepcopy(order))

        self.assertEqual(normalized["schema_version"], ORDER_SCHEMA_VERSION)
        self.assertEqual(
            normalized["requirements"]["rule_review_contract"],
            order["requirements"]["rule_review_contract"],
        )

    def test_missing_rule_review_contract_is_rejected(self) -> None:
        order = _order()
        del order["requirements"]["rule_review_contract"]

        with self.assertRaisesRegex(
            ProfileOrderError,
            "requirements.rule_review_contract must be a JSON object",
        ):
            normalize_profile_order(order)

    def test_empty_rule_review_contract_is_rejected(self) -> None:
        order = _order()
        order["requirements"]["rule_review_contract"]["compiled_markdown"] = " "

        with self.assertRaisesRegex(
            ProfileOrderError,
            "requirements.rule_review_contract.compiled_markdown must be non-empty",
        ):
            normalize_profile_order(order)


class ProfileBuilderRuleReviewUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from pre_simulation.profile_builder import ui

        cls.ui = ui

    def _initialized_state(self) -> _SessionState:
        state = _SessionState()
        with mock.patch.object(self.ui.st, "session_state", state):
            self.ui.ensure_profile_ui_session_state()
        return state

    def test_rule_review_and_viability_unlocks_preserve_builder_contract(self) -> None:
        state = self._initialized_state()
        builder_payload = _contract("Builder Task")
        state.update(
            builder_contract_locked=True,
            builder_contract_locked_payload=builder_payload,
            viability_contract_locked=True,
            viability_contract_locked_payload=_contract("Viability Task"),
            rule_review_contract_locked=True,
            rule_review_contract_locked_payload=_contract("Rule Review Task"),
            rule_designer_analyzed=True,
            rule_designer_confirmed=True,
        )

        with mock.patch.object(self.ui.st, "session_state", state):
            self.ui._unlock_viability_contract()
            self.assertTrue(state.builder_contract_locked)
            self.assertEqual(state.builder_contract_locked_payload, builder_payload)
            self.assertTrue(state.rule_review_contract_locked)

            state.viability_contract_locked = True
            state.viability_contract_locked_payload = _contract("Viability Task")
            state.rule_designer_analyzed = True
            state.rule_designer_confirmed = True
            self.ui._unlock_rule_review_contract()

        self.assertTrue(state.builder_contract_locked)
        self.assertEqual(state.builder_contract_locked_payload, builder_payload)
        self.assertTrue(state.viability_contract_locked)
        self.assertFalse(state.rule_designer_analyzed)
        self.assertFalse(state.rule_designer_confirmed)

    def test_direct_rule_analysis_requires_locked_rule_review_contract(self) -> None:
        state = self._initialized_state()
        state.optimizer_locked = True
        state.rule_designer_llm_locked = True
        state.rule_review_contract_locked = False

        with mock.patch.object(self.ui.st, "session_state", state):
            self.ui._run_rule_designer_analysis()

        self.assertEqual(
            state.rule_designer_error,
            "Lock the Rule-review contract before analyzing rules.",
        )
        self.assertFalse(state.rule_designer_analyzed)

    def test_order_save_boundary_requires_locked_rule_review_contract(self) -> None:
        state = self._initialized_state()
        state.update(
            optimizer_locked=True,
            viability_contract_locked=True,
            rule_review_contract_locked=False,
            builder_contract_locked=True,
            rule_designer_confirmed=True,
        )

        with mock.patch.object(self.ui.st, "session_state", state):
            with self.assertRaisesRegex(
                ProfileOrderError,
                "Lock the Rule-review contract before saving an order",
            ):
                self.ui._current_profile_order(order_id="O1")

    def test_hydration_restores_nested_tasks_for_all_contracts(self) -> None:
        state = self._initialized_state()
        order = _order()
        order["requirements"]["viability_contract"]["draft"]["task"] = "Viability draft"
        order["requirements"]["rule_review_contract"]["draft"]["task"] = "Review draft"
        order["requirements"]["builder_contract"]["draft"]["task"] = "Builder draft"
        state.profile_orders = [order]
        config = SimpleNamespace(population=SimpleNamespace(N=2, variables=()))

        with (
            mock.patch.object(self.ui.st, "session_state", state),
            mock.patch.object(self.ui, "process", return_value=config),
            mock.patch.object(
                self.ui, "parse_predefined_pruning_rules", return_value=[]
            ),
            mock.patch.object(self.ui, "simulate_predefined_pruning_rules"),
        ):
            self.ui._hydrate_profile_order("O1")

        self.assertEqual(state.viability_contract_task, "Viability draft")
        self.assertEqual(state.rule_review_contract_task, "Review draft")
        self.assertEqual(state.builder_contract_task, "Builder draft")

    def test_hydration_supports_legacy_top_level_tasks(self) -> None:
        state = self._initialized_state()
        order = _order()
        for key, task in (
            ("viability_contract", "Legacy viability"),
            ("rule_review_contract", "Legacy review"),
            ("builder_contract", "Legacy builder"),
        ):
            contract = order["requirements"][key]
            contract["draft"] = {}
            contract["task"] = task
        state.profile_orders = [order]
        config = SimpleNamespace(population=SimpleNamespace(N=2, variables=()))

        with (
            mock.patch.object(self.ui.st, "session_state", state),
            mock.patch.object(self.ui, "process", return_value=config),
            mock.patch.object(
                self.ui, "parse_predefined_pruning_rules", return_value=[]
            ),
            mock.patch.object(self.ui, "simulate_predefined_pruning_rules"),
        ):
            self.ui._hydrate_profile_order("O1")

        self.assertEqual(state.viability_contract_task, "Legacy viability")
        self.assertEqual(state.rule_review_contract_task, "Legacy review")
        self.assertEqual(state.builder_contract_task, "Legacy builder")

    def test_contract_section_renders_three_peer_editors_and_analysis(self) -> None:
        state = self._initialized_state()
        state.optimizer_locked = True
        columns = [nullcontext(), nullcontext(), nullcontext()]

        with (
            mock.patch.object(self.ui.st, "session_state", state),
            mock.patch.object(self.ui.st, "header"),
            mock.patch.object(self.ui.st, "subheader"),
            mock.patch.object(self.ui.st, "columns", return_value=columns) as st_columns,
            mock.patch.object(self.ui, "_render_rule_review_contract_editor") as review,
            mock.patch.object(self.ui, "_render_viability_contract_editor") as viability,
            mock.patch.object(self.ui, "_render_builder_contract_editor") as builder,
            mock.patch.object(self.ui, "_render_rule_designer_analysis_block") as analysis,
        ):
            self.ui.render_viability_contract_section()

        st_columns.assert_called_once_with(3)
        review.assert_called_once_with()
        viability.assert_called_once_with()
        builder.assert_called_once_with()
        analysis.assert_called_once_with()
        self.assertFalse(hasattr(self.ui, "render_builder_contract_section"))


if __name__ == "__main__":
    unittest.main()
