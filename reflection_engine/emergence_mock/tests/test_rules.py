"""Rules preview contract, independent of the distillation implementation."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest

from dashboard import data
from dashboard.views.rules import export_response, payload

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class RulePreview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = data.rules_for(data.source_signature(FIXTURES / "rules_preview.json"))

    def test_run_binding_and_browser_boundary(self):
        self.assertIsNone(data.rules_for(data.source_signature(FIXTURES / "tiny_artifact.json")))
        self.assertEqual(self.result["schema"], "reflection_rule_distillation_result.v1")
        card = deepcopy(self.result["cards"][0])
        card["answers"] = [{"answer_id": "private-answer"}]
        card["tests"]["profile"]["null_scores"] = ["private-shuffles"]
        card["tests"]["alignment"] = {"detail": "private-alignment"}
        for view in payload(self.result | {"cards": [card]})["cards"]:
            encoded = json.dumps(view)
            for field in ("private-", "decision_functions", "analysis_by_cohort"):
                self.assertNotIn(field, encoded)
            self.assertLess(len(encoded.encode()), 20_000)

    def test_tags_and_raw_relations(self):
        verdicts, flags = set(), set()
        for card in self.result["cards"]:
            self.assertEqual(card["schema"], "reflection_rule_card.v1")
            flags.update(card["flags"])
            for role, key in (("input_rule", "input_rule"), ("chain_rule", "chain_beyond_length")):
                verdict = card["evidence"][key]
                verdicts.add(verdict)
                rule = card[role]
                if rule is None:
                    self.assertEqual(verdict, "not_testable")
                    self.assertTrue(card["evidence"]["reasons"])
                    continue
                checks = card["checks"][role]
                failed = any(c["kind"] == "main" and c["status"] == "fail" for c in checks)
                weak = sum(c["kind"] != "note" and c["status"] in ("part", "fail") for c in checks)
                self.assertEqual(verdict, "not_supported" if failed or weak >= 2 else "candidate" if weak else "credited")
                totals = Counter()
                for leaf in rule["leaves"]:
                    totals.update(leaf["counts"])
                    self.assertEqual(sum(leaf["counts"].values()), leaf["n"])
                self.assertEqual(dict(totals), card["sample"]["option_counts"])
                if rule["size"] == 0:
                    self.assertIsNone(rule["headline"])
                    continue
                h = rule["headline"]
                leaf = rule["leaves"][h["leaf"]]
                self.assertTrue(leaf["if"])
                observed = leaf["counts"][h["option"]]
                self.assertEqual(leaf["n"], h["n"])
                self.assertAlmostEqual(observed / h["n"], h["share"])
                self.assertEqual(h["others_n"], sum(totals.values()) - leaf["n"])
                self.assertAlmostEqual((totals[h["option"]] - observed) / h["others_n"], h["others_share"])
        self.assertEqual(verdicts, {"not_testable", "not_supported", "candidate", "credited"})
        self.assertEqual(flags, {"post_choice_possible", "selection", "unstable_rule", "stale",
                                 "extrapolation", "narrowed_options", "routed_cohort"})

    def test_export_delivers_only_stored_credited_inputs_of_selected_type(self):
        event = dict(action="export", run_id=self.result["run_id"], agent_type="Citizen", nonce="one")
        response = export_response(self.result, event)
        exported = json.loads(response["text"])
        self.assertEqual(exported, self.result["decision_functions"])
        expected = {c["decision"]["cohort"]["cohort_id"] for c in self.result["cards"]
                    if c["decision"]["agent_type"] == "Citizen" and c["evidence"]["input_rule"] == "credited"}
        self.assertEqual({f["source"]["card"] for f in exported}, expected)
        for f in exported:
            self.assertEqual(f["schema"], "reflection_decision_function.v1")
            self.assertEqual(f["source"]["run_id"], event["run_id"])
            self.assertTrue(f["inputs"] and f["valid_range"])
            for leaf in f["leaves"]:
                self.assertAlmostEqual(sum(leaf["p"]), 1)
                self.assertEqual(len(leaf["p"]), len(f["options"]))
        self.assertIsNone(export_response(self.result, event | {"agent_type": "Responder"}))
        self.assertIsNone(export_response(self.result, event | {"run_id": "other"}))
