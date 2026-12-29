"""Decision rule displays for synthetic designs."""
from copy import deepcopy
import json
from pathlib import Path
import re
import unittest

from dashboard import data
from dashboard.views.rule_card_display import e2, p3, plain_condition
from dashboard.views.rules import export_response, payload

HERE = Path(__file__).resolve()
FIXTURES = HERE.parents[1] / "fixtures"
# Keys whose values are identifiers or tooltips, where raw names are allowed.
RAW_KEYS = {"tip", "family_tip", "task_tip", "id", "key", "option_key", "family", "row", "selected", "run_id",
            "identifiers", "ids", "untested_tip", "test", "color"}
UPPER_SNAKE = re.compile(r"\b[A-Z]{2,}(?:_[A-Z]{2,})+\b")


def strings(value, key=None):
    """Every display string in a payload, skipping identifier and tooltip fields."""
    if key in RAW_KEYS:
        return
    if isinstance(value, str):
        yield key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from strings(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v, key)


class Conditions(unittest.TestCase):
    def test_plain_words_for_cited_items(self):
        self.assertEqual(plain_condition(["presence.SURR:colour=blue", ">", 0.5]), "cite a blue surrounding")
        self.assertEqual(plain_condition(["presence.SURR:colour=blue", "<=", 0.5]), "do not cite a blue surrounding")
        for raw in (["presence.UNKNOWN_THING", ">", 0.5], ["mystery_field", ">", 3]):
            self.assertNotIn("UNKNOWN_THING", plain_condition(raw))
            self.assertNotIn("presence.", plain_condition(raw))


class PooledDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = data.rules_for(data.source_signature(FIXTURES / "rules_preview.json"))

    def pooled(self):
        result = deepcopy(self.result)
        a, b = result["cards"][0], result["cards"][1]
        for card, contacted in ((a, True), (b, False)):
            d = card["decision"]
            d["parent_cohort_id"] = "COH_parent_pool"
            d["decision_points"] = [1, 2]
            d["enabled_values"] = {"agent_type": "Citizen", "contacted_before_decision": contacted}
        return result

    def test_menus_of_one_parent_share_a_row(self):
        view = payload(self.pooled())
        pooled = [r for r in view["rows"] if r["pooled"]]
        self.assertEqual(len(pooled), 1)
        row = pooled[0]
        self.assertTrue(row["key"].startswith("parent:"))
        self.assertTrue(row["label"].startswith("DPs 1, 2"))
        self.assertIn("Pooled design", row["tip"])
        cell = [c for c in view["cards"] if c["row"] == row["key"] and c["family"] == "Citizen"]
        self.assertEqual(len(cell), 2)
        # The two fixture menus also carry different task titles, so the chip names both.
        self.assertEqual({c["sub"].split(" · ")[0] for c in cell}, {"Contacted", "No prior contact"})
        self.assertEqual(len({c["sub"] for c in cell}), 2)
        self.assertEqual(len({r["key"] for r in view["rows"]}), len(view["rows"]))

    def test_fixture_without_new_fields_still_renders(self):
        view = payload(self.result)
        self.assertEqual(view["headline"], "2 robust rules across 5 menus")
        self.assertEqual(view["summary"], "5 fitted · 0 too few per choice · 2 robust")
        siblings = [c for c in view["cards"] if c["row"] == "dp:3"]
        self.assertEqual(len(siblings), 2)
        self.assertTrue(all(c["sub"] for c in siblings))
        for c in view["cards"]:
            if c["status"]["key"] in ("robust", "tentative", "no_rule"):
                self.assertEqual(len(c["rules"]), 2)
                self.assertTrue(c["stats"])

    def test_run_level_export(self):
        event = dict(action="export", run_id=self.result["run_id"], nonce="n")
        response = export_response(self.result, event)
        self.assertEqual(response["name"], f"{self.result['run_id']}-functions.json")
        credited = {c["decision"]["cohort"]["cohort_id"] for c in self.result["cards"]
                    if c["evidence"]["input_rule"] == "credited"}
        self.assertEqual({f["source"]["card"] for f in json.loads(response["text"])}, credited)
        self.assertEqual(payload(self.result)["export"]["count"], len(credited))


class ParallelWorlds(unittest.TestCase):
    """Synthetic within-person result: 24 citizens in Control, T1 and T2; 7 switch to E in T2."""
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((FIXTURES / "rules_worlds_toy.json").read_text())
        cls.view = payload(cls.result)
        cls.card = cls.view["cards"][0]

    def test_one_citizen_column(self):
        self.assertEqual([f["label"] for f in self.view["families"]], ["Citizen"])
        self.assertEqual(len(self.view["cards"]), 1)

    def test_did_choices_differ(self):
        w = self.card["worlds"]
        self.assertEqual(w["summary"], "24 distinct citizens · 3 worlds · 72 answers")
        self.assertEqual([(r["world"], r["text"], r["control"]) for r in w["rows"]],
                         [("Control", "24 of 24", True), ("T1", "24 of 24", False), ("T2", "24 of 24", False)])
        self.assertEqual([o["count"] for o in w["rows"][2]["counts"]], [18, 6])
        pairs = {p["label"]: p for p in w["pairs"]}
        self.assertEqual(pairs["Control → T2"]["text"], "7 of 24 switched")
        self.assertEqual([m["text"] for m in pairs["Control → T2"]["moves"]], ["7 S → E"])
        self.assertEqual(pairs["Control → T1"]["moves"], [])
        self.assertEqual([p["text"] for p in w["persons"]], ["18 citizens · 40 answers", "13 citizens · 32 answers"])
        test = self.result["cards"][0]["tests"]["design"]
        self.assertEqual(w["test"]["text"], f"Design test p {p3(test['p'])}, q {p3(test['q'])} after 1 tests")
        self.assertEqual((w["test"]["status"], w["test"]["label"]), ("pass", "Choices differ"))

    def test_what_helped_predict(self):
        tests = self.result["cards"][0]["tests"]
        rows = {r["id"]: r for r in self.card["predict"]["rows"]}
        self.assertEqual([r["label"] for r in self.card["predict"]["rows"]],
                         ["Profile beyond world", "History beyond profile", "Reasons beyond length", "Reasons beyond inputs"])
        profile = tests["profile"]
        self.assertEqual(rows["profile"]["errors"],
                         f"World only {e2(profile['baseline_brier'])} → + profile {e2(profile['model_brier'])}")
        self.assertEqual((rows["profile"]["status"], rows["profile"]["verdict"]), ("pass", "Credited"))
        self.assertEqual(rows["history"]["verdict"], "Not testable")
        self.assertNotIn("errors", rows["history"])
        length = tests["chain_beyond_length"]
        self.assertEqual(rows["chain_beyond_length"]["text"],
                         f"gain {e2(length['gain'])} ({e2(length['interval'][0])} to {e2(length['interval'][1])})"
                         f" · q {p3(length['q'])}")
        self.assertEqual(self.card["predict"]["worlds"], ["Control", "T1", "T2"])
        cue = self.card["predict"]["cues"][0]
        self.assertEqual(cue["item"], "Warning")
        self.assertEqual([c["text"] for c in cue["cells"]], ["10/12", "10/12", "10/12"])

    def test_counts_only_menu_keeps_part_one(self):
        result = deepcopy(self.result)
        result["cards"][0]["decision"]["fit"] = {"status": "counts only"}
        card = payload(result)["cards"][0]
        self.assertEqual(card["status"]["key"], "too_few")
        self.assertIn("worlds", card)
        self.assertEqual(card["worlds"]["test"]["text"], "Design test not run: fewer than two choices have 8 distinct citizens")
        self.assertNotIn("predict", card)

    def test_credited_world_difference_reaches_headline_badge_and_input_line(self):
        self.assertTrue(self.view["headline"].startswith("1 world difference · "))
        self.assertEqual(self.card["world_badge"]["label"], "Worlds differ")
        result = deepcopy(self.result)
        card = result["cards"][0]
        card["evidence"]["input_rule"] = "not_supported"
        card["input_rule"] = None
        line = next(r for r in payload(result)["cards"][0]["rules"] if r["name"] == "Input rule")["text"]
        self.assertTrue(line.startswith("Only the world predicted this choice (design q "), line)
        self.assertNotIn("Nothing about", line)
        card["evidence"]["design"] = "not_supported"
        view = payload(result)
        self.assertNotIn("world_badge", view["cards"][0])
        self.assertFalse(view["headline"].startswith("1 world"))

    def test_world_only_row_sits_between_baseline_and_profile(self):
        names = [r["name"] for r in self.card["stats"]["models"]["rows"]]
        self.assertEqual(names[:3], ["Baseline", "World only", "Profile"])

    def test_cue_denominators_are_labelled(self):
        head = self.card["predict"]["cue_head"]
        self.assertEqual(head["label"], "Cited items by world · cited / had it")
        self.assertIn("out of answers", head["tip"])

    def test_tentative_wording_when_the_shuffle_fails(self):
        result = deepcopy(self.result)
        test = result["cards"][0]["tests"]["chain_beyond_length"]
        test.update(p=.239, q=.358)
        result["cards"][0]["evidence"]["chain_beyond_length"] = "candidate"
        verdict = next(r for r in payload(result)["cards"][0]["rules"] if r["name"] == "Output rule")["verdict"]
        self.assertEqual(verdict, "Tentative. Its gain interval is above 0, but it does not beat shuffled answers "
                                  "(p 0.239, q 0.358).")

    def test_display_text_is_plain(self):
        for key, text in strings(self.view):
            with self.subTest(key=key, text=text[:80]):
                self.assertNotIn("__copy__", text)
                self.assertIsNone(UPPER_SNAKE.search(text))


if __name__ == "__main__":
    unittest.main()
