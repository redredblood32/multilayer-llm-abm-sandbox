"""Strategy eligibility and flags for synthetic routes."""
import unittest
from unittest.mock import patch

from dashboard.emergence import cohorts, strategy


def pattern(text):
    return frozenset(text.split(" + "))


def inputs(routes):
    answers, chains = {}, {}
    for n, stages in enumerate(routes):
        oid = str(n)
        answers[oid] = dict(agent=f"agent-{n}", type="t", point=1, action="yes", action_label="Yes",
                            answer="", space="s")
        chains[oid] = [dict(stage=stage, source=source, sender=None, text="fact: value", why="")
                       for stage, sources in zip(strategy.RECORDED_STAGES, stages) for source in sources]
    return cohorts.Inputs(answers, {"s": [("yes", "Yes")]}, {}, {}, chains,
                          frozenset(a["agent"] for a in answers.values()))


class HandWorkedStrategy(unittest.TestCase):
    def test_tie_and_cutoffs(self):
        p, q = pattern("Profile"), pattern("Pathway")
        tied = strategy.assess([p] * 3 + [q] * 3)
        self.assertEqual((tied["status"], tied["at_50"], tied["at_70"]), ("mixed",) * 3)
        exact = strategy.assess([p] * 3 + [q] * 2)
        self.assertEqual((exact["n"], exact["top_count"], exact["status"], exact["at_70"]),
                         (5, 3, "dominant", "mixed"))
        self.assertTrue(exact["depends_on_cutoff"])
        self.assertEqual(strategy.assess([p] * 4)["status"], "too few")
        self.assertEqual(strategy.assess([p] * 5)["status"], "fully convergent")
        self.assertEqual(strategy.assess([])["n"], 0)

    def test_missing_stage_excluded_without_divergence(self):
        normal = [["profile_fact"], ["profile_fact"], ["profile_fact"]]
        x = inputs([normal] * 5 + [[["profile_fact"], [], ["profile_fact"]]])
        group = strategy.groups(x, list(x.answers))[0]
        self.assertEqual([a["n"] for a in group["stages"].values()], [6, 5, 6])
        self.assertEqual(group["whole"]["n"], 5)
        self.assertEqual(group["flags"], [])

    def test_set_semantics_and_recurring_route(self):
        normal = [["profile_fact"], ["profile_fact", "behavioral_pathway", "profile_fact"], ["profile_fact"]]
        alternate = [["profile_fact"], ["behavioral_pathway", "profile_fact"], ["behavioral_pathway"]]
        x = inputs([normal] * 6 + [alternate] * 2)
        with patch.object(cohorts, "paths", wraps=cohorts.paths) as read:
            g = strategy.groups(x, [*x.answers, "0"])[0]
        self.assertEqual(read.call_count, 1)
        self.assertEqual(g["n"], 8)
        self.assertEqual(g["stages"]["supporting"]["status"], "fully convergent")
        self.assertEqual(len(g["flags"]), 1)  # the whole flag repeats exactly the closing difference
        flag = g["flags"][0]
        self.assertEqual((flag["comparison"], flag["agents"], flag["recurring"], flag["used_count"]),
                         ("closing", ["agent-6", "agent-7"], True, 2))
        self.assertEqual(g["behind"]["supporting"][pattern("Pathway + Profile")]["fact"], 8)
        paths = cohorts.paths(x, list(x.answers))
        self.assertEqual(strategy.groups(x, list(x.answers), paths=paths + paths)[0]['n'], 8)

    def test_whole_flag_retains_difference_without_stage_baseline(self):
        # Six complete usual routes; three incomplete records change only the stage baseline.
        normal = [["profile_fact"], ["profile_fact"], ["profile_fact"]]
        x = inputs([normal] * 6 + [[["behavioral_pathway"], ["behavioral_pathway"], ["profile_fact"]]] * 2
                   + [[["behavioral_pathway"], [], ["profile_fact"]]] * 3)
        g = strategy.groups(x, list(x.answers))[0]
        self.assertEqual(g["stages"]["opening"]["status"], "mixed")
        self.assertEqual([f["comparison"] for f in g["flags"]], ["supporting", "whole argument"])

    def test_open_answers_and_option_order(self):
        normal = [["profile_fact"], ["profile_fact"], ["profile_fact"]]
        x = inputs([normal] * 6)
        x.options["s"] = [("no", "No"), ("yes", "Yes")]
        x.answers["0"]["action"] = ""
        x.answers["1"]["action"] = "no"
        self.assertEqual([(g["outcome"], g["n"]) for g in strategy.groups(x, list(x.answers))],
                         [("no", 1), ("yes", 4)])
