import unittest

from dashboard.emergence import correlations, cube, lineage, loader
from support import FIXTURE


class CorrelationTests(unittest.TestCase):
    def test_presence_and_population(self):
        run = loader.load(FIXTURE)
        ladder = lineage.build(run, "type")
        scope = cube.scope(run, ladder, "type", {}, {})
        model = correlations.build(scope, ladder, None, 2, True, include_answers=True)
        keys = [label["id"] for label in model["labels"]]
        a, b = keys.index("supplies"), keys.index("travel")
        self.assertEqual(len(model["answers"]), 6)
        self.assertEqual(model["labels"][a]["answers"], 5)
        self.assertEqual(model["both"][a][b], 4)
        self.assertAlmostEqual(model["phi"][a][b], (24-20)/(40**.5), places=7)
        self.assertEqual(model["phi"][a][b], model["phi"][b][a])
        self.assertEqual(model["answers"][-1]["labels"], {})
        self.assertEqual(model["answers"][0]["labels"][a], ["bags", "kits"])
        self.assertEqual(model["labels"][a]["agents"], 3)

        instant = correlations.build(scope, ladder, None, 2, False, include_answers=True)
        self.assertEqual(len(instant["answers"]), 1)
        self.assertTrue(all(x is None for row in instant["phi"] for x in row))
        inside = correlations.build(scope, ladder, "sub-supplies", 0, True, include_answers=True)
        self.assertEqual({x["id"] for x in inside["labels"]}, {"kits", "bags"})
        self.assertEqual(len(inside["answers"]), 2)
