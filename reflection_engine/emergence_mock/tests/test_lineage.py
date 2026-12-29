import unittest
from dashboard.emergence.loader import load, DataError
from dashboard.emergence.lineage import build
from support import FIXTURE


class LineageTests(unittest.TestCase):
    def test_exactly_one_ancestor_per_level(self):
        run=load(FIXTURE)
        ladder=build(run,"type")
        for m in run.mentions:
            path=ladder.paths[m["topic"],m["inventory"]]
            self.assertEqual([ladder.nodes[k]["level"] for k in path],[0,1,2,3])
            for a,b in zip(path,path[1:]):
                self.assertEqual(ladder.nodes[b]["parent"],a)
        self.assertEqual(ladder.nodes["supplies"]["sublabel"],"kits · bags")

    def test_older_dictionary(self):
        run=load(FIXTURE)
        for r in run.tables["hierarchy_node_table"]:
            r["pyramid_level"]=None
        l=build(run,"type")
        self.assertTrue(l.simple)
        self.assertTrue(all(len(path)==2 for path in l.paths.values()))

    def test_missing_ancestor(self):
        run=load(FIXTURE)
        run.tables["high_level_category_table"][0]["source_node_ids"]=[]
        with self.assertRaisesRegex(DataError,"Missing level"):
            build(run,"type")

