import base64
import gzip
import json
import unittest
from dashboard.emergence.loader import load
from dashboard.emergence.cube import packed
from dashboard.emergence.metrics import entropy, feeling_split, spread, agent_band
from support import FIXTURE, view


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.dataset=load(FIXTURE)

    def test_windows_and_denominator(self):
        # First point has three supplies mentions: one built in, one self, one peer.
        _,s,p=view(self.dataset)
        top=p["series"]["supplies"]
        self.assertEqual(top["n"],[3,9,9])
        self.assertEqual(top["origin"][0],[1,0,1,1])
        self.assertEqual(top["x_made"][0],66.6667)
        self.assertEqual(top["y_share"],[100,100,100])
        self.assertAlmostEqual(top["y_even"][0],94.4941,places=3)
        _,_,at=view(self.dataset,time_mode="instant")
        self.assertEqual(at["time"]["agents_present"],[2,3,1])
        self.assertEqual(at["series"]["supplies"]["x_made"][-1],None)
        self.assertEqual(s.window("supplies",2,False),([],["c"]))
        self.assertEqual(len(s.window("supplies",2,True)[0]),9)
        self.assertEqual(json.loads(gzip.decompress(base64.b64decode(packed(p))))["series"],p["series"])

    def test_decomposition_and_spread(self):
        self.assertAlmostEqual(entropy([2,2]),1)
        self.assertEqual(feeling_split([[2,0],[0,2]]),(1,0))
        self.assertEqual(feeling_split([[1,1],[1,1]]),(0,1))
        self.assertIsNone(feeling_split([[2,0],[1,0]]))
        self.assertEqual(spread([3,3],2),1)
        self.assertEqual(spread([1],1),0)
        self.assertIsNone(spread([0,0],2))

    def test_agent_resampling(self):
        _,s,_=view(self.dataset)
        rows,agents=s.window("supplies",1,True)
        b=agent_band(rows,agents,"peer","even")
        self.assertEqual(b,agent_band(rows,agents,"peer","even"))
        self.assertTrue(0<=b[0]<b[1]<=100)
        self.assertTrue(0<=b[2]<b[3]<=100.000001)
        rows=[{"agent":"x","origin":"self"}]
        self.assertEqual(agent_band(rows,["x"],"made","share"),[100]*4)

