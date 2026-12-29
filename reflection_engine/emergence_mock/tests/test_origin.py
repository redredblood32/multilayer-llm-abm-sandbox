import unittest
from collections import Counter
from dashboard.emergence.loader import load
from dashboard.emergence.origin import classify
from support import FIXTURE, view


class OriginTests(unittest.TestCase):
    def test_senders(self):
        for sender,expected in [("generator","broadcast"),("b","peer"),("a","unknown"),(None,"unknown")]:
            self.assertEqual(classify("other_agent_report",sender,"a",{"a","b"}),expected)

    def test_dedup_missing_and_remap(self):
        run=load(FIXTURE)
        _,s,_=view(run)
        self.assertEqual(len(s.rows),14)  # Fixture also contains a duplicate mapping.
        self.assertEqual(sum(not r["resolved"] for r in s.rows),1)
        self.assertEqual(Counter(r["origin"] for r in s.rows),
            dict(seeded=2,broadcast=3,self=4,peer=2,unknown=3))
        _,s,_=view(run,rules={"custom":"self","other_agent_report":"broadcast"})
        self.assertEqual(sum(r["origin"]=="unknown" for r in s.rows),1)
        self.assertEqual(sum(r["origin"]=="broadcast" for r in s.rows),6)

    def test_peer_identity_is_run_wide(self):
        _,s,_=view(load(FIXTURE),filters={"agent":["b"]})
        self.assertEqual(sum(r["origin"]=="peer" for r in s.rows),2)

