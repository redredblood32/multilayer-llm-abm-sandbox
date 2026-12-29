"""Flow weights and exports for a small set of answers."""
import csv
import io
import json
import unittest
from dashboard.emergence import cohorts, flow


class HandWorked(unittest.TestCase):
    def setUp(self):
        self.x = cohorts.Inputs(
            answers={k:dict(agent=k,type='t',point=1,action='yes' if k!='b' else '',action_label='Yes',answer='',space='s') for k in ['a','b','empty']},
            options={'s':[('yes','Yes')]},present={},themes={'t':{'x':'X','y':'Y','z':'Z'}},
            chains={'a':[
                dict(stage='framing',source='profile_fact',sender=None,ref='r1'),
                dict(stage='narrowing',source='profile_fact',sender=None,ref='r2'),
                dict(stage='narrowing',source='behavioral_pathway',sender=None,ref='r3'),
                dict(stage='narrowing',source='profile_fact',sender=None,ref='r4'),
                dict(stage='decision',source='behavioral_pathway',sender=None,ref='r3')],
                'b':[dict(stage='decision',source='abm_state',sender=None,ref='r5')]},
            agents=frozenset(['a','b','empty']),step_themes={('a','r1'):('x','y'),('a','r2'):('x',),('a','r3'):('z',)})

    def test_equal_shares_missing_stages_and_skipping(self):
        path=cohorts.paths(self.x,['a'])[0]
        self.assertEqual(flow.answer_columns(path,'source',self.x)[1],{'Profile':2/3,'Pathway':1/3})
        cols=flow.answer_columns(path,'theme',self.x)
        self.assertEqual(cols[0],{'x':.5,'y':.5})
        self.assertEqual(cols[1],{'x':1/3,'z':1/3,'__unlabelled__':1/3})
        p=flow.build(self.x,list(self.x.answers))
        self.assertEqual((p['n'],p['skipped']),(2,1))
        self.assertEqual(flow.answer_columns(cohorts.paths(self.x,['b'])[0],'source',self.x)[0],{'No step recorded':1.0})
        self.assertIsNone(p['views']['source']['measures']['rest'])
        self.assertIsNone(p['views']['source']['measures']['routes'])
        self.assertIsNone(flow.answer_columns(cohorts.paths(self.x,['empty'])[0],'source',self.x))
        self.assertEqual(flow.build(self.x,['empty'])['n'],0)

    def test_folding_links_members_and_csv(self):
        p=flow.build(self.x,list(self.x.answers),top=1)
        for view in ['source','theme']:
            for col in p['views'][view]['columns']:
                self.assertAlmostEqual(sum(n['w'] for n in col['nodes']),2)
            for links in p['views'][view]['links']:
                self.assertAlmostEqual(sum(r['w'] for r in links),2)
                for r in links:
                    self.assertAlmostEqual(sum(r['outcome'].values()),r['w'])
        self.assertEqual(flow.members(p,'source',2,'Pathway'),['a'])
        self.assertEqual(flow.members(p,'source',2,flow.OTHER),['b'])
        self.assertEqual(flow.members(p,'source',1,flow.OTHER,'Pathway'),['a'])
        nodes,links=flow.csv_files(p,'source')
        exported=list(csv.DictReader(io.StringIO(nodes)))
        self.assertTrue(all('node' in r and 'label' in r for r in exported))
        self.assertIn(flow.OTHER,{r['node'] for r in exported})
        self.assertEqual(len(list(csv.DictReader(io.StringIO(links)))),sum(map(len,p['views']['source']['links'])))
        self.assertNotIn('_private',json.dumps(flow.public(p)))
        self.assertNotEqual(p['id'],flow.build(self.x,['a'])['id'])
