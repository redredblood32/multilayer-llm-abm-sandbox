"""Answer counts and weights for a subset of a flow."""
import unittest
from collections import Counter
from dashboard.emergence import cohorts, flow


class HandWorkedClarity(unittest.TestCase):
    def test_three_answers_with_shared_support(self):
        def step(stage,source):return dict(stage=stage,source=source,sender=None,text='evidence',why='')
        answers={a:dict(agent=a,type='t',point=1,action='yes',action_label='Yes',answer='',space='s') for a in 'abc'}
        chains={}
        for a,opening,support,closing in [
            ('a','profile_fact',['profile_fact','behavioral_pathway'],'behavioral_pathway'),
            ('b','profile_fact',['profile_fact'],'profile_fact'),
            ('c','abm_state',['behavioral_pathway'],'behavioral_pathway')]:
            chains[a]=[step('framing',opening),*[step('narrowing',s) for s in support],step('decision',closing)]
        x=cohorts.Inputs(answers=answers,chains=chains,options={'s':[('yes','Yes')]},present={},themes={},agents=frozenset('abc'))
        p=flow.build(x,list(answers));m=flow.zoom(p['_private'],'source',{})
        self.assertEqual({n['id']:n['answers'] for n in m['columns'][1]['nodes']},{'Profile':2,'Pathway':2})
        trace=flow.zoom(p['_private'],'source',{},[0,2])
        weights={n['id']:n['w'] for n in trace['columns'][1]['nodes']}
        self.assertEqual(weights,{'Profile':.5,'Pathway':1.5})
        matrix=Counter()
        for _,cols in p['_private']['source']['raw']:
            for a in cols[0]:
                for b in cols[2]:matrix[a,b]+=1
        self.assertEqual(matrix,{('Profile','Pathway'):1,('Profile','Profile'):1,('Surroundings','Pathway'):1})
