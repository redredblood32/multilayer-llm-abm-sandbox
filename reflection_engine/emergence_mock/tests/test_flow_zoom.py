"""Zoom weights, evidence labels and observation identity."""
import json
import unittest

from dashboard.emergence import cohorts, flow, labels, loader


class HandZoom(unittest.TestCase):
    def setUp(self):
        self.x=cohorts.Inputs(answers={k:dict(agent=k,type='t',point=1,action='yes',action_label='Yes',answer='',space='s') for k in ('a','b')},
            options={'s':[('yes','Yes')]},present={},themes={'t':{'x':'X','y':'Y'}},agents=frozenset(['a','b']),
            chains={'a':[dict(stage='narrowing',source='profile_fact',text='fact one: Yes',sender=None,ref='r1'),
                         dict(stage='narrowing',source='profile_fact',text='fact two: No',sender=None,ref='r2'),
                         dict(stage='decision',source='behavioral_pathway',text='route a',sender=None,ref='r3')],
                    'b':[dict(stage='narrowing',source='profile_fact',text='fact one: No',sender=None,ref='r4'),
                         dict(stage='decision',source='behavioral_pathway',text='route b',sender=None,ref='r5')]},
            step_themes={('a','r1'):('x','y'),('a','r2'):('x',),('b','r4'):('y',)})
        self.p=flow.build(self.x,['a','b'])

    def test_one_and_two_levels_equal_theme_shares_missing_stage(self):
        path=cohorts.paths(self.x,['a'])[0]
        ls=flow.leaves(path,'theme',self.x)
        self.assertEqual([w for _,w in ls[1]],[.25,.25,.5])
        z=flow.zoom(self.p['_private'],'source',{1:['Profile']})
        self.assertEqual(z['mass'],2)
        self.assertEqual({n['label']:n['w'] for n in z['columns'][1]['nodes']},{'fact one':1.5,'fact two':.5})
        z=flow.zoom(self.p['_private'],'source',{1:['Profile','fact one']})
        self.assertEqual(z['mass'],1.5)
        self.assertEqual({n['label']:n['w'] for n in z['columns'][1]['nodes']},{'fact one: No':1,'fact one: Yes':.5})
        z=flow.zoom(self.p['_private'],'theme',{1:['x']})
        self.assertEqual(z['mass'],.75);self.assertEqual(z['answers'],['a'])
        self.assertEqual(z['columns'][0]['nodes'][0]['label'],'No step recorded')
        z=flow.zoom(self.p['_private'],'theme',{1:['x','Profile','fact one']})
        self.assertEqual(z['mass'],.25)
        self.assertEqual(flow.constraints([{'c':1,'a':['Profile'],'b':['Pathway']},{'c':1,'a':['Profile','fact one'],'b':None}]),{1:('Profile','fact one'),2:('Pathway',)})

    def test_shared_labels_and_older_run_parsing(self):
        def published_inputs():
            for db in loader.discover():
                if db.suffix != '.sqlite3':
                    yield cohorts.load(db)
                    continue
                # Discovery also finds interrupted runs. Reject them explicitly
                # and check every type of every verified database independently.
                try:
                    revision, types = loader.dataset_menu(db)
                except loader.IdentityError:
                    with self.assertRaisesRegex(loader.IdentityError, 'no verified content digest'):
                        cohorts.load(db)
                    continue
                for kind in types:
                    saved = loader.snapshot(db, expected_revision=revision+('agent-type',kind))
                    yield cohorts.from_snapshot(saved)
        for x in published_inputs():
            for p in cohorts.paths(x,x.answers):
                for s in p['steps']:
                    path=labels.source_path(s)
                    self.assertEqual(path[0],s['family'])
                    self.assertTrue(all(labels.SEPARATOR not in label for label in path))
                    if s['family']=='Profile':self.assertIn(': ',s['text'])
                    if s['family']=='Earlier decision':self.assertIn('Respond now to:',s['text'])
                    if s['family'] in {'Surroundings','Network'}:
                        self.assertNotEqual(path[1],labels.short(s['text'],60))
        self.assertEqual(labels.evidence(dict(family='Profile',text='fact: Yes')),'fact: Yes')
        self.assertEqual(labels.evidence(dict(family='Earlier decision',text='anything')),'Earlier decision')

    def test_shared_leaf_keeps_its_evidence_label(self):
        agents=[f'agent-{i}' for i in range(13)]
        self.x.answers={a:dict(self.x.answers['a'],agent=a) for a in agents}
        step=dict(stage='narrowing',source='profile_fact',text='fact: Yes',sender=None,ref='fact')
        self.x.chains={a:[step] for a in agents}
        p=flow.build(self.x,agents)
        z=flow.zoom(p['_private'],'source',{1:['Profile','fact','fact: Yes']})
        self.assertEqual(len(z['columns'][1]['nodes']), 1)
        leaf = z['columns'][1]['nodes'][0]
        self.assertTrue(leaf['terminal'])
        self.assertEqual((leaf['label'], leaf['answers']), ('fact: Yes', 13))

    def test_observation_preserves_conditional_weights_and_typed_identity(self):
        import csv, io
        self.x.answers['b']['agent'] = 'a'
        graph = flow.build(self.x, ['a', 'b'])
        history = [dict(c=1, a=['Profile', 'fact one']), dict(observation='a')]
        cs = flow.constraints(history)
        model = flow.zoom(graph['_private'], 'source', cs)
        self.assertEqual(model['answers'], ['a'])
        self.assertEqual(model['mass'], .5)
        self.assertEqual(model['columns'][3]['nodes'][0]['label'], 'Yes')
        for data in flow.csv_files(graph, 'source', prefixes=cs):
            rows = list(csv.DictReader(io.StringIO(data)))
            self.assertTrue(rows)
            self.assertTrue(all(json.loads(r['observation_ids']) == ['a'] for r in rows))
        self.assertEqual(flow.zoom_members(graph['_private'], 'source', flow.constraints(history[:-1])), ['a', 'b'])
        self.assertEqual(flow.zoom_members(graph['_private'], 'source', {1: ['Profile', 'fact two'], 'observation': 'b'}), [])
        for bad in [history[::-1], [dict(observation=[])], [dict(observation='')]]:
            with self.assertRaises(ValueError):
                flow.constraints(bad)
