"""Portable evidence/state regressions; no saved run is needed."""
import copy
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from dashboard.emergence import cohort_builder, cohorts, flow, labels, strategy
from dashboard.state import key, reduce_reader, reset_owned
from dashboard.views.evidence import _flag_lines, narrative_sections

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures/readiness_artifact.json'


class ReaderReadiness(unittest.TestCase):
    def setUp(self):
        self.inputs = cohorts.load(FIXTURE)

    def test_item_picker_flow_and_strategy_agree_on_colliding_labels(self):
        index = cohort_builder.evidence_index(self.inputs, ['r0', 'r1'])
        found = cohorts.paths(self.inputs, ['r0', 'r1'])
        a, b = [p['steps'][0] for p in found]
        self.assertEqual(labels.short(a['text'], 60), labels.short(b['text'], 60))
        self.assertNotEqual(labels.source_path(a), labels.source_path(b))
        graph = flow.build(self.inputs, ['r0', 'r1'])
        for oid, step in [('r0', a), ('r1', b)]:
            item = cohort_builder.item_identity(step)
            self.assertEqual(set(index['matches'][('narrowing', 'Pathway', item)]), {oid})
            self.assertEqual(flow.zoom_members(graph['_private'], 'source', {1: labels.source_path(step)}), [oid])
        block = strategy.groups(self.inputs, ['r0'])[0]
        counts = block['behind']['supporting'][frozenset({'Pathway'})]
        self.assertEqual(list(counts.values()), [1])
        self.assertEqual([s['position'] for s in block['occurrences']['r0']], [1, 2])
        self.assertEqual(len(graph['_private']['source']['strands'][0]['occurrences']), 2)

    def test_strategy_keeps_distinct_messages_from_same_zero_sender(self):
        prefix = 'A repeated recorded message opening ' * 4
        paths = []
        for oid, suffix in [('r0', 'first'), ('r1', 'second')]:
            paths.append(dict(id=oid, agent=self.inputs.answers[oid]['agent'], action='yes',
                              steps=[dict(family='Agent message', stage='narrowing', sender=0,
                                          ref=oid, position=1, text=prefix + suffix)]))
        block = strategy.groups(self.inputs, ['r0', 'r1'], paths=paths)[0]
        counts = block['behind']['supporting'][frozenset({'Agent message'})]
        self.assertEqual(len(counts), 2)
        self.assertEqual(sorted(counts.values()), [1, 1])

    def test_compact_wire_constraint_restores_full_item_identity(self):
        graph = flow.build(self.inputs, ['r0', 'r1', 'r2'])
        wire = flow.wire_keys(graph)
        full = labels.source_path(cohorts.paths(self.inputs, ['r0'])[0]['steps'][0])
        encoded = [wire.get(part, part) for part in full]
        cs = flow.constraints([dict(c=1, a=encoded)], {v: k for k, v in wire.items()})
        self.assertEqual(flow.zoom_members(graph['_private'], 'source', cs), ['r0'])
        public = flow.public(graph)
        self.assertNotIn('labels', public['views']['source']['strands'])
        self.assertIn('detail_labels', public)
        self.assertNotIn(self.inputs.chains['r0'][0]['text'], json.dumps(public))

    def test_zoom_flag_clear_and_late_event_scope(self):
        zoom = dict(id='graph', scope='membership-a', view='source', zoom=[dict(c=0, a=['Profile'])], seq=1)
        state = reduce_reader(None, zoom, 'membership-a', {'graph'})
        committed = copy.deepcopy(state['zoom'])
        flag = dict(id='graph', scope='membership-a', flag='yes:0', seq=2)
        state = reduce_reader(state, flag, 'membership-a', {'graph'})
        self.assertEqual(state['zoom'], committed)
        # Clearing a pin affects focus only. A same-envelope echo cannot replay it.
        echoed = reduce_reader(state, flag, 'membership-a', {'graph'})
        self.assertEqual(echoed['seen'], state['seen'])
        self.assertEqual(echoed['zoom'], committed)
        for late in [dict(zoom, scope='old-measurement'), dict(zoom, id='old-graph')]:
            self.assertEqual(reduce_reader(state, late, 'membership-a', {'graph'})['zoom'], committed)
        self.assertIsNone(reduce_reader(state, zoom, 'membership-b', {'graph'})['zoom'])
        reset = reduce_reader(state, dict(zoom, zoom=[], seq=3), 'membership-a', {'graph'})
        self.assertEqual(reset['zoom']['zoom'], [])

    def test_interrupted_zoom_travels_with_flag_and_survives_clear(self):
        history = [dict(c=1, a=['Pathway']), dict(observation='r0')]
        event = dict(id='g', scope='s', view='source', zoom=history, seq=4, flag='yes:0')
        state = reduce_reader(None, event, 's', {'g'})
        self.assertEqual(state['zoom']['zoom'], history)
        cleared = reduce_reader(state, dict(event, seq=5, flag='__clear__'), 's', {'g'})
        self.assertEqual(cleared['flag']['key'], '__clear__')
        self.assertEqual(cleared['zoom'], state['zoom'])
        self.assertEqual(reduce_reader(cleared, event, 's', {'g'}), cleared)

    @unittest.skipUnless(shutil.which('node'), 'Node is unavailable')
    def test_observation_and_leaf_labels_match_javascript(self):
        graph = flow.build(self.inputs, ['r0', 'r1', 'r2'])
        wire = flow.wire_keys(graph)
        path = labels.source_path(cohorts.paths(self.inputs, ['r0'])[0]['steps'][0])
        history = [dict(c=1, a=[wire.get(k, k) for k in path]), dict(observation='r0')]
        js = Path(__file__).resolve().parents[1] / 'dashboard/components/flow_component/frontend/zoom.js'
        script = js.read_text() + '\nconst p=' + json.dumps(flow.public(graph)) + ';'
        script += 'const history=' + json.dumps(history) + ';'
        script += """
const strands = p.views.source.strands;
strands.paths = strands.path_codes.map(path=>path.map(i=>strands.path_labels[i]));
const m = FlowZoom.compute(p, 'source', FlowZoom.constraints(history));
console.log(JSON.stringify([m.answers.map(i=>strands.answers[i].id), m.mass,
    m.columns.map(c=>c.nodes.map(n=>[n.label,n.terminal]))]));
"""
        actual = json.loads(subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True).stdout)
        model = flow.zoom(graph['_private'], 'source', flow.constraints(history, {v:k for k,v in wire.items()}))
        self.assertEqual(actual[0], ['r0'])
        self.assertAlmostEqual(actual[1], model['mass'])
        self.assertEqual(actual[2], [[[n['label'], n['terminal']] for n in c['nodes']] for c in model['columns']])

    def test_reset_only_owned_keys(self):
        host = {'cohort_builder_edits': {'draft': [1, 2]}, 'cohort_applied': ['unchanged'],
                'flow_legacy': 4, key('flow_reader'): {'zoom': []}}
        expected = copy.deepcopy({k: v for k, v in host.items() if not k.startswith('emergence_dashboard:')})
        reset_owned(host)
        self.assertEqual(host, expected)

    def test_contract_and_single_group_outcome_comparison(self):
        a = dict(id='a', space='contract-a', options=[('yes', 'Yes')])
        b = dict(id='b', space='contract-b', options=a['options'])
        c = dict(id='c', space='contract-a', options=a['options'])
        self.assertEqual([d['id'] for d in flow.siblings([a, b, c], a)], ['a', 'c'])
        records = [(str(i), [{'Profile': 1}, {'Profile': 1},
                             {'Pathway' if i < 5 else 'Profile': 1}, {'yes' if i < 5 else 'no': 1}]) for i in range(10)]
        result = flow.measures(records, {}, {oid: 'one-group' for oid, _ in records})
        self.assertIsNotNone(result['routes'])
        self.assertAlmostEqual(result['routes']['value'], 1)

    def test_whole_argument_flag_names_its_population(self):
        profile, pathway = frozenset({'Profile'}), frozenset({'Pathway'})
        flag = dict(comparison='whole argument', used=(pathway, profile, profile),
                    usual=(profile, profile, profile), usual_count=6, n=8, agents=['agent'])
        _, _, lines = _flag_lines(flag, {'label': 'Yes'})
        self.assertIn('6 of 8 complete arguments', lines[1])
        self.assertNotIn('opening answers', lines[1])

    def test_one_text_two_text_and_ambiguous_contract(self):
        self.assertEqual(narrative_sections({'story': 'same', 'answer': 'same'}), [('Answer', 'same')])
        self.assertEqual(narrative_sections({'story': 'story', 'answer': 'response'}), [('Story', 'story'), ('Answer', 'response')])
        self.assertEqual(narrative_sections({'answer': 'response'}), [('Answer', 'response')])
        self.assertEqual(narrative_sections({'story': 'wrong', 'answer': 'response', 'story_status': 'ambiguous'}), [('Answer', 'response')])

    def test_unavailable_saved_evidence_keeps_its_meaning_in_controls(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string(
            "import streamlit as st\n"
            "from dashboard.views.cohorts import _evidence_controls\n"
            "from dashboard.state import key\n"
            "prefix=key('test_saved')\n"
            "st.session_state[prefix+'_evidence_rows']=[1]\n"
            "st.session_state[prefix+'_evidence_values']={1:dict(stage='lost-stage',source='Profile',item='lost-item')}\n"
            "st.session_state[key('test_result')]=_evidence_controls(prefix,{'matches':{}})\n"
        ).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state[key('test_result')], (('lost-stage', 'Profile', 'lost-item'),))
        self.assertIn('lost-stage (unavailable)', app.selectbox[0].options)
        self.assertIn('lost-item (unavailable)', app.selectbox[2].options)

    def test_python_csv_exports_exact_members_and_scoped_provenance(self):
        self.inputs.reference = {'measurement_sha256': 'scoped-digest', 'parent_dataset_sha256': 'parent-digest'}
        self.inputs.revision = ('memory', 'verified-revision')
        graph = flow.build(self.inputs, ['r0', 'r1', 'r2'])
        prefix = labels.source_path(cohorts.paths(self.inputs, ['r0'])[0]['steps'][0])
        for text in flow.csv_files(graph, 'source', prefixes={1: prefix}):
            rows = list(csv.DictReader(io.StringIO(text)))
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(json.loads(row['observation_ids']), ['r0'])
                self.assertEqual(json.loads(row['agent_tokens']), ['int:1'])
                self.assertEqual(row['selected_answers'], '1')
                self.assertEqual(row['denominator'], '3')
                self.assertEqual(row['measurement_digest'], 'scoped-digest')
                self.assertEqual(row['parent_dataset_digest'], 'parent-digest')
                self.assertEqual(json.loads(row['measurement_revision']), ['memory', 'verified-revision'])
        public = flow.public(graph)
        for model in public['views'].values():
            self.assertEqual([r['id'] for r in model['strands']['answers']], ['r0', 'r1', 'r2'])
            self.assertEqual({public['agent_tokens'][r['agent']] for r in model['strands']['answers']}, {'int:1', 'float:1.0', 'str:"1"'})

    @unittest.skipUnless(shutil.which('node'), 'Node is unavailable')
    def test_browser_flag_model_csv_and_clear_restore_committed_zoom(self):
        graph = flow.build(self.inputs, ['r0', 'r1', 'r2'])
        public = flow.public(graph)
        public['measurement'] = dict(revision=['memory', 'revision'], measurement_digest='scoped', parent_dataset_digest='parent')
        frontend = Path(__file__).resolve().parents[1] / 'dashboard/components/flow_component/frontend'
        zoom_source = (frontend / 'zoom.js').read_text()
        flow_source = (frontend / 'flow.js').read_text()
        clarity_source = (frontend / 'clarity.js').read_text()
        models = flow_source[flow_source.index('const focusFor='):flow_source.index('const activeAttributes=')]
        exports = clarity_source[clarity_source.index('function exportContext('):clarity_source.index('function saveFile(')]
        script = zoom_source + "\nconst window={};let pinnedFocus=null,view='source',attribute='',zoom=[{c:1,a:['Agent message']}];const isCompare=()=>false,prefixes=()=>FlowZoom.constraints(zoom);\n"
        script += 'const p=' + json.dumps(public) + ';const models=()=>[p];\n'
        script += "for(const m of Object.values(p.views)){const s=m.strands;s.paths=s.path_codes.map(path=>path.map(i=>s.path_labels[i]));s.labels=p.detail_labels;}\n"
        script += models + exports
        script += "\nconst before=window.__flowSelection()[0];pinnedFocus={[p.id]:[0,1]};const focused=window.__flowSelection()[0],csv=window.__flowCSV('nodes_csv');pinnedFocus=null;const restored=window.__flowSelection()[0];console.log(JSON.stringify({before,focused,restored,csv,zoom}));"
        result = json.loads(subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True).stdout)
        self.assertEqual(result['before']['observation_ids'], ['r2'])
        self.assertEqual(result['focused']['observation_ids'], ['r0', 'r1'])
        self.assertEqual(result['restored']['observation_ids'], ['r2'])
        self.assertEqual(result['zoom'], [dict(c=1, a=['Agent message'])])
        rows = list(csv.DictReader(io.StringIO(result['csv'])))
        self.assertEqual(set().union(*(set(json.loads(r['observation_ids'])) for r in rows)), {'r0', 'r1'})
        self.assertTrue(all(set(json.loads(r['agent_tokens'])) <= {'int:1', 'float:1.0'} for r in rows))
        self.assertTrue(all(r['selected_answers'] == '2' and r['measurement_digest'] == 'scoped' and r['parent_dataset_digest'] == 'parent' for r in rows))

    @unittest.skipUnless(shutil.which('node'), 'Node is unavailable')
    def test_focus_removal_cannot_reenter_flag_dom_mutation(self):
        frontend = Path(__file__).resolve().parents[1] / 'dashboard/components/flow_component/frontend'
        flow_source = (frontend / 'flow.js').read_text()
        clarity_source = (frontend / 'clarity.js').read_text()
        cleanup = flow_source[flow_source.index('let highlightFrame='):flow_source.index('function publish(')]
        paint = clarity_source[clarity_source.index('let highlighting=false;'):clarity_source.index('function tableData(')]
        script = """
let animation=null,traceTimer=null,hover=null,flagHover=null,pinnedFocus=null,colour='outcome',attribute='';
let queued=[],removing=false,blurred=false,focusRequested=false,draws=0;
const requestAnimationFrame=callback=>{queued.push(callback);return queued.length;};
const $=()=>({hidden:false}),flagControl=()=>{},isCompare=()=>false;
const section={__data__:{},__geometry:{},__model:{}};
const document={querySelectorAll:()=>[section]};
const selection={remove(){if(removing)throw Error('removeChild reentered');removing=true;if(!blurred){blurred=true;clearHover();}removing=false;return this;},style(){return this;}};
const svg={selectAll:()=>selection};
const d3={select:()=>({select:()=>svg})};
function drawFlags(){draws++;if(!focusRequested){focusRequested=true;highlight();}}
""" + cleanup + paint + """
highlight();
for(let i=0;queued.length&&i<10;i++){const callback=queued.shift();callback();}
if(queued.length||draws!==2)throw Error('Painting did not settle after queued blur');
"""
        subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which('node'), 'Node is unavailable')
    def test_terminal_tooltip_displays_typed_agent_label(self):
        graph = flow.build(self.inputs, ['r0', 'r2'])
        public = flow.public(graph)
        # Integer1 and string1 have equal text but different disambiguated labels.
        expected = {'1 [int]', '1 [str]'}
        actual = {public['detail_labels'][r['agent']] for r in public['views']['source']['strands']['answers']}
        self.assertEqual(actual, expected)
        source = (Path(__file__).resolve().parents[1] / 'dashboard/components/flow_component/frontend/clarity.js').read_text()
        function = source[source.index('function traceTip('):source.index('function startTrace(')]
        script = "let animation=null,captured='',view='source';const tip=(event,text)=>{captured=text;};\n" + function
        script += "\nconst p=" + json.dumps(public) + ";traceTip({}, {terminal:true,members:[0]},p,{columns:[]},'node');"
        script += "if(!captured.startsWith('1 [int] · '))throw Error('Compact agent token shown in tooltip: '+captured);"
        subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which('node'), 'Node is unavailable')
    def test_overlapping_flag_geometry_is_bounded_and_selectable(self):
        source = (Path(__file__).resolve().parents[1] / 'dashboard/components/flow_component/frontend/clarity.js').read_text()
        functions = source[source.index('function flagPath('):source.index('function flagInteraction(')]
        script = """
const entries=[0,1].map(i=>({key:String(i),members:[0],column:0,nodes:['Profile']}));
const flagEntries=()=>entries,effectivePrefixes=()=>({}),view='source',attribute='';
const FlowZoom={compute:()=>({links:[[{a:'Profile',b:'Pathway',w:1}],[],[]],columns:[{nodes:[{id:'Profile',w:1}]},{nodes:[]},{nodes:[]},{nodes:[]}]})};
""" + functions + """
const g={links:[{key:'link',c:0,a:'Profile',b:'Pathway',w:1,geometry:{sy:10,ty:20,h:2,x1:0,x2:100}}],nodes:[{c:0,id:'Profile',path:['Profile'],w:1,h:2,y:10,x:0}]};
const result=flagGeometry({},g);
if(result.lines.length!==2||result.diamonds.length!==2)throw Error('Missing annotation');
for(const line of result.lines){const numbers=line.d.match(/-?[0-9.]+/g).map(Number);if(numbers[1]<10||numbers[1]>12||numbers[3]<10||numbers[3]>12||numbers[5]<20||numbers[5]>22)throw Error('Outside parent');}
if(result.diamonds[0].y===result.diamonds[1].y)throw Error('Marks cannot be selected separately');
for(const mark of result.diamonds)if(mark.y<10||mark.y>12)throw Error('Outside node');
"""
        subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
