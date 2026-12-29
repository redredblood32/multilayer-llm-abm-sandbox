"""Per-Agent retrieval retention, prompt-only guidance, and UI propagation."""
from copy import deepcopy
import numpy as np
import pytest
from simulation_engine.sub_agents.agent_decomposition import Agent_decomposition
from simulation_engine.sub_agents.decomposition_v2 import VERSION
from simulation_engine.sub_agents.decomposition_settings import normalize_decomposition_settings
from simulation_engine.sub_agents.pathway_retrieval import PathwayRetriever, PathwayRetrievalRegistry
from simulation_engine.sub_agents.agent_prompt_design import validate_agent_prompt_design
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from tests.test_run_readiness import _prompt
from tests.test_agent_reflection_envelope_v2 import _agent, _roles

class Encoder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4))

def pathways(count):
    return [{'kind': 'edge', 'source_var': 'mobility', 'target_var': 'choice',
             'reasoning': f'Mechanism {i}'} for i in range(count)]

def worker(*, retention=60, queries=None, instructions='', count=120, modern=True, retriever=None, llm=None):
    task = _roles(1)['task_planner']({})['highlevel_plan']['tasks'][0]
    return Agent_decomposition({
        'agent_id': 'a', 'run_identity': 'run', 'current_task': task,
        'profile': {'mobility': 'limited'}, 'pathway_package': pathways(count),
        'pathway_retention_limit': retention, 'decomposition_query_limit': queries,
        'decomposition_instructions': instructions,
    }, llm=llm, retriever=retriever or PathwayRetriever(PathwayRetrievalRegistry(encoder_factory=lambda _: Encoder())),
       decomposition_contract_version=VERSION if modern else None)

def response(count=1, modern=True):
    questions = [f'How does mobility affect choice {i}?' for i in range(count)]
    if modern:
        return {'decomposition': {'tier_1': [{'domain': 'mobility', 'role': 'context', 'queries': questions}], 'tier_2': []}}
    return {'decomposition': {'profile_fields': [{'domain': 'mobility', 'role': 'context'}],
        'queries': [{'domains': ['mobility'], 'question': q} for q in questions]}}

@pytest.mark.parametrize('retention,count,expected', [(1,120,1),(60,120,60),(100,120,100),(100,7,7),(100,0,0)])
@pytest.mark.parametrize('query_count', [1,3])
def test_retention_fills_total_with_unique_stably_ranked_results(retention,count,expected,query_count):
    w = worker(retention=retention,count=count)
    parsed=w.parse_response(response(query_count))
    result=w.retrieve_pathways(parsed)
    evidence=result['evidence']['pathways']
    assert len(evidence)==expected
    assert len({item['pid'] for item in evidence})==expected
    assert [item['pid'] for item in evidence] == sorted(item['pid'] for item in evidence)

@pytest.mark.parametrize('modern',[True,False])
def test_query_guidance_is_soft_and_instructions_survive_repair(modern):
    calls=[]
    def llm(payload):
        calls.append(payload)
        return {} if len(calls)==1 else response(12,modern)
    w=worker(queries=2,instructions='Prioritize transport constraints.',modern=modern,llm=llm)
    result=w.generate_decomposition()
    assert len(result['queries'])==12
    assert len(calls)==2
    for call in calls:
        assert 'Use no more than 2 distinct retrieval queries' in call['system_message']
        assert 'ADDITIONAL DECOMPOSITION INSTRUCTIONS\nPrioritize transport constraints.' in call['system_message']
        assert 'There is no total Tier 1 query limit.' not in call['system_message']
        assert 'never more than 10' not in call['prompt']
    assert 'Correction required' in calls[-1]['prompt']

def test_default_guidance_and_empty_instructions():
    prompt,system=worker().read_contract()
    assert 'There is no total Tier 1 query limit.' in system
    assert 'TASK-WIDE QUERY GUIDANCE' not in system
    assert 'ADDITIONAL DECOMPOSITION INSTRUCTIONS' not in system

@pytest.mark.parametrize('value',[0,-1,True,1.5,'10'])
@pytest.mark.parametrize('field',['pathway_retention_limit','decomposition_query_limit'])
def test_invalid_settings_fail_before_retrieval(field,value):
    with pytest.raises(ValueError): normalize_decomposition_settings({field:value})

def test_backward_compatible_optional_design_instructions():
    original=_prompt()
    assert validate_agent_prompt_design(original)==original
    assert validate_agent_prompt_design({**original,'decomposition_instructions':'  '})==original
    assert validate_agent_prompt_design({**original,'decomposition_instructions':' Focus on constraints. '})['decomposition_instructions']=='Focus on constraints.'
    with pytest.raises(ValueError): validate_agent_prompt_design({**original,'decomposition_instructions':5})

def test_shared_retriever_has_no_cross_agent_limit_mutation():
    retriever=PathwayRetriever(PathwayRetrievalRegistry(encoder_factory=lambda _: Encoder()))
    for limit in [100,1,60]:
        w=worker(retention=limit,retriever=retriever)
        assert len(w.retrieve_pathways(w.parse_response(response()))['evidence']['pathways'])==limit
    assert retriever.settings.top_k==15
    assert retriever.registry.index_build_count==1

def test_cluster_runtime_propagation_and_child_independence():
    topology=pte.TopologyEditorState();pte.add_layer(topology)
    cluster=pte.add_cluster(topology,agent_count=3)
    children=pte.child_agents_for_cluster(topology,cluster.id)
    for i,child in enumerate(children):
        pte.save_node_settings(topology,child.id,label=child.id,settings={'profile':{'age':i+20},'pathways':pathways(1),'agent_prompt_design':_prompt()})
    before=deepcopy(topology.agent_descriptors)
    fields={'pathway_retention_limit','decomposition_query_limit'}
    pte.save_node_settings(topology,cluster.id,label='Group',settings={'pathway_retention_limit':100,'decomposition_query_limit':4},field_names=fields)
    for child in children:
        saved=topology.agent_descriptors[child.id]
        assert (saved['pathway_retention_limit'],saved['decomposition_query_limit'])==(100,4)
        assert saved['profile']==before[child.id]['profile']
        assert saved['pathways']==before[child.id]['pathways']
        assert saved['agent_prompt_design']==before[child.id]['agent_prompt_design']
        assert pte.get_layer(topology,1).node_form[child.id]['pathway_retention_limit']==100
    pte.save_node_settings(topology,children[0].id,label='Child',settings={'pathway_retention_limit':7})
    assert topology.agent_descriptors[children[1].id]['pathway_retention_limit']==100
    assert pte.get_layer(topology,1).cluster_form[cluster.id]['pathway_retention_limit']==100

def test_real_agent_passes_saved_settings_to_decomposition_and_retains_100():
    agent=_agent(1)
    agent.pathway_retention_limit=100;agent.decomposition_query_limit=2
    agent.configure_prompt_design({**agent.agent_prompt_design,'decomposition_instructions':'Prioritize transport constraints.'})
    agent.pathways=agent._normalize_owned_pathways(pathways(120))
    roles=_roles(1);seen=[]
    def decomposition(payload):
        seen.append(payload)
        return response(3)
    roles['decomposition']=decomposition
    def responder(payload):
        assert 'TASK-WIDE QUERY GUIDANCE' not in payload['prompt'] + payload['system_message']
        return {'outcome': {'key': 'YES', 'label': 'Yes'}, 'story': 'I choose yes.',
                'evidence_chain': ['P1'], 'reasoning_steps': [{'evidence_id': 'P1',
                'stage': 'decision', 'contribution': 'The mechanism informs the choice.'}]}
    roles['responder']=responder
    agent.configure_agentic_runtime(run_id='settings-test',llm_roles=roles,decomposition_contract_version=VERSION,
        retriever=PathwayRetriever(PathwayRetrievalRegistry(encoder_factory=lambda _: Encoder())))
    result=agent.dock_and_send()
    assert len(seen)==1
    assert 'Prioritize transport constraints.' in seen[0]['system_message']
    assert 'Use no more than 2' in seen[0]['system_message']
    assert len(result['reflection_decision']['decision']['tasks'][0]['pathways'])==100


def test_export_import_then_processor_materialization_preserves_settings():
    from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
    topology=pte.TopologyEditorState();pte.add_layer(topology)
    node=pte.add_node(topology,kind=pte.NODE_AGENT)
    design={**_prompt(),'decomposition_instructions':'Prioritize transport constraints.'}
    pte.save_node_settings(topology,node.id,label='Resident',settings={
        'agent_type':'resident','profile':{'mobility':'limited'},'pathways':pathways(2),
        'agent_prompt_design':design,'pathway_retention_limit':100,'decomposition_query_limit':4,
    })
    restored=pte.from_unified_network_json(pte.to_unified_network_json(topology))
    descriptor=restored.agent_descriptors[node.id]
    assert descriptor['pathway_retention_limit']==100
    assert descriptor['decomposition_query_limit']==4
    assert descriptor['agent_prompt_design']==design
    plan={'elements':[{**descriptor,'type':'agent'}],'abm':{},'network':{},
          'run_config':{'run_id':'retrieval-materialization','decision_points':1,
                        'ticks_per_decision_point':1,'reflection_ingestion':{'enabled':False}},
          'lifecycle':{'rules':[]}}
    engine=processor(plan,llm=lambda *_args,**_kwargs:'{}')
    engine._materialize_elements()
    agent=engine.elements[node.id]
    assert agent.pathway_retention_limit==100
    assert agent.decomposition_query_limit==4
    assert agent.agent_prompt_design['decomposition_instructions']=='Prioritize transport constraints.'


def test_cluster_runtime_rebase_refreshes_new_fields_preserving_other_edits():
    from simulation_engine.interface_designs import preview_element_workspace as pew
    state={}
    for field,value in [('pathway_retention_limit',8),('decomposition_query_limit',3),('memory_token_limit',123)]:
        pew.stage_runtime_input(state,'child',field,value)
        state[f'preview_element_runtime_{field}_child']=value
    state['topology_child_pathway_retention_limit']=8
    state['topology_child_decomposition_query_limit']=3
    pew.rebase_runtime_fields(state,'child',{'pathway_retention_limit':100,'decomposition_query_limit':None})
    assert pew.load_runtime_draft(state,'child')=={'memory_token_limit':123}
    assert 'preview_element_runtime_pathway_retention_limit_child' not in state
    assert 'topology_child_pathway_retention_limit' not in state
    assert 'topology_child_decomposition_query_limit' not in state
    assert state['preview_element_runtime_memory_token_limit_child']==123


def test_actual_preview_cluster_runtime_save_refreshes_child_drafts(tmp_path):
    from unittest.mock import patch
    import streamlit as st
    from simulation_engine.interface_designs import preview_element_workspace as pew
    from tests.test_preview_element_workspace import _preview_app, _temp_env, _button, _hierarchy_row_buttons, open_layer
    def inline_window(**kwargs):
        nav,editor=st.columns([1,3])
        kwargs['render_content'](nav,editor)
    with _temp_env(str(tmp_path)), patch.object(pew,'element_window',side_effect=inline_window):
        app=_preview_app().run(timeout=60)
        _button(app,'Add Layer').click().run(timeout=60)
        _button(app,'Add Agent Cluster').click().run(timeout=60)
        state=app.session_state['interface_plotly_topology_state']
        cluster=next(n for n in pte.get_layer(state,1).nodes if pte.node_kind(n)==pte.NODE_CLUSTER)
        children=pte.child_agents_for_cluster(state,cluster.id)
        child_id=children[0].id
        pew.stage_runtime_input(app.session_state,child_id,'pathway_retention_limit',7)
        pew.stage_runtime_input(app.session_state,child_id,'memory_token_limit',123)
        # Branches start closed: open the cluster's layer so its rows mount.
        open_layer(app)
        row=next(row for row in _hierarchy_row_buttons(app) if str(row.key)=='preview_element_select_'+cluster.id)
        row.click().run(timeout=60)
        _button(app,'Cluster runtime').click().run(timeout=60)
        assert not app.exception
        next(w for w in app.number_input if w.label=='Pathways to retain per task').set_value(100)
        next(w for w in app.number_input if w.label=='Maximum queries per task (guidance)').set_value(4)
        _button(app,'Decomposition subagent').click().run(timeout=60)
        _button(app,'Cluster runtime').click().run(timeout=60)
        assert next(w for w in app.number_input if w.label=='Pathways to retain per task').value==100
        _button(app,'Save shared runtime settings').click().run(timeout=60)
        assert not app.exception
        state=app.session_state['interface_plotly_topology_state']
        for child in children:
            assert state.agent_descriptors[child.id]['pathway_retention_limit']==100
            assert state.agent_descriptors[child.id]['decomposition_query_limit']==4
        assert pew.load_runtime_draft(app.session_state,child_id)=={'memory_token_limit':123}
        next(w for w in app.number_input if w.label=='Maximum queries per task (guidance)').set_value(None)
        _button(app,'Save shared runtime settings').click().run(timeout=60)
        assert not app.exception
        assert all(d['decomposition_query_limit'] is None for d in app.session_state['interface_plotly_topology_state'].agent_descriptors.values())



def test_retention_diagnostics_only_include_kept_pathways():
    from hashlib import sha256
    class VariedEncoder:
        def encode(self, texts, **kwargs):
            return np.array([[byte / 255 for byte in sha256(text.encode()).digest()] for text in texts])
    retriever=PathwayRetriever(PathwayRetrievalRegistry(encoder_factory=lambda _:VariedEncoder()))
    w=worker(retention=7,count=200,retriever=retriever)
    parsed=w.parse_response(response(12))
    result=w.retrieve_pathways(parsed)
    kept={p['pid'] for p in result['evidence']['pathways']}
    hits=result['retrieval']['hits']
    assert len(kept)==7
    assert len(hits)<7*12  # Some per-query candidates were actually discarded.
    assert {hit['pid'] for hit in hits}==kept
    assert len(result['retrieval']['queries'])==12
    assert all(hit['rank']>=1 for hit in hits)


def test_retention_is_required_to_be_integer_when_explicitly_supplied():
    # Only the query guidance accepts null; a missing retention uses 60.
    assert normalize_decomposition_settings({})['pathway_retention_limit']==60
    with pytest.raises(ValueError): normalize_decomposition_settings({'pathway_retention_limit':None})
