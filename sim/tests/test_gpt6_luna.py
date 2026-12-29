"""GPT-6 Luna selection and wire contracts shared by Simulation and Reflection."""
from copy import deepcopy

import pytest

from simulation_engine.llm import llm_model_capabilities_sim_engine as sim
from simulation_engine.llm import llm_router_sim_engine as router
from reflection_engine.Reflection_engine_main.llm import llm_model_capabilities_reflection as reflection
from reflection_engine.Reflection_engine_main.llm import llm_router_reflection as reflection_router


@pytest.mark.parametrize('provider,model', [('openai','gpt-6-luna'),('openrouter','openai/gpt-6-luna')])
def test_catalogue_aliases_and_locked_descriptors(provider,model):
    assert reflection.MODEL_CAPABILITIES is sim.MODEL_CAPABILITIES
    assert model in reflection.provider_models(provider)
    aliases=sim.model_aliases_by_provider()[provider]
    assert aliases['gpt6luna']==model
    assert aliases['luna'].endswith('gpt-5.6-luna')
    capability=sim.get_model_capability(provider,model)
    assert capability.reasoning.default=='medium'
    assert capability.max_output_tokens==128000
    descriptor={'provider':provider,'model':model,'timeout':120,'request_kwargs':{'max_tokens':128000,'reasoning_effort':'high'},'concurrent_requests':1,'api_key_status':'available'}
    assert sim.validate_sim_engine_llm_descriptor(descriptor)==descriptor
    assert reflection.validate_reflection_llm_descriptor(descriptor)==descriptor
    configuration=reflection.default_reflection_llm_configuration()
    for role in reflection.REFLECTION_LLM_ROLES:
        configuration[role]=deepcopy(descriptor)
    assert reflection.validate_reflection_llm_configuration(configuration)==configuration
    for invalid in [128001,True,0]:
        invalid_descriptor=deepcopy(descriptor)
        invalid_descriptor['request_kwargs']['max_tokens']=invalid
        with pytest.raises((ValueError, TypeError)):
            reflection.validate_reflection_llm_descriptor(invalid_descriptor)
    invalid_descriptor=deepcopy(descriptor)
    invalid_descriptor['request_kwargs']['temperature']=0.5
    with pytest.raises(ValueError, match='[Uu]nsupported'):
        sim.validate_sim_engine_llm_descriptor(invalid_descriptor)


@pytest.mark.parametrize('provider_class,model', [
    (router.SimulationEngineOpenAIProvider,'gpt-6-luna'),
    (reflection_router.ReflectionOpenAIProvider,'gpt-6-luna'),
    (router.SimulationEngineOpenRouterProvider,'openai/gpt-6-luna'),
    (reflection_router.ReflectionOpenRouterProvider,'openai/gpt-6-luna'),
])
@pytest.mark.parametrize('effort',['off','low','medium','high','xhigh','max'])
def test_wire_payloads_and_filters(provider_class,model,effort):
    client=provider_class(model,{'apikey':'test-key'})
    payload,_=client._payload('Return a JSON object.',request_kwargs={
        'reasoning_effort':effort,'max_tokens':4096,'seed':17,'temperature':0.7,'top_p':0.9,
        'presence_penalty':0.0,'frequency_penalty':0.0,'stop':['END'],
    })
    native='none' if effort=='off' else effort
    if model.startswith('openai/'):
        assert payload['reasoning']=={'effort':native}
        assert payload['max_tokens']==4096
    else:
        assert payload['reasoning_effort']==native
        assert payload['max_completion_tokens']==4096
        assert 'max_tokens' not in payload
    assert payload['model']==model and payload['seed']==17
    assert not {'temperature','top_p','presence_penalty','frequency_penalty','stop'}.intersection(payload)
    with pytest.raises(ValueError,match='128000'):
        client._payload('JSON',request_kwargs={'reasoning_effort':effort,'max_tokens':128001})


def test_reflection_ui_can_select_and_lock_luna6_for_both_roles():
    from streamlit.testing.v1 import AppTest
    from reflection_engine.tests.test_reflection_llm_panel_streamlit import PANEL_APP, _buttons, _selectboxes, _numbers
    app=AppTest.from_string(PANEL_APP).run()
    for index in range(2):
        _buttons(app,'Confirm provider')[0].click().run()
        _selectboxes(app,'Model')[index].set_value('openai/gpt-6-luna').run()
        _selectboxes(app,'Reasoning effort')[index].set_value('high').run()
        maximum=_numbers(app,'Maximum output tokens')[index]
        assert maximum.max==128000
        _buttons(app,'Save model settings')[0].click().run()
        assert not app.exception
    bundle=app.session_state['test_llm_bundle']
    assert bundle['all_locked'] is True
    for role in reflection.REFLECTION_LLM_ROLES:
        assert bundle[role]['model']=='openai/gpt-6-luna'
        assert bundle[role]['request_kwargs']['reasoning_effort']=='high'
        assert 'temperature' not in bundle[role]['request_kwargs']
