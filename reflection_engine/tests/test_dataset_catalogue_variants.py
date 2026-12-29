"""Global catalogue views retain authored variants and canonical ordering."""
from copy import deepcopy
import json

import pytest

from reflection_engine.Reflection_engine_main.comparability_ingestion import build_comparability_index
from reflection_engine.Reflection_engine_main.dataset_measurement import _bounded_catalogue_merge
from reflection_engine.Reflection_engine_main.reflection_measurement import ReflectionMeasurementError
from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import build_fixture


def test_merge_matches_legacy_title_variants_and_first_casing_across_resume():
    source=build_fixture("smoke")
    source["simulation_context"]={}
    first=deepcopy(source["agents"][0]);second=deepcopy(first)
    source["agents"]=[first,second]
    for agent,agent_id,title,dp,uppercase in ((first,500,"Zeta task",2,False),(second,10,"Alpha task",1,True)):
        agent["agent_id"]=agent_id
        agent["agent_type"]="Citizen" if uppercase else "citizen"
        agent["decisions"]=agent["decisions"][:1]
        decision=agent["decisions"][0]
        decision.update(decision_context_id=f"context_{dp}",decision_point=dp,tick=dp,memory_view=[])
        for task in decision["tasks"]:
            task["title"]=title
            for option in task["outcome_contract"]["options"]:
                option["label"]=option["label"].upper() if uppercase else option["label"].lower()
            task["answer"]["label"]=next(option["label"] for option in task["outcome_contract"]["options"] if option["key"]==task["answer"]["key"])
    expected=build_comparability_index(source)
    actual={};ordering={}
    # Agent traversal is deliberately different from the comparison algorithm's
    # chronological ordering. Persist/reload ordering as a preparation resume.
    for agent in source["agents"]:
        incoming=build_comparability_index({**source,"agents":[agent]})
        _bounded_catalogue_merge(actual,incoming,ordering)
        actual=json.loads(json.dumps(actual));ordering=json.loads(json.dumps(ordering))
    for name in ("full_task_catalog","routed_task_catalog","action_space_catalog"):
        for row in actual[name].values():
            ids=[row["routed_task_id"]] if name=="routed_task_catalog" else row["routed_task_ids"]
            row["observation_count"]=sum(observation["routed_task_id"] in ids for observation in expected["observations"])
    assert actual=={name:expected[name] for name in actual}
    assert all("Alpha task" in row["display_label"] for row in actual["routed_task_catalog"].values())
    assert next(iter(actual["full_task_catalog"].values()))["agent_type_label"]=="Citizen"


def test_merge_refuses_distinct_full_digests_under_same_short_identity():
    incoming=build_comparability_index(build_fixture("smoke"))
    actual={};_bounded_catalogue_merge(actual,deepcopy(incoming))
    changed=deepcopy(incoming)
    next(iter(changed["routed_task_catalog"].values()))["signature_sha256"]="0"*64
    with pytest.raises(ReflectionMeasurementError,match="truncated identity collision"):
        _bounded_catalogue_merge(actual,changed)
