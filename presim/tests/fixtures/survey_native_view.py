"""Read-only browser fixture for native acceptance artifacts and partial-result rendering.

Loads the production survey UI and production graph functions without executing
the monolithic Pathway Builder page's project/sidebar initialization.
"""
import ast
import copy
import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from pre_simulation.pathway_builder.agents.chat_agent import enumerate_pathways, enumerate_profile_facts
from pre_simulation.pathway_builder.survey.ui import render_results, render_live
from pre_simulation.pathway_builder.survey.read_model import graph_interactions, graph_profile
from pre_simulation.pathway_builder.survey.results import export_csv
from pre_simulation.pathway_builder.survey import api
from pre_simulation.shared.project_manager.models import PreSimulationProjectStore

st.set_page_config(layout="wide")


@st.cache_resource
def graph_functions():
    source = Path(__file__).parents[2] / "pre_simulation/pathway_builder/memory_pathway_ui.py"
    tree = ast.parse(source.read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    wanted = {"render_graph", "update_graph", "_render_pathway_graph", "_build_pathway_route_dataframe",
              "_chat_graph_pathway_status", "_chat_graph_profile_fact_status"}
    pending = list(wanted)
    while pending:
        name = pending.pop()
        for n in ast.walk(functions[name]):
            if isinstance(n, ast.Name) and n.id in functions and n.id not in wanted:
                wanted.add(n.id)
                pending.append(n.id)
    constants = {"VARIABLE_RING_MIN_RADIUS", "VARIABLE_RING_ARC_SPACING", "PATHWAY_RING_GAP", "PATHWAY_RING_ARC_SPACING", "RING_START_ANGLE"}
    nodes = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
    nodes += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    env = {"st": st, "components": components, "pd": pd, "re": re, "json": json,
           "Network": Network, "enumerate_pathways": enumerate_pathways, "enumerate_profile_facts": enumerate_profile_facts,
           **{name: getattr(math, name) for name in ("atan2", "comb", "cos", "hypot", "pi", "sin")}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), env)
    return env


directory = Path(os.environ["SURVEY_NATIVE_FIXTURE"])
manifest = json.loads((directory / "manifest.json").read_text())
projects = PreSimulationProjectStore(Path(manifest["project_root"]))
view = api.read_survey_view(projects, manifest["project_id"], manifest["sim_id"])
st.title("Native survey harness acceptance")
partial = st.checkbox("Show deterministic partial results")
if partial:
    view = copy.deepcopy(view)
    first = next(iter(view["agents"].values()))
    first.update(answers=[], next_question_index=0, status="failed", error="Deterministic fixture failure", failed_question_id=view["plan"]["questions"][0]["question_id"])
    view["state"]["status"] = "failed"
    view["counts"] = {"completed": 2, "failed": 1, "cancelled": 0, "running": 0, "queued": 0}
st.caption(f"{view['state']['status']} · {view['counts']}")
chat, graph = st.columns([.6, .4], border=True)
with graph:
    st.selectbox("Completed run", [view["request"]["completed_run_id"]])
    st.selectbox("sim_id", [view["state"]["sim_id"]])
    qid = st.selectbox("Question_id", [q["question_id"] for q in view["plan"]["questions"]])
    aid = st.selectbox("Agent profile", list(view["agents"]))
    functions = graph_functions()
    source = next(s for s in view["request"]["agents"] if s["agent_id"] == aid)
    interactions = graph_interactions(view["agents"][aid], qid)
    retrieved, used = functions["_chat_graph_pathway_status"](interactions)
    selected, used_facts = functions["_chat_graph_profile_fact_status"](interactions)
    functions["_render_pathway_graph"](graph_profile(source, view["agents"][aid]), source["pathways"], interaction_nodes=interactions,
        retrieved_pathway_ids=retrieved, used_pathway_ids=used, selected_profile_fact_ids=selected, used_profile_fact_ids=used_facts)
    st.dataframe(functions["_build_pathway_route_dataframe"](source["pathways"], interactions), hide_index=True)
with chat:
    with st.container(height=520):
        if view["state"]["status"] in {"completed", "failed", "cancelled"}:
            render_results(view, qid)
        else:
            render_live(projects, manifest["project_id"], manifest["sim_id"], view)
    st.download_button("Download CSV", export_csv(view), file_name="survey.csv")
