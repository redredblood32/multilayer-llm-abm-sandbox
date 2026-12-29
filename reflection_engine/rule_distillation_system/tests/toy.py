"""The published 24-person early evacuation example as a Reflection handoff."""
RAW = [
    (1, 1, "High", "No",  ["warning", "trust=High", "roads cut=High", "pathway"], "E"),
    (2, 1, "High", "Yes", ["warning", "trust=High", "pathway"], "E"),
    (3, 1, "Low",  "No",  ["warning", "roads cut=High", "kids=Yes", "pathway"], "E"),
    (4, 1, "High", "Yes", ["warning", "trust=High", "roads cut=High", "kit=Yes", "pathway"], "E"),
    (5, 1, "Low",  "Yes", ["trust=Low", "kit=Yes", "pathway"], "S"),
    (6, 1, "Low",  "No",  ["warning", "trust=Low", "prep time=Yes", "kit=No", "pathway"], "S"),
    (7, 1, "High", "No",  ["warning", "roads cut=High", "pathway"], "E"),
    (8, 1, "High", "Yes", ["warning", "trust=High", "kit=Yes", "pathway"], "E"),
    (9, 1, "Low",  "No",  ["warning", "trust=Low", "roads cut=High", "pathway"], "S"),
    (10, 1, "Low", "Yes", ["warning", "kids=Yes", "roads cut=High", "prep time=Yes", "pathway"], "E"),
    (11, 1, "High", "No", ["trust=High", "warning", "pathway"], "E"),
    (12, 1, "Low", "Yes", ["trust=Low", "prep time=Yes", "pathway"], "S"),
    (13, 0, "High", "No",  ["trust=High", "roads cut=High", "pathway"], "E"),
    (14, 0, "High", "Yes", ["kit=Yes", "prep time=Yes", "pathway"], "S"),
    (15, 0, "Low",  "No",  ["prep time=Yes", "trust=Low", "pathway"], "S"),
    (16, 0, "Low",  "Yes", ["kit=Yes", "trust=Low", "roads cut=Low", "pathway"], "S"),
    (17, 0, "High", "Yes", ["prep time=Yes", "kit=Yes", "trust=High", "pathway"], "S"),
    (18, 0, "Low",  "No",  ["trust=Low", "pathway"], "S"),
    (19, 0, "High", "No",  ["trust=High", "roads cut=High", "kids=Yes", "pathway"], "E"),
    (20, 0, "Low",  "Yes", ["trust=Low", "kit=Yes", "prep time=Yes", "pathway"], "S"),
    (21, 0, "High", "Yes", ["kit=Yes", "trust=High", "pathway"], "S"),
    (22, 0, "Low",  "No",  ["roads cut=High", "trust=Low", "kids=Yes", "pathway"], "S"),
    (23, 0, "High", "No",  ["trust=High", "prep time=Yes", "roads cut=High", "pathway"], "E"),
    (24, 0, "Low",  "Yes", ["prep time=Yes", "kit=Yes", "trust=Low", "pathway"], "S"),
]

from ..settings import Study, MethodSettings


def fixture():
    agents, profiles, assignments = [], {}, []
    opts = [dict(key=k,label=k) for k in ("E","S")]
    for i,w,trust,kit,chain,choice in RAW:
        fp = f"person{i:02d}"
        profile = {"trust":trust,"kit":kit}
        profiles[fp] = profile
        arm = "warned" if w else "unwarned"
        assignments.append(dict(agent_id=i,arm=arm))
        shown = sorted({v for v in chain if "=" in v} | {f"trust={trust}", f"kit={kit}"})
        facts = [dict(fact_id=f"V{j}",domain=v.split("=")[0],value=v.split("=")[1])
                 for j,v in enumerate(shown,1)]
        aliases = {v:f"V{j}" for j,v in enumerate(shown,1)}
        aliases.update(pathway="P1",warning="M1")
        cited = [aliases[v] for v in chain]
        task = dict(task_id="T1",task_ordinal=1,answer_slot_id="evacuate",kind="question",
                    answer_slot_basis=dict(authored_item_id="evacuate",authored_text_sha256="text",basis_sha256="slot"),
                    title="Evacuate?",instruction="Choose.",outcome_contract=dict(mode="catalogue",options=opts),
                    status="completed",answer=dict(key=choice,label=choice,raw=choice),profile_facts=facts,
                    pathways=[dict(evidence_id="P1",variables=["trust"])],answer_ledger=[],
                    responder=dict(evidence_chain=cited,reasoning_steps=[
                        dict(evidence_id=a,stage=("decision" if j==len(cited)-1 else "framing" if j==0 else "narrowing"))
                        for j,a in enumerate(cited)]))
        memory = [dict(memory_id="M1",event_type="warning")] if w else []
        dc = dict(decision_context_id=f"ctx{i:02d}",decision_point=1,tick=1,tasks=[task],
                  memory_view=memory,surroundings=[])
        agents.append(dict(agent_id=i,agent_type="Citizen",profile_fingerprint=fp,decisions=[dc]))
    handoff = dict(schema_version="reflection_signals.v2",contract_revision="test",run_id="toy",agents=agents)
    fast = MethodSettings(permutations=9,topup_permutations=19,bootstrap=19,topup_bootstrap=29,
                          refit_bootstrap=3,stability_seeds=2,learning_draws=2)
    return handoff,Study(layout="between_person",trait_order=("trust","kit"),profiles=profiles,assignments=tuple(assignments),settings=fast)

