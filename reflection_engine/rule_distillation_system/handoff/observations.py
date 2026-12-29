"""Project task dispositions into Reflection's exact comparability identity domain."""

from reflection_engine.Reflection_engine_main import comparability_ingestion as ci
from ..contracts import Answer
from .grounding import ground, prior_state, profile_table, landed_before


def collect(header, agents, records, study, *, designed=False, selected_controls=False, roster=None):
    """When `roster` is a list, append one identity record per agent for the pre-fit design checks."""
    profiles = profile_table(records("harness_trace_table"), study.profiles)
    colours = ci.build_decision_colour_index({"simulation_context": {
        k: list(records(k)) for k in ("grid_state_table", "agent_placement_table")}})
    assignments = {}
    for item in study.assignments:
        key = (item["agent_id"], item.get("decision_point"))
        if key in assignments:
            raise ValueError(f"Duplicate assignment {key}")
        assignments[key] = item["arm"]
    index_rows, answers, detail, coverage = [], {}, {}, []
    contexts, identities, agents_seen = set(), set(), set()
    inbound_sources = {}
    seen_types, unused_assignments = set(), set(assignments)
    for agent in agents:
        agent_id = agent["agent_id"]
        if agent_id in agents_seen:
            raise ValueError(f"Duplicate agent {agent_id}")
        agents_seen.add(agent_id)
        unused_assignments.discard((agent_id, None))
        seen_types.add(agent["agent_type"])
        agent_type = study.type_groups.get(agent["agent_type"], agent["agent_type"])
        if roster is not None:
            entry = dict(agent_id=agent_id, agent_type=agent["agent_type"], person=agent.get("profile_fingerprint"),
                         arm=assignments.get((agent_id, None)),
                         assigned=any(key[0] == agent_id for key in assignments), task_persons=set())
            roster.append(entry)
        full = ci.build_full_task_identity(agent_type)
        source_full = ci.build_full_task_identity(agent["agent_type"]) if selected_controls else full
        prior = {}
        for dc in sorted(agent["decisions"], key=lambda d: (d["decision_point"], d["tick"])):
            ctx, dp = dc["decision_context_id"], dc["decision_point"]
            if ctx in contexts:
                raise ValueError(f"Duplicate decision context {ctx}")
            contexts.add(ctx)
            unused_assignments.discard((agent_id, dp))
            unused_assignments.discard((agent_id, None))
            arm = assignments.get((agent_id, dp), assignments.get((agent_id, None)))
            colour = colours.get(ctx)
            if study.colour_is_design:
                if arm is not None and arm != colour:
                    raise ValueError("Recorded arm disagrees with design colour")
                arm = colour
            completed = {t["task_id"]: t for t in dc["tasks"] if t.get("status") == "completed" and isinstance(t.get("answer"), dict) and "key" in t["answer"]}
            for task in sorted(dc["tasks"], key=lambda t: t["task_ordinal"]):
                oid = ctx + "::" + task["task_id"]
                if roster is not None and task.get("profile_fingerprint") not in (None, entry["person"]):
                    entry["task_persons"].add(task["profile_fingerprint"])
                if oid in identities:
                    raise ValueError(f"Duplicate observation {oid}")
                identities.add(oid)
                status = task["status"]
                basis = task.get("answer_slot_basis") or {}
                authored = basis.get("authored_item_id")
                contract = task.get("outcome_contract")
                if not contract or contract.get("mode") != "catalogue" or authored in study.assigned_items:
                    excluded = dict(id=oid, status=status, reason="open, assigned or unavailable action space")
                    if designed:
                        excluded.update(arm=arm, agent_type=agent["agent_type"], decision_point=dp)
                    coverage.append(excluded)
                    continue
                action = ci.normalize_action_space(contract)
                options = [v["key"] for v in action["options"]]
                if len(options) < 2 and not designed:
                    coverage.append(dict(id=oid, status=status, reason="single offered option"))
                    continue
                parent = ci._parent_provenance(task)
                action_id, _ = ci._identity("AS", action["identity_signature"])
                routed, _ = ci._identity("RT", dict(algorithm="routed_task_identity.v2",
                    full_task_id=source_full["full_task_id"], **parent, action_space_id=action_id))
                observation = dict(observation_id=oid, agent_id=agent_id, agent_type=full["agent_type_label"],
                    decision_point=dp, decision_context_id=ctx, tick=dc["tick"], abm_colour=colour,
                    full_task_id=full["full_task_id"], routed_task_id=routed, action_space_id=action_id,
                    task_id=task["task_id"], contacted_before_decision=False, **parent)
                index_rows.append(observation)
                detail[oid] = dict(options=options, item=authored, title=task.get("title"), arm=arm,
                                   status=status, agent_id=agent_id)
                if designed:
                    detail[oid].update(agent_type=agent["agent_type"], option_labels=action["options"])
                if selected_controls:
                    detail[oid]["person"] = task.get("profile_fingerprint") or agent.get("profile_fingerprint")
                answer = task.get("answer")
                choice = answer.get("key") if isinstance(answer, dict) else None
                if status == "completed" and (choice not in options or
                        answer.get("label") != action["options"][options.index(choice)]["label"]):
                    detail[oid]["status"] = "invalid_answer"
                if designed or detail[oid]["status"] == "completed":
                    inbound_sources[oid] = {m.get("source_agent_id") for m in (dc.get("memory_view") or [])
                                            if landed_before(m, dc)}
                if detail[oid]["status"] != "completed":
                    continue
                fp = task.get("profile_fingerprint") or agent.get("profile_fingerprint")
                if fp and agent.get("profile_fingerprint") not in (None, fp) and not (roster is not None and study.type_groups):
                    raise ValueError(f"Conflicting person identity on {oid}")
                profile = profiles.get(fp)
                history = prior_state(dc, task, prior, completed, study)
                if colour is not None and not study.colour_is_design:
                    history["colour"] = colour
                answers[oid] = Answer(oid, agent_id, fp, arm, choice, profile, history,
                                      *ground(task, dc, profile, study))
                prior[f"answer@DP{dp}:{authored}"] = choice
    if designed and set(study.type_groups) - seen_types:
        raise ValueError("A declared family refers to an unknown agent type")
    if designed and unused_assignments:
        raise ValueError("An arm assignment refers to an unknown agent or decision point")
    for obs in index_rows:
        oid = obs["observation_id"]
        if oid in inbound_sources:
            obs["contacted_before_decision"] = bool((inbound_sources[oid] & agents_seen) - {obs["agent_id"]})
        if oid in answers:
            answers[oid].history["contacted_before_decision"] = obs["contacted_before_decision"]
    if not agents_seen:
        raise ValueError("Reflection Signals handoff contains no agents")
    return index_rows, answers, detail, coverage
