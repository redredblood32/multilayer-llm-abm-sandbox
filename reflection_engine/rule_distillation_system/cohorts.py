"""Build method-specific cohorts without changing the user's cohort criteria."""
from collections import Counter, defaultdict
from dataclasses import asdict
import math

from scipy.stats import chi2_contingency, fisher_exact
from reflection_engine.Reflection_engine_main.comparability_ingestion import INDEX_SCHEMA_VERSION
from reflection_engine.Reflection_engine_main.comparability_cohorts import build_comparison_cohorts, DEFAULT_COMPARABILITY_CONTROLS, normalize_comparability_controls
from .contracts import Decision, digest
from .handoff.reader import read_handoff
from .handoff.observations import collect

from .settings import METHOD_VERSION
from . import worlds as parallel

CONTROLS = dict(DEFAULT_COMPARABILITY_CONTROLS, abm_colour=False)


def missing_stats(rows, missing, roster_known, *, independent=True):
    complete = Counter(r.arm for r in rows)
    absent = Counter(r.get("arm") for r in missing)
    arms = sorted(set(complete) | set(absent), key=str)
    table = [[complete[a], absent[a]] for a in arms]
    p = None
    if independent and len(arms) > 1 and sum(absent.values()) and sum(complete.values()):
        p = float(fisher_exact(table)[1] if len(arms) == 2 else chi2_contingency(table)[1])
    rate = len(missing) / (len(rows) + len(missing))
    return dict(by_arm=[dict(arm=a, completed=complete[a], missing=absent[a]) for a in arms],
                observed_rate=rate, roster_known=roster_known, p=p,
                selection=rate > .2 or (p is not None and p < .05))


def menu_catalog(parents, indexed):
    """Partition each selected-controls cohort into exact outcome spaces."""
    catalog = {}
    for parent_id, parent in parents.items():
        by_menu = defaultdict(list)
        for oid in parent["observation_ids"]:
            by_menu[indexed[oid]["action_space_id"]].append(oid)
        for menu, ids in sorted(by_menu.items()):
            signature = digest(["rule_menu.v2", parent["signature_sha256"], menu])
            card_id = "COH_" + signature[:24]
            if card_id in catalog:
                raise ValueError("Menu card identity collision")
            rows = [indexed[i] for i in ids]
            catalog[card_id] = dict(parent, parent_cohort_id=parent_id,
                parent_signature=parent["signature_sha256"], signature_sha256=signature,
                observation_ids=ids, action_space_ids=[menu],
                decision_points=sorted({r["decision_point"] for r in rows}),
                routed_task_ids=sorted({r["routed_task_id"] for r in rows}))
    return catalog


def prepare(source, study, controls=None, *, version=1):
    designed = controls is not None
    controls = normalize_comparability_controls(controls if designed else CONTROLS)
    pooled = designed and version == 2
    if not controls["agent_type"]:
        raise ValueError("Agent family is required")
    if not pooled and not all(controls[k] for k in ("agent_type", "decision_point", "routed_task_id", "action_space_id")):
        raise ValueError("Agent family, decision point, routed task and action space are required boundaries")
    if study.colour_is_design and controls["abm_colour"]:
        raise ValueError("Choose either a colour split or a colour design arm")
    header, agents, records, sha = read_handoff(source)
    within = study.layout == "within_person"
    roster = [] if within else None
    index_rows, answers, details, coverage = collect(header, agents, records, study, designed=designed,
                                                     selected_controls=pooled, roster=roster)
    run_id = header["run_id"]
    world_types, world_order = (parallel.world_types(study), parallel.world_order(study, roster)) if within else ((), [])
    checks = parallel.design_checks(roster, study) if within else None
    indexed = {row["observation_id"]: row for row in index_rows}
    if pooled:
        for oid, row in indexed.items():
            task = "TASK_" + digest([row[k] for k in ("source_authored_item_id",
                "source_authored_text_sha256", "source_answer_slot_id", "source_answer_slot_basis_sha256")])
            details[oid].update(routed_task_id=row["routed_task_id"], action_space_id=row["action_space_id"],
                                task_key=task, decision_point=row["decision_point"])
            row["routed_task_id"] = task
            if oid in answers:
                answers[oid].context = (row["decision_point"], task)
    index = dict(schema_version=INDEX_SCHEMA_VERSION, run_id=run_id, observations=index_rows)
    comparison = build_comparison_cohorts(index, controls)
    catalog = comparison["cohort_catalog"]
    if pooled:
        parent_answers = {pid: sum(i in answers for i in group["observation_ids"]) for pid, group in catalog.items()}
        catalog = menu_catalog(catalog, indexed)
    if designed:
        for row in comparison["ineligible_observations"]:
            oid = row["observation_id"]
            if pooled:
                row = dict(row, task_key=row["routed_task_id"], routed_task_id=details[oid]["routed_task_id"])
            coverage.append(dict(id=oid, arm=details[oid]["arm"], status=details[oid]["status"], **row))
    planned = defaultdict(list)
    if study.expected is not None:
        seen = set()
        membership = {oid: cid for cid, c in catalog.items() for oid in c["observation_ids"]}
        excluded = {row["id"] for row in coverage}
        for slot in study.expected:
            oid, cid = slot["observation_id"], slot["cohort_id"]
            if oid in seen or (oid in membership and membership[oid] != cid):
                raise ValueError(f"Inconsistent roster entry {oid}")
            seen.add(oid)
            if oid not in membership and oid not in excluded:
                if cid in catalog:
                    planned[cid].append(dict(id=oid, arm=slot.get("arm"), status="never_answered"))
                else:
                    coverage.append(dict(id=oid, cohort_id=cid, reason="planned cohort has no recorded task"))
        if membership.keys() - seen:
            raise ValueError("Complete expected roster omits recorded tasks")
    options_by_item = defaultdict(Counter)
    for group in catalog.values():
        first = details[group["observation_ids"][0]]
        options_by_item[tuple(group["agent_types"]), tuple(group["decision_points"]), first["item"]][tuple(first["options"])] += sum(i in answers for i in group["observation_ids"])
    decisions = []
    for cid, group in catalog.items():
        ids = group["observation_ids"]
        first = details[ids[0]]
        rows = [answers[i] for i in ids if i in answers]
        missing = [dict(id=i, **details[i]) for i in ids if i not in answers] + planned[cid]
        distinct = {r.person for r in rows if r.person is not None}
        counts = Counter(r.choice for r in rows)
        support = Counter({c: len({r.person for r in rows if r.choice == c and r.person}) for c in counts}) if within else counts
        threshold = max(5, math.ceil(.1 * (len(distinct) if within else len(rows))))
        key = tuple(group["agent_types"]), tuple(group["decision_points"]), first["item"]
        people = [details[i].get("person") for i in ids] if pooled else []
        independent = not pooled or (all(people) and len(set(people)) == len(people) and not planned[cid])
        stats = missing_stats(rows, missing, study.expected is not None, independent=independent)
        if pooled and not independent and missing:
            stats["unavailable"] = "An independent-person missingness test requires one identified observation per person"
        flags = []
        if len(options_by_item[key]) > 1: flags.append("narrowed_options")
        if first["item"] in study.routed_items: flags.append("routed_cohort")
        if stats["selection"]: flags.append("selection")
        if not pooled and len({r.agent for r in rows}) != len(rows):
            flags.append("repeated_agent_in_decision")
        meta = dict(cohort_id=cid, signature_sha256=group["signature_sha256"], controls=controls,
            agent_type=key[0][0], decision_point=key[1][0], item_id=first["item"], title=first["title"],
            routed_task_id=group["routed_task_ids"][0], action_space_id=group["action_space_ids"][0],
            option_set_share=(options_by_item[key][tuple(first["options"])]/sum(options_by_item[key].values())
                              if sum(options_by_item[key].values()) else None),
            options=first["options"], option_counts={k:counts[k] for k in first["options"]},
            answers=len(rows), persons=len(distinct), arms=stats["by_arm"], missing=stats,
            arm_layout=study.layout, randomized=study.randomized, gate_threshold=threshold,
            gate_passed=sum(n >= threshold for n in support.values()) >= 2, flags=flags,
            coverage=dict(person=sum(r.person is not None for r in rows), profile=sum(r.profile is not None for r in rows),
                          parsed_chain=sum(r.parsed for r in rows), catalogue=sum(bool(r.shown) for r in rows)))
        if designed:
            meta.update(enabled_values=group["enabled_values"], offered_options=first["option_labels"],
                        copy_counts=dict(Counter(details[i]["agent_type"] for i in ids)))
        if pooled:
            titles = sorted({str(details[i]["title"] or details[i]["item"]) for i in ids})
            items = sorted({details[i]["item"] for i in ids})
            parent = comparison["cohort_catalog"][group["parent_cohort_id"]]
            total = parent_answers[group["parent_cohort_id"]]
            meta.update(parent_cohort_id=group["parent_cohort_id"], parent_signature=group["parent_signature"],
                        menu_card_id=cid, decision_points=list(key[1]), tasks=titles, item_ids=items,
                        item_id=", ".join(items), title=" / ".join(titles),
                        routed_task_ids=sorted({details[i]["routed_task_id"] for i in ids}),
                        task_keys=group["routed_task_ids"], option_set_share=len(rows)/total if total else None,
                        observation_context={i: {k: details[i][k] for k in
                            ("decision_point", "task_key", "routed_task_id", "action_space_id")} for i in ids})
            meta["routed_task_id"] = meta["routed_task_ids"][0] if len(meta["routed_task_ids"]) == 1 else None
            meta["decision_point"] = key[1][0] if len(key[1]) == 1 else None
            if len(parent["action_space_ids"]) > 1 and "narrowed_options" not in flags:
                flags.append("narrowed_options")
            if set(items).intersection(study.routed_items) and "routed_cohort" not in flags:
                flags.append("routed_cohort")
        if within and meta.get("agent_type") in world_types:
            meta["worlds"] = parallel.world_summary(rows, missing, first["options"], world_order,
                                                    parallel.roster_counts(study))
        if "worlds" in meta:
            if checks.get("local") is not None:
                meta["analysis_scope"] = "per_world.v1"
                meta["worlds"]["identity"] = checks
            if checks.get("paired_available", True):
                meta["worlds"]["reached_test"] = parallel.reached_test(rows, missing, roster, world_order, study.settings, cid)
            else:
                meta["worlds"].update(pairs=[], in_all_worlds=0)
                meta["worlds"]["reached_test"] = dict(family="selection_reached", p=None, unavailable=checks["reason"])
        decisions.append(Decision(meta, rows, missing))
    if within:
        parallel.adjust_reached(decisions)
    provenance = dict(source_sha256=sha, contract_revision=header.get("contract_revision"),
                      study_sha256=digest(asdict(study)), method_version=METHOD_VERSION,
                      trait_order=list(study.trait_order), focus_traits=study.focus_traits, concept_map=study.concept_map, settings=asdict(study.settings), controls=controls)
    if pooled:
        provenance["cohort_version"] = 2
    if within:
        provenance["design_checks"] = checks
        if checks.get("local") is not None:
            provenance["analysis_scope"] = "per_world.v1"
    return run_id, decisions, coverage, provenance
