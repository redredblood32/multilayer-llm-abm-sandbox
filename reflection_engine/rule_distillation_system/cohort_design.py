"""No-fit catalogue and reproducible selection for decision-rule jobs."""
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone

from .contracts import digest
from .settings import Study


def distribution(prepared, study, repeats):
    groups = {}
    persons = set()
    for dec in prepared.decisions:
        meta = dec.meta
        persons.update(row.person for row in dec.rows if row.person)
        options = meta["option_counts"]
        arms = []
        for arm in meta["arms"]:
            counts = Counter(r.choice for r in dec.rows if r.arm == arm["arm"])
            arms.append(dict(arm, option_counts={k: counts[k] for k in options}))
        groups[meta["cohort_id"]] = dict(
            signature_sha256=meta["signature_sha256"], criteria=meta["enabled_values"],
            task=meta["title"], item=meta["item_id"], answers=meta["answers"], persons=meta["persons"],
            distribution=[dict(opt, count=options[opt["key"]],
                               share=options[opt["key"]] / meta["answers"] if meta["answers"] else None)
                          for opt in meta["offered_options"]],
            completed_ids=[r.id for r in dec.rows],
            missing=[{k: row.get(k) for k in ("id", "status", "arm")} for row in dec.missing],
            copies=meta["copy_counts"], arms=arms, gate_passed=meta["gate_passed"],
            gate_threshold=meta["gate_threshold"], fit=meta["fit"])
        if "worlds" in meta:  # within-person studies only, so earlier frozen previews keep their digest
            groups[meta["cohort_id"]]["worlds"] = meta["worlds"]
        if "world_fits" in meta:
            groups[meta["cohort_id"]].update(world_fits=meta["world_fits"], analysis_scope="per_world.v1")
    if prepared.provenance.get("cohort_version") == 2:
        catalog = parent_distribution(prepared, study, repeats, groups, persons)
    else:
        catalog = dict(schema="rule_cohort_preview.v1", run_id=prepared.run_id,
                source_sha256=prepared.provenance["source_sha256"], study=asdict(study),
                controls=prepared.provenance["controls"], repeat_evidence=repeats, cohorts=groups,
                coverage=prepared.coverage, summary=dict(answers=sum(g["answers"] for g in groups.values()),
                persons=len(persons), cohorts=len(groups), pass_gate=sum(g["gate_passed"] for g in groups.values())))
    if "design_checks" in prepared.provenance:
        catalog["worlds"] = prepared.provenance["design_checks"]
    if "analysis_scope" in prepared.provenance:
        catalog["analysis_scope"] = prepared.provenance["analysis_scope"]
    return catalog


def parent_distribution(prepared, study, repeats, menus, persons):
    parents, members = {}, defaultdict(set)
    for decision in prepared.decisions:
        meta = decision.meta
        pid, cid = meta["parent_cohort_id"], meta["menu_card_id"]
        menu = menus[cid]
        menu.update(menu_card_id=cid, parent_cohort_id=pid, action_space_id=meta["action_space_id"],
                    observation_context=meta["observation_context"], decision_points=meta["decision_points"],
                    tasks=meta["tasks"])
        parent = parents.setdefault(pid, dict(signature_sha256=meta["parent_signature"], criteria=menu["criteria"],
            decision_points=set(), tasks=set(), menus={}, completed_ids=[], missing=[], eligible_menus=0))
        parent["decision_points"].update(menu["decision_points"])
        parent["tasks"].update(menu["tasks"])
        parent["menus"][cid] = menu
        parent["completed_ids"].extend(menu["completed_ids"])
        parent["missing"].extend(menu["missing"])
        parent["eligible_menus"] += menu["fit"]["status"] == "eligible"
        members[pid].update(r.person for r in decision.rows if r.person)
    for pid, parent in parents.items():
        for field in ("decision_points", "tasks", "completed_ids"):
            parent[field] = sorted(parent[field])
        parent.update(answers=len(parent["completed_ids"]), persons=len(members[pid]))
    return dict(schema="rule_cohort_preview.v2", run_id=prepared.run_id,
                source_sha256=prepared.provenance["source_sha256"], study=asdict(study),
                controls=prepared.provenance["controls"], repeat_evidence=repeats, cohorts=parents,
                coverage=prepared.coverage, summary=dict(answers=sum(g["answers"] for g in parents.values()),
                persons=len(persons), cohorts=len(parents), menus=len(menus),
                eligible_menus=sum(g["eligible_menus"] for g in parents.values()),
                pass_gate=sum(m["gate_passed"] for m in menus.values())))


def preview(source, study, controls, repeats=(), *, version=2):
    from .pipeline import prepare_run
    if controls is None:
        raise ValueError("Choose comparison controls before preview")
    if version not in (1, 2):
        raise ValueError("Unknown rule cohort preview version")
    study, repeats = Study.read(study), list(repeats)
    prepared = prepare_run(source, study, repeats, controls=controls, version=version)
    return distribution(prepared, study, repeats)


def selected_cards(preview, selected):
    if preview["schema"] == "rule_cohort_preview.v2":
        return {cid for pid in selected for cid in preview["cohorts"][pid]["menus"]}
    return set(selected)


def freeze(preview, selected):
    selected = sorted(selected)
    if not selected or len(set(selected)) != len(selected) or set(selected) - preview["cohorts"].keys():
        raise ValueError("Select one or more distinct cohorts from this preview")
    if any(r["cohort_id"] not in selected_cards(preview, selected) for r in preview["repeat_evidence"]):
        raise ValueError("Select the cohorts referenced by the declared repeat evidence")
    design = dict(schema=preview["schema"].replace("_preview.", "_design."), frozen_at=datetime.now(timezone.utc).isoformat(),
                  inference="exploratory", preview=preview, selected=selected)
    return dict(design, design_sha256=digest(design))


def validate(design, source_sha256, study, repeats):
    if not isinstance(design, dict) or design.get("schema") not in {"rule_cohort_design.v1", "rule_cohort_design.v2"}:
        raise ValueError("A confirmed decision-rule cohort design is required")
    body = {k: v for k, v in design.items() if k != "design_sha256"}
    if digest(body) != design.get("design_sha256"):
        raise ValueError("Frozen cohort design digest changed")
    catalog = design["preview"]
    if catalog["schema"] != design["schema"].replace("_design.", "_preview."):
        raise ValueError("Frozen design and preview versions differ")
    if (catalog["source_sha256"] != source_sha256 or digest(catalog["study"]) != digest(asdict(study))
            or digest(catalog["repeat_evidence"]) != digest(repeats)):
        raise ValueError("Frozen cohort design differs from the source or study declaration")
    selected = design["selected"]
    if (not selected or selected != sorted(set(selected)) or set(selected) - catalog["cohorts"].keys()
            or any(r["cohort_id"] not in selected_cards(catalog, selected) for r in repeats)):
        raise ValueError("Frozen cohort selection differs from the preview")
