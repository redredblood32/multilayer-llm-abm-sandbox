"""Offline analysis in two passes: comparable decisions, then run-wide verdicts."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import numpy as np

from . import cohort_design
from .contracts import digest
from .cohorts import prepare
from .models.specifications import make_models
from .models.validation import Assessment, folds_for
from .inference import permutations
from .inference.intervals import gains
from .inference.multiplicity import adjust
from .interpretation.agreement import compare
from .interpretation.activation import analyse as activation
from .interpretation.repeats import evaluate as evaluate_repeats
from .interpretation.diagnostics import diagnostics
from .results.projection import card_v1
from .results.cards import model_record, policy_hypothesis
from .results.verdicts import finalize
from .results.decision_function import export_function
from . import worlds as parallel


class Sample:
    def __init__(self, rows, options, study, *, profiles=False, chains=False, expand=False, input_source=None, chain_source=None):
        self.rows = rows
        self.row_index = {row.id:i for i,row in enumerate(rows)}
        self.options = options
        self.y = np.array([options.index(r.choice) for r in rows])
        self.k = len(options)
        self.person = np.array([r.person for r in rows])
        self.arm = np.array([r.arm or "" for r in rows])
        self.fold = folds_for(self.person, np.random.default_rng(study.settings.seed))
        self.blocks, self.coding = make_models(rows,study,profiles=profiles,chains=chains,expand=expand,
                                                    input_source=input_source,chain_source=chain_source)
        self.cache = {}

    def model(self, name):
        key = id(self.blocks[name])
        if key not in self.cache:
            self.cache[key] = Assessment(self.blocks[name], self.y,self.k,self.arm,self.person,self.fold)
        return self.cache[key]


def eligible_rows(decision, study):
    return [r for r in decision.rows if r.person and (study.layout == "none" or r.arm is not None)]


def option_support(rows, *, distinct=False):
    counts = Counter(r.choice for r in rows) if not distinct else Counter({c: len({r.person for r in rows if r.choice == c and r.person}) for c in {r.choice for r in rows}})
    threshold = max(5, int(np.ceil(.1 * (len({r.person for r in rows if r.person}) if distinct else len(rows)))))
    enough = len({r.person for r in rows}) >= 2 and sum(n >= threshold for n in counts.values()) >= 2
    return counts, threshold, enough


def fit_summary(decision, study):
    rows = eligible_rows(decision, study)
    _, _, supported = option_support(rows, distinct=study.layout == "within_person")
    meta = decision.meta
    reason = None
    if not meta.get("identity_check", {}).get("ok", True):
        reason = "Citizen identity check failed within this world"
    elif not meta["gate_passed"]:
        reason = f"Fewer than two choices have {meta['gate_threshold']} {'distinct citizens' if study.layout == 'within_person' else 'completed answers'} each"
    elif "repeated_agent_in_decision" in meta["flags"]:
        reason = "Repeated agent in one decision"
    elif not supported:
        reason = "Insufficient identified persons or option support among assigned, eligible answers"
    status = "unavailable" if not meta.get("identity_check", {}).get("ok", True) else "counts only" if not meta["gate_passed"] else "unavailable" if reason else "eligible"
    return dict(status=status, reason=reason,
                eligible_answers=len(rows), missing_person=sum(not r.person for r in decision.rows),
                missing_assignment=sum(study.layout != "none" and r.arm is None for r in decision.rows))


def analyse(decision, study, repeat, noise, *, observe=None, design_only=False):
    meta, settings = decision.meta, study.settings
    if meta.get("analysis_scope") == "per_world.v1" and not design_only:
        card = analyse(decision, study, repeat, noise, observe=observe, design_only=True)
        card["world_rules"] = []
        for child in parallel.local_decisions(decision):
            child.meta["fit"] = fit_summary(child, study)
            audit_ids = {r.id for r in child.rows}
            # Repeat experiments and noise references belong to the world's observations.
            records = [r for r in repeat.get("records", []) if r["observation_id"] in audit_ids]
            child_repeat = evaluate_repeats(child, records)
            card["world_rules"].append(analyse(child, study, child_repeat, None, observe=observe))
        tokens = sorted({t for r in decision.rows for t in r.shown.values()})
        card["worlds"]["cues"] = parallel.cue_table(decision.rows, tokens, meta["options"], meta["worlds"]["order"])
        for child in card["world_rules"]:
            fitted = child["models"].get("C", {})
            used = {c[0].split(".", 1)[1] for leaf in fitted.get("rule", []) for c in leaf["conditions"]
                    if "." in c[0] and not c[0].endswith(":other")}
            child["exposure_cues"] = [cue["token"] for cue in card["worlds"]["cues"] if cue["tracks_world"] and cue["token"] in used]
        return card
    if "menu_card_id" in meta:
        noise = repeat["agreement"] if repeat["n"] >= 30 else None
    card = dict(schema="reflection_rule_card.v1", decision=meta, missing=decision.missing, models={},
                tests={}, activation={}, unavailable={}, coding={}, reask=repeat, noise_agreement=noise,
                noise_floor_status="unmeasured" if noise is None else "measured", comparison=None)
    if "menu_card_id" in meta and repeat["n"]:
        card["noise_reference"] = dict(cohort_id=meta["menu_card_id"], n=repeat["n"], observed_agreement=repeat["agreement"])
        card["noise_floor_status"] = "insufficient_pairs" if noise is None else "measured"
    if "worlds" in meta:  # copy: cues are added below, the frozen preview keeps its own block
        card["worlds"] = dict(meta["worlds"], cues=[])
        card["tests"]["selection_reached"] = dict(meta["worlds"]["reached_test"], null_scores=[])
    rows = decision.rows
    card["quality"] = dict(chain_parse_rate=sum(r.parsed for r in rows)/len(rows) if rows else None,
                           unmapped_share=sum(r.unmapped for r in rows)/max(1,sum(len(r.aliases) for r in rows)))
    card["quality"]["answers"] = [
        dict(observation_id=r.id, parsed=r.parsed, cited=len(r.aliases), unmapped=r.unmapped,
             full_profile=r.profile is not None, identified_person=r.person is not None,
             against=sum(v=="against" for v in r.polarity.values()))
        for r in rows]
    if not meta.get("identity_check", {}).get("ok", True):
        card["unavailable"]["fit"] = "Citizen identity check failed within this world"
        return card
    if design_only and not meta["worlds"]["identity"]["paired_available"]:
        card["unavailable"]["design"] = meta["worlds"]["identity"]["reason"]
        return card
    if not meta["gate_passed"] or "repeated_agent_in_decision" in meta["flags"]:
        card["unavailable"]["fit"] = "variation gate failed" if not meta["gate_passed"] else "repeated agent in one decision"
        return card
    def rng(label):
        key = (meta["cohort_id"]+"|"+label).encode()
        return np.random.default_rng([settings.seed, int.from_bytes(hashlib.sha256(key).digest()[:8],"big")])

    eligible = eligible_rows(decision, study)
    card["quality"]["excluded_from_fitting"] = [
        dict(observation_id=r.id, reason="missing person" if not r.person else "missing assignment")
        for r in rows if not r.person or (study.layout!="none" and r.arm is None)]
    if study.layout == "between_person":
        arms_by_person = defaultdict(set)
        for row in eligible:
            arms_by_person[row.person].add(row.arm)
        if any(len(arms)>1 for arms in arms_by_person.values()):
            raise ValueError("Between-person design has conflicting assignments")
    def sample(label, pred, **kwargs):
        selected = [r for r in eligible if pred(r)]
        counts, threshold, supported = option_support(selected, distinct=study.layout == "within_person")
        if not supported:
            card["unavailable"][label] = dict(reason="insufficient identified persons or option support on eligible rows",
                                              answers=len(selected), option_counts=dict(counts), threshold=threshold)
            return None
        return Sample(selected,meta["options"],study,**kwargs)
    common = sample("all_choices",lambda r:True)
    if common is None:
        card["unavailable"]["fit"] = "fewer than two identified persons with required assignment"
        return card
    def report(s, name):
        if observe:
            observe("fit " + name, 0, 1)
        m = s.model(name)
        diag = diagnostics(m,s.y,s.k,s.arm,s.person,s.fold,s.rows,settings,rng("diagnostics:"+name), observe=observe)
        card["models"][name] = model_record(m,s.rows,s.fold,s.model("0"),noise,diag,meta["options"])

    def test(s, family, name, base_name, strata=None, interval=False):
        model,base = s.model(name),s.model(base_name)
        res = permutations.test(family,model,s.y,s.k,s.arm,s.person,s.fold,settings,rng(family),
                                layout=study.layout,base=base,strata=strata,observe=observe,
                                rows=s.rows if "menu_card_id" in meta or study.layout == "within_person" else None)
        if "unavailable" in res:
            card["unavailable"][family] = res["unavailable"]
            if "minimum_p" in res:
                card["tests"][family] = dict(res, family=family, p=None, null_scores=[])
            return
        res.update(baseline=base_name, gain=float(np.mean(base.score-model.score)),
                   baseline_brier=float(base.score.mean()), model_brier=float(model.score.mean()),
                   baseline_size=int(base.chosen), model_size=int(model.chosen), answers=len(s.rows),
                   persons=len(set(s.person)), observation_ids=[r.id for r in s.rows])
        if interval:
            res.update(gains(base,model,s.y,s.k,s.arm,s.person,settings,rng("gain:"+family), observe=observe))
        card["tests"][family] = res

    report(common,"0")
    if study.layout != "none" and len(set(common.arm))>1:
        report(common,"D")
        test(common,"design","D","0")
        if "design" in card["tests"]:
            card["tests"]["design"]["interpretation"] = ("randomized design contrast" if study.randomized
            else "within-person contrast" if study.layout=="within_person" else "association with assigned arm")
            if design_only:
                card["tests"]["design"]["interpretation"] = "Observed-world contrast assuming independently exchangeable citizen blocks; peer interactions can violate this assumption"
    else:
        card["unavailable"]["design"] = "fewer than two observed design arms"

    if design_only:
        return card

    inputs = sample("profile",lambda r:r.profile is not None, profiles=True)
    chain = sample("chain_beyond_length",lambda r:r.parsed, chains=True)
    paired = sample("chain_beyond_inputs",lambda r:r.profile is not None and r.parsed,profiles=True,chains=True,
                    input_source=inputs,chain_source=chain) if inputs and chain else None
    if inputs:
        report(inputs,"P")
        card["coding"]["inputs"] = inputs.coding
        if inputs.blocks["P"].matrix.shape[1]:
            test(inputs,"profile","P","D")
        else:
            card["unavailable"]["profile"] = "no supported profile split"
        if "H" in inputs.blocks:
            report(inputs,"H")
            test(inputs,"history","H","P",inputs.arm)
    if not inputs or "H" not in inputs.blocks:
        card["unavailable"]["history"] = "Full profiles or sufficiently varying pre-decision history unavailable"
    if chain:
        report(chain,"L")
        report(chain,"C")
        lengths = np.array([len(r.aliases) for r in chain.rows])
        bands = permutations.make_bands(lengths,max(8,int(np.ceil(.1*len(lengths)))))
        card["coding"]["chains"] = chain.coding
        test(chain,"chain_beyond_length","C","L",bands,True)
        card["activation"] = activation(chain.rows, meta["options"], bands, study.layout, settings.bootstrap, rng("activation"), observe=observe,
                                        permutation_draws=settings.permutations if "menu_card_id" in meta or study.layout == "within_person" else None)
        if "worlds" in card:
            fitted = chain.model("C")
            ruled = {c[0].split(".", 1)[1] for leaf in fitted.rules[fitted.chosen] for c in leaf["conditions"]
                     if c[0] != "arm" and "." in c[0] and not c[0].endswith(":other")}
            tested = {t["token"] for t in card["activation"].get("tests", [])}
            card["worlds"]["cues"] = parallel.cue_table(chain.rows, sorted(ruled | tested), meta["options"],
                                                        card["worlds"]["order"])
            card["worlds"]["tracks_world"] = any(c["tracks_world"] and c["token"] in ruled for c in card["worlds"]["cues"])
            card["tests"].get("chain_beyond_length", {}).update(tracks_world=card["worlds"]["tracks_world"])
        if any(any(step != [token] for step,token in zip(r.expanded,r.tokens)) for r in chain.rows):
            expanded = Sample(chain.rows,meta["options"],study,chains=True,expand=True).model("C")
            rule = expanded.rules[expanded.chosen]
            card["pathway_sensitivity"] = dict(rule=rule,brier=float(expanded.score.mean()),
                                               changed=rule!=chain.model("C").rules[chain.model("C").chosen])
        else:
            card["pathway_sensitivity"] = dict(status="no resolvable pathway expansion")
    if paired:
        report(paired,"PC")
        base = "H_full" if "H_full" in paired.blocks else "P_full"
        test(paired,"chain_beyond_inputs","PC",base,paired.model(base).leaf,True)
        card["comparison"] = compare(paired.model("P"),paired.model("C"),paired.y,paired.rows,
                                     study.concept_map,settings.permutations,rng("alignment"), observe=observe)
        card["comparison"]["paired_rules"] = {name:paired.model(name).rules[paired.model(name).chosen] for name in ("P","C")}
        card["comparison"]["observation_ids"] = [r.id for r in paired.rows]
    return card


@dataclass
class PreparedRun:
    run_id: str
    decisions: list
    coverage: list
    provenance: dict
    scored: list
    noise: float | None
    noise_reference: dict | None


def prepare_run(source, study, repeats, *, controls=None, design=None, version=2):
    if design is not None:
        version = 2 if design["schema"] == "rule_cohort_design.v2" else 1
        controls = design["preview"]["controls"]
    run_id, decisions, coverage, provenance = prepare(source, study, controls, version=version)
    if controls is not None:
        for decision in decisions:
            decision.meta["fit"] = fit_summary(decision, study)
            if decision.meta.get("analysis_scope") == "per_world.v1":
                decision.meta["world_fits"] = [dict(world=d.meta["world"], fit=fit_summary(d, study),
                    persons=d.meta["persons"], option_counts=d.meta["option_counts"]) for d in parallel.local_decisions(decision)]
        if study.layout == "between_person":
            arms = {}
            for decision in decisions:
                for row in eligible_rows(decision, study):
                    if arms.setdefault(row.person, row.arm) != row.arm:
                        raise ValueError("Between-person design has conflicting assignments for one person")
    known = {d.meta["cohort_id"] for d in decisions}
    by_decision = defaultdict(list)
    for item in repeats:
        if item.get("run_id") != run_id or item.get("cohort_id") not in known:
            raise ValueError("Repeat evidence belongs to an unknown run or cohort")
        by_decision[item["cohort_id"]].append(item)
    response_registry = {}
    scored = [evaluate_repeats(d,by_decision[d.meta["cohort_id"]],response_registry) for d in decisions]
    for decision, score in zip(decisions, scored):
        if decision.meta.get("analysis_scope") == "per_world.v1":
            score["records"] = by_decision[decision.meta["cohort_id"]]
    noise_records = [r for r in scored if r["n"]]
    if provenance.get("cohort_version") == 2:
        noise_records = []
    if len(noise_records)>1:
        raise ValueError("Select one reference decision for the study noise floor")
    noise = noise_records[0]["agreement"] if noise_records and noise_records[0]["n"] >= 30 else None
    reference = next((dict(cohort_id=d.meta["cohort_id"], n=r["n"], observed_agreement=r["agreement"])
                      for d, r in zip(decisions, scored) if r["n"]), None)
    if provenance.get("cohort_version") == 2:
        reference = None
    provenance["repeat_sha256"] = digest(repeats)
    prepared = PreparedRun(run_id, decisions, coverage, provenance, scored, noise, reference)
    if design is not None:
        cohort_design.validate(design, provenance["source_sha256"], study, repeats)
        catalogue = cohort_design.distribution(prepared, study, repeats)
        if digest(catalogue) != digest(design["preview"]):
            raise ValueError("Recomputed cohort membership or distribution differs from the frozen preview")
        selected = cohort_design.selected_cards(catalogue, design["selected"])
        prepared.scored = [r for d, r in zip(decisions, scored) if d.meta["cohort_id"] in selected]
        prepared.decisions = [d for d in decisions if d.meta["cohort_id"] in selected]
        provenance["cohort_design"] = design
    return prepared


def finalize_run(prepared, study, cards):
    """Consume all unadjusted cards in catalogue order, then publish run-wide verdicts."""
    if [card["decision"]["cohort_id"] for card in cards] != [d.meta["cohort_id"] for d in prepared.decisions]:
        raise ValueError("Finalization requires every cohort in catalogue order")
    adjust(cards)
    functions, public_cards, analysis = [], [], {}
    def publish(decision, card):
        if "world_rules" in card:
            children = parallel.local_decisions(decision)
            card["world_rules"] = [publish(child, raw) for child, raw in zip(children, card["world_rules"])]
        if decision.meta.get("analysis_scope") == "world.v1":
            decision.meta["fit"] = fit_summary(decision, study)
        if prepared.noise_reference:
            card["noise_floor_status"] = "measured" if prepared.noise is not None else "insufficient_pairs"
            card["noise_reference"] = dict(prepared.noise_reference)
        finalize(card)
        card["policy_hypothesis"] = policy_hypothesis(card, decision.rows)
        hypothesis = card["policy_hypothesis"]
        if hypothesis["status"] == "hypothesis":
            card["next_test"] = dict(protocol="paired_changed_input_with_matched_filler",
                                      group=hypothesis["group"], change=hypothesis["change"], target=hypothesis["target"])
        elif not card["models"]:
            card["next_test"] = "Collect comparable free choices with adequate option support and grounding."
        if card["input_model"]:
            function = export_function(prepared.run_id,card,card["input_model"])
            if "cohort_design" in prepared.provenance:
                function["source"].update(design_sha256=prepared.provenance["cohort_design"]["design_sha256"],
                                          source_sha256=prepared.provenance["source_sha256"],
                                          inference=prepared.provenance["cohort_design"]["inference"])
            if "parent_cohort_id" in decision.meta:
                function["source"].update({k: decision.meta[k] for k in ("parent_cohort_id", "menu_card_id", "action_space_id")})
            functions.append(function)
        analysis[decision.meta["cohort_id"]] = dict(models=card["models"], coding=card["coding"],
            null_scores={family:test["null_scores"] for family,test in card["tests"].items()})
        return card_v1(card, decision.rows, study)
    public_cards = [publish(decision, card) for decision, card in zip(prepared.decisions, cards)]
    return dict(schema="reflection_rule_distillation_result.v1", run_id=prepared.run_id, provenance=prepared.provenance,
                coverage=prepared.coverage, cards=public_cards, analysis_by_cohort=analysis, decision_functions=functions)


def run(source, study, repeats, *, design=None):
    prepared = prepare_run(source, study, repeats, design=design)
    cards = [analyse(d, study, r, prepared.noise) for d, r in zip(prepared.decisions, prepared.scored)]
    return finalize_run(prepared, study, cards)
