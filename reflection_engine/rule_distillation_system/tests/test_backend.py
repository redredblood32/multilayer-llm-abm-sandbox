"""End-to-end regressions against the November 13 method and the production cohort contract."""
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from reflection_engine.Reflection_engine_main.comparability_cohorts import build_comparison_cohorts
from reflection_engine.Reflection_engine_main.comparability_ingestion import build_comparability_index
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file, open_dataset
from .. import build_rule_distillation_catalog, run_rule_distillation, predict_decision_function
from ..cohorts import CONTROLS, prepare
from ..features.inputs import input_columns, encode_value
from ..inference.multiplicity import adjust
from ..results.decision_function import export_function
from ..interpretation.repeats import evaluate
from .toy import fixture


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.handoff, cls.study = fixture()
        cls.result = run_rule_distillation(cls.handoff,cls.study)
        cls.card = cls.result["cards"][0]
        cls.fits = cls.result["analysis_by_cohort"][cls.card["decision"]["cohort_id"]]["models"]

    def test_published_worked_example(self):
        expected = {"0":(0,.548),"D":(0,.475),"P":(2,.394),"L":(0,.548),"C":(1,.253),"PC":(2,.231)}
        for name,(size,brier) in expected.items():
            with self.subTest(model=name):
                model = self.fits[name]
                self.assertEqual(model["chosen_size"],size)
                self.assertAlmostEqual(model["brier"],brier,delta=.00051)
                self.assertEqual(model["diagnostics"]["learning_curve"][-1]["mean"], model["brier"])
        comp = self.card["comparison"]
        self.assertEqual(comp["argued_deviations"], [f"ctx{i:02d}::T1" for i in (3,10,13,18,19,22,23)])
        self.assertAlmostEqual(comp["chosen"]["jaccard"],.5)
        self.assertAlmostEqual(comp["lowest"]["jaccard"],1/3)
        self.assertAlmostEqual(comp["kappa"],.42,delta=.005)
        self.assertEqual(comp["groups"]["unexplained"],3)
        self.assertEqual(self.card["noise_floor_status"],"unmeasured")
        json.dumps(self.result,allow_nan=False)

    def test_cohort_identity_and_immutable_input(self):
        h,s = fixture()
        original = deepcopy(h)
        index = build_comparability_index(h)
        oracle = build_comparison_cohorts(index,CONTROLS)["cohort_catalog"]
        catalog = build_rule_distillation_catalog(h,s)
        d = catalog["decisions"][0]
        self.assertEqual(set(oracle),{d["cohort_id"]})
        self.assertEqual(d["signature_sha256"],oracle[d["cohort_id"]]["signature_sha256"])
        self.assertEqual(h,original)

    def test_capture_file_and_indexed_equivalence(self):
        h,s = fixture()
        wrap = dict(schema_version="simulation_reflection_capture.v2",run_id=h["run_id"],
                    contract_revision=h["contract_revision"],candidate_reflection_payload=h)
        expected = build_rule_distillation_catalog(h,s)["decisions"]
        with TemporaryDirectory() as d:
            path = Path(d)/"capture.json"
            path.write_text(json.dumps(wrap))
            self.assertEqual(build_rule_distillation_catalog(path,s)["decisions"],expected)
            ref = import_local_file(path,Path(d)/"index")
            with open_dataset(ref) as dataset:
                self.assertEqual(build_rule_distillation_catalog(dataset,s)["decisions"],expected)
        wrap["run_id"] = "other"
        with self.assertRaises(ValueError): build_rule_distillation_catalog(wrap,s)

    def test_coverage_invalid_chain_failed_and_missing(self):
        h,s = fixture()
        d = build_rule_distillation_catalog(h,s)["decisions"][0]
        roster = [dict(observation_id=f"ctx{i:02d}::T1",cohort_id=d["cohort_id"]) for i in range(1,25)]
        roster.append(dict(observation_id="absent",cohort_id=d["cohort_id"],arm="unwarned"))
        h["agents"][0]["decisions"][0]["tasks"][0]["status"] = "failed"
        h["agents"][1]["decisions"][0]["tasks"][0]["responder"]["reasoning_steps"] = None
        result = run_rule_distillation(h,replace(s,expected=tuple(roster)))
        card = result["cards"][0]
        fits = result["analysis_by_cohort"][d["cohort_id"]]["models"]
        self.assertEqual(card["decision"]["answers"],23)
        self.assertEqual(len(card["missing"]),2)
        self.assertEqual(len(fits["P"]["predictions"]),23)
        self.assertEqual(len(fits["C"]["predictions"]),22)
        self.assertEqual(len(card["tests"]["chain_beyond_inputs"]["observation_ids"]),22)
        self.assertEqual(card["quality"]["answers"][0]["parsed"],False)

    def test_malformed_answer_and_chain_types_stay_local(self):
        h,s=fixture()
        for i,field,value in [(0,"responder","bad"),(1,"answer","bad")]:
            h["agents"][i]["decisions"][0]["tasks"][0][field]=value
        h["agents"][2]["decisions"][0]["tasks"][0]["responder"]["reasoning_steps"][0]["evidence_id"]=[]
        c=run_rule_distillation(h,s)["cards"][0]
        self.assertEqual(c["decision"]["answers"],23)
        self.assertEqual(c["decision"]["coverage"]["parsed_chain"],21)
        self.assertEqual(c["missing"][0]["status"],"invalid_answer")

    def test_unsupported_chain_sample_and_missing_profiles(self):
        h,s=fixture()
        for a in h["agents"]:
            t=a["decisions"][0]["tasks"][0]
            if t["answer"]["key"]=="S": t["responder"]={}
        c=run_rule_distillation(h,replace(s,profiles={}))["cards"][0]
        self.assertIn("0",c["models"])
        self.assertNotIn("P",c["models"])
        self.assertNotIn("C",c["models"])
        self.assertIn("profile",c["unavailable"])
        self.assertEqual(c["unavailable"]["chain_beyond_length"]["option_counts"],{"E":11})

    def test_family_correction_and_two_cohorts(self):
        h,s=fixture()
        for a in h["agents"]:
            d=deepcopy(a["decisions"][0])
            d.update(decision_point=2,decision_context_id="later"+d["decision_context_id"])
            a["decisions"].append(d)
        result=run_rule_distillation(h,s)
        self.assertEqual(len(result["cards"]),2)
        for c in result["cards"]:
            self.assertEqual(c["tests"]["design"]["family_size"],2)
        cards=[dict(tests={"a":dict(family="profile",p=p)},activation={}) for p in (.01,.06,.02)]
        adjust(cards)
        self.assertEqual([round(c["tests"]["a"]["q"],2) for c in cards],[.03,.06,.03])

    def test_decision_function_reproduces_leaves(self):
        fn = export_function("toy",dict(self.card,models=self.fits),"P")
        for record in self.fits["P"]["predictions"]:
            pred=predict_decision_function(fn,self.study.profiles[record["person"]],arm=record["arm"])
            self.assertEqual(list(pred.values()),fn["leaves"][record["leaf"]]["p"])
        with self.assertRaises(ValueError):
            predict_decision_function(fn,{"trust":"unseen","kit":"yes"},arm="warned")

    def test_signed_numeric_domain(self):
        records=[{"x":str(i)} for i in range(-8,9)]*3
        _,[spec],_=input_columns(records,"profile")
        self.assertEqual(spec["kind"],"numeric")
        self.assertGreaterEqual(encode_value(-3.5,spec,strict=True),0.)
        with self.assertRaises(ValueError): encode_value(10,spec,strict=True)

    def test_history_reads_predecision_sender_choice(self):
        h,s=fixture()
        dc=h["agents"][0]["decisions"][0]
        dc["memory_view"].append(dict(memory_id="M2",source_agent_id=2,source_answer_key="S",
            event_type="inbound_message",direction="inbound",status="landed",decision_point=1,tick=1))
        row=prepare(h,s)[1][0].rows[0]
        self.assertEqual(row.history["message:peer_message:S"],1)
        self.assertTrue(row.history["contacted_before_decision"])
        dc["tasks"][0]["answer_ledger"]=[dict(ledger_id="L1",source_task_id="T1",answer_key="E")]
        with self.assertRaisesRegex(ValueError,"earlier completed"): prepare(h,s)

    def test_copy_folds_and_multiclass(self):
        h,s=fixture()
        assignments=[]
        for i,a in enumerate(h["agents"]):
            a["profile_fingerprint"]=f"person{i%12+1:02d}"
            t=a["decisions"][0]["tasks"][0]
            t["outcome_contract"]["options"]=[dict(key=k,label=k) for k in ["E","S","U"]]
            k="E" if i%12 < 5 else "S" if i%12 < 10 else "U"
            t["answer"]=dict(key=k,label=k)
            assignments.append(dict(agent_id=a["agent_id"],arm=str(i//12)))
        result=run_rule_distillation(h,replace(s,layout="within_person",assignments=assignments))
        c=result["cards"][0]
        fits=result["analysis_by_cohort"][c["decision"]["cohort_id"]]["models"]
        folds={}
        for row in fits["C"]["predictions"]:
            self.assertEqual(folds.setdefault(row["person"],row["fold"]),row["fold"])
            self.assertEqual(len(row["probabilities"]),3)
        self.assertEqual(len(folds),12)

    def test_measured_noise_floor_needs_independent_persons(self):
        h,s = fixture()
        profile_table = dict(s.profiles)
        agents = h["agents"]
        for i in range(25,33):
            a = deepcopy(agents[i-25])
            a.update(agent_id=i,profile_fingerprint=f"person{i:02d}")
            a["decisions"][0]["decision_context_id"] = f"ctx{i:02d}"
            agents.append(a)
            profile_table[a["profile_fingerprint"]] = {"trust":"high","kit":"yes"}
        s = replace(s,profiles=profile_table,layout="none",assignments=())
        decision = prepare(h,s)[1][0]
        repeats = [dict(run_id="toy",cohort_id=decision.meta["cohort_id"],observation_id=r.id,
                        person_id=r.person, choice=r.choice,kind="unchanged",provenance=dict(
                            mode="fresh_request",original_response_id=r.id,repeat_response_id="new"+r.id))
                   for r in decision.rows[:30]]
        card = run_rule_distillation(h,s,repeat_evidence=repeats)["cards"][0]
        self.assertEqual(card["noise_floor_status"],"measured")
        self.assertEqual(card["noise_agreement"],1.0)
        self.assertEqual(card["sample"]["noise_ceiling_brier"],0.0)

    def test_all_failed_and_assigned_are_accounted_for(self):
        h,s = fixture()
        for a in h["agents"]:
            a["decisions"][0]["tasks"][0]["status"] = "failed"
        card = run_rule_distillation(h,s)["cards"][0]
        self.assertEqual(card["status"],"counts_only")
        self.assertEqual(len(card["missing"]),24)
        self.assertEqual(card["decision"]["missing"]["observed_rate"],1.0)
        excluded = run_rule_distillation(h,replace(s,assigned_items=("evacuate",)))
        self.assertFalse(excluded["cards"])
        self.assertEqual(len(excluded["coverage"]),24)

    def test_repeat_protocol_and_filler_control(self):
        h,s=fixture()
        d=prepare(h,s)[1][0]
        row=d.rows[0]
        base=dict(observation_id=row.id,person_id=row.person,choice="S",kind="unchanged",
                  cohort_id=d.meta["cohort_id"],run_id=h["run_id"])
        with self.assertRaises(ValueError): evaluate(d,[dict(base,provenance="checkpoint")])
        with self.assertRaises(ValueError):
            evaluate(d,[dict(base,provenance=dict(mode="fresh_request",original_response_id="x",repeat_response_id="x"))])
        record=dict(base,provenance=dict(mode="fresh_request",original_response_id="x",repeat_response_id="new"))
        with self.assertRaisesRegex(ValueError,"unchanged repeat"):
            evaluate(d,[dict(record,intervention="second count")])
        wrong=dict(record, observation_id=d.rows[1].id, person_id=d.rows[1].person,
                   provenance=dict(mode="fresh_request",original_response_id="x",repeat_response_id="new2"))
        with self.assertRaisesRegex(ValueError,"already bound"): evaluate(d,[record,wrong])
        c=run_rule_distillation(h,s,repeat_evidence=[record])["cards"][0]
        self.assertEqual(c["noise_floor_status"],"insufficient_pairs")
        self.assertIsNone(c["noise_agreement"])
        intervention=[]
        for row in [r for r in d.rows if r.choice=="E"][:8]:
            intervention.append(dict(base,kind="intervention",observation_id=row.id,person_id=row.person,
                target="S",intervention="remove_warning",filler_choice="S",cited_with_input=True,
                provenance=dict(mode="fresh_request",original_response_id=row.id,repeat_response_id="r"+row.id,
                                filler_response_id="f"+row.id)))
        out=run_rule_distillation(h,s,repeat_evidence=intervention)["cards"][0]["reask"]["interventions"][0]
        self.assertEqual(out["evidence_level"],2)
        self.assertEqual(out["removal_vs_filler"]["p"],1)


if __name__ == "__main__":
    unittest.main()
