"""Regressions for the independent backend review."""
from dataclasses import replace
import json
import unittest

import numpy as np

from ..api import run_rule_distillation
from ..cohorts import prepare
from ..contracts import Answer
from ..inference.multiplicity import adjust
from ..interpretation.activation import analyse
from ..interpretation.agreement import compare
from ..models.specifications import block
from ..models.validation import Assessment, folds_for
from ..pipeline import Sample
from ..results.decision_function import predict_decision_function
from .toy import fixture


class ReviewTests(unittest.TestCase):
    def test_null_activation_and_alignment(self):
        # Outcomes and all inputs/citations are independent. All eight items are shown.
        rng = np.random.default_rng(421)
        n = 100
        tokens = [f"M:signal{i}" for i in range(8)]
        catalog = {f"M{i}":t for i,t in enumerate(tokens)}
        aliases = list(catalog)
        options = ["a","b","c"]
        significant = tested = empty_pairs = false_runs = 0
        for _ in range(50):
            y = rng.integers(0,3,n)
            folds = folds_for(np.arange(n),rng)
            arm = np.zeros(n)
            rows = []
            for j in range(n):
                cited = rng.choice(aliases,3,replace=False).tolist()
                rows.append(Answer(str(j),j,str(j),None,options[y[j]],{}, {},catalog,cited,
                                   [catalog[a] for a in cited],[],{},True,0))
            activation = analyse(rows, options, np.zeros(n,int),"none",19,rng)
            self.assertEqual(len(activation["tests"]),24)
            adjust([dict(tests={},activation=activation)])
            tested += len(activation["tests"])
            significant += sum(t["p"]<=.05 for t in activation["tests"])
            false_runs += any(t["q"]<=.05 for t in activation["tests"])
            models = []
            for matrix in [rng.integers(0,2,(n,8)), np.array([[t in row.tokens for t in tokens] for row in rows])]:
                b = block(matrix,[dict(name=t, concept=t) for t in tokens],False)
                models.append(Assessment(b,y,3,arm,np.arange(n),folds))
            alignment = compare(*models,y,rows,{},99,rng)
            if min(m.chosen for m in models)==0:
                empty_pairs += 1
                self.assertIsNone(alignment["p_alignment"])
        self.assertGreater(empty_pairs,10)
        self.assertLess(significant/tested,.08)
        self.assertLess(false_runs,9)

    def test_alignment_requires_informative_outcome_by_fold_stratum(self):
        h,s = fixture()
        rows = prepare(h,s)[1][0].rows
        sample = Sample(rows,["E","S"],s,profiles=True,chains=True)
        p,c = sample.model("P"),sample.model("C")
        # Both nonempty models vary only between folds.
        for model in (p,c):
            model.predicted = model.fold % 2
        agreement=compare(p,c,sample.y,rows,{},99,np.random.default_rng(7))
        self.assertEqual(agreement["agreement"],1.)
        self.assertIsNone(agreement["p_alignment"])
        self.assertIn("stratum",agreement["alignment_unavailable"])

    def test_history_and_paired_sample_reuse(self):
        h,s = fixture()
        for i,a in enumerate(h["agents"]):
            dc = a["decisions"][0]
            dc["memory_view"].append(dict(memory_id="M99", source_agent_id=1000+i, source_answer_key=str(i%2),
                event_type="inbound_message",direction="inbound",status="landed",decision_point=1,tick=1))
        rows=prepare(h,s)[1][0].rows
        opts=["E","S"]
        s=replace(s,focus_traits=("kit",))
        source=Sample(rows,opts,s,profiles=True)
        chains=Sample(rows,opts,s,chains=True)
        subset=rows[:16]
        paired=Sample(subset,opts,s,profiles=True,chains=True,input_source=source,chain_source=chains)
        self.assertTrue(any("message:peer_message" in c["name"] for c in source.coding["history_encoder"]))
        for name,original in [("P",source),("P_full",source),("H",source),("H_full",source),("C",chains)]:
            self.assertEqual(paired.blocks[name].candidates,original.blocks[name].candidates)
            np.testing.assert_array_equal(paired.blocks[name].matrix,original.blocks[name].matrix[:16])
        self.assertFalse(any(spec["concept"]=="trust" for spec,_ in paired.blocks["H"].candidates))
        self.assertTrue(any(spec["concept"]=="trust" for spec,_ in paired.blocks["H_full"].candidates))

    def test_one_refitted_check_and_dashboard_contract(self):
        h,s=fixture()
        # A deterministic profile gives an exportable rule at B=99.
        for a in h["agents"]:
            t=a["decisions"][0]["tasks"][0]
            value="E" if s.profiles[a["profile_fingerprint"]]["trust"]=="High" else "S"
            t["answer"]=dict(key=value,label=value,raw=value)
        s=replace(s, layout="none", assignments=(), focus_traits=("trust",),
                  settings=replace(s.settings,permutations=99,topup_permutations=99))
        result=json.loads(json.dumps(run_rule_distillation(h,s),allow_nan=False))
        c=result["cards"][0]
        self.assertEqual(c["sample"]["option_set_share"],1.)
        self.assertEqual(c["sample"]["noise_floor_r"],None)
        self.assertEqual(len(c["answers"]),24)
        self.assertTrue(c["decision"]["cohort"]["controls_revision"])
        self.assertTrue(c["input_rule"]["tree"])
        self.assertEqual(c["reask"]["status"],"not run")
        self.assertTrue(c["stability"]["learning_curve"]["P"])
        self.assertIsInstance(c["models"]["P"],list)
        self.assertEqual(c["evidence"]["input_rule"],"credited")
        for family in ("chain_beyond_length","chain_beyond_inputs"):
            test=c["tests"][family]
            self.assertEqual(test["refit_reps"],s.settings.refit_bootstrap)
            self.assertEqual(len(test["seed_intervals"]),s.settings.stability_seeds)
            self.assertNotIn("null_scores",test)
        for item in c["tests"]["activation"]:
            a,b=item["by_option"].values()
            self.assertAlmostEqual(a["effect_pp"],-b["effect_pp"])
            self.assertEqual(a["q"],b["q"])
            self.assertEqual(a["family_size"],len(c["tests"]["activation"]))
        fn, = result["decision_functions"]
        self.assertTrue(fn["inputs"])
        self.assertTrue(fn["valid_range"])
        self.assertEqual(fn["source"]["model"],"P")
        for pred in c["answers"]:
            probabilities=predict_decision_function(fn,s.profiles[pred["person_id"]],arm=pred["arm"])
            leaf=fn["leaves"][pred["input_leaf"]]
            self.assertTrue(leaf["if"])
            self.assertEqual(list(probabilities.values()),leaf["p"])
