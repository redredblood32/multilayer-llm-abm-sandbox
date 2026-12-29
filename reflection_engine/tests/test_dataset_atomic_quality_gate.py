"""Invalid atomic evidence holds publication while accepted work stays durable."""
import json
import sqlite3

import pytest

from reflection_engine.Reflection_engine_main.dataset_measurement import run_dataset_measurement
from reflection_engine.Reflection_engine_main.imported_dataset import import_local_file
from reflection_engine.Reflection_engine_main.reflection_failure import ReflectionFailureError, failure_ui_copy
from reflection_engine.tests.test_reflection_execution_resume import _payload, _atomic_batch


def test_exhausted_item_holds_all_reduction_and_resume_retains_bounded_attempts(tmp_path):
    source=tmp_path/"source.json";source.write_text(json.dumps(_payload()))
    reference=import_local_file(source,tmp_path/"imports")
    failed_id=None;calls=[];hierarchy_calls=[]
    def atomic(request):
        nonlocal failed_id
        if failed_id is None:failed_id=request["items"][0]["item_id"]
        calls.append([item["item_id"] for item in request["items"]])
        reply=_atomic_batch(request)
        for item in reply["results"]:
            if item["item_id"]==failed_id:
                item["atoms"][0]["text"]="A quote absent from the canonical segment."
        return reply
    def highlevel(request):
        hierarchy_calls.append(request)
        raise AssertionError("Consolidation must not run with invalid atomic evidence")
    options={"atomic_batch_labeler":atomic,"hierarchical_llm":highlevel}
    output=tmp_path/"measurement"
    with pytest.raises(ReflectionFailureError) as raised:
        run_dataset_measurement(reference,output_dir=output,llm_options=options)
    failure=raised.value.failure
    assert failure.code=="atomic_response_invalid" and failure.phase=="decomposition" and failure.recoverable
    stats=json.loads(failure.technical_detail)["counts"]
    assert stats["unresolved_step_count"]==stats["affected_answer_count"]==1
    assert stats["accepted_step_count"]>0
    assert stats["accepted_step_count"]==stats["retained_step_count"]
    assert stats["accepted_step_count"]+1==stats["processed_step_count"]
    assert sum(failed_id in call for call in calls)==3
    assert not hierarchy_calls
    with sqlite3.connect(output/"measurement.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM rows WHERE kind IN ('_unit_finished','_signals','observation_profile_table','high_level_category_table')").fetchone()[0]==0
        assert db.execute("SELECT count(*) FROM rows WHERE kind='_step_outcome'").fetchone()[0]==stats["processed_step_count"]
        assert json.loads(db.execute("SELECT payload FROM metadata WHERE name='atomic_validation_gate'").fetchone()[0])==stats
    # Re-entering within the same execution attempt grants no new budget.
    before=list(calls)
    with pytest.raises(ReflectionFailureError,match="could not be validated"):
        run_dataset_measurement(reference,output_dir=output,llm_options=options)
    assert calls==before


def test_atomic_quality_gate_prompts_same_run_continue():
    title,description=failure_ui_copy("atomic_response_invalid")
    assert title=="Response analysis paused"
    assert "Continue reflection" in description
