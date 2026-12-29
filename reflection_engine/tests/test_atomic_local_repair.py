from copy import deepcopy

import pytest

from reflection_engine.Reflection_engine_main.llm_agents.agent_atomic_labeler import _validate_model_atoms
from reflection_engine.tests.test_reflection_atomic_batching import _anchor_atom


def test_quote_and_key_repaired_in_one_pass_without_mutating_provider_output():
    source = "Go now. The evacuation centre is open."
    atom = _anchor_atom("the evacuation cetnre is open")
    atom["local_labell"] = atom.pop("local_label")
    raw = {"atoms":[atom]}
    original = deepcopy(raw)
    record = {}
    value = _validate_model_atoms(raw, source, record)[0]
    assert raw == original
    assert source[value["source_start"]:value["source_end"]] == value["text"] == "The evacuation centre is open"
    audit = record["local_repair"]
    key, quote = audit["corrections"]
    assert key["replacement"] == "local_label"
    assert quote["original"] == atom["crop_text"] and quote["replacement"] == value["text"]
    assert quote["score"] >= .90 and audit["accepted"]


@pytest.mark.parametrize("source,quote", [
    ("The centre is open. The centre is open.", "the cetnre is open"),
    ("The centre is open to 30 people.", "The centre is open to 31 people"),
    ("We can now open the centre.", "We can not open the centre"),
    ("The centre is open.", "The emergency shelter is available"),
    ("Leave now please.", "now leave please"),
])
def test_unsupported_or_ambiguous_quote_retries(source, quote):
    with pytest.raises(ValueError, match="not found exactly"):
        _validate_model_atoms({"atoms":[_anchor_atom(quote)]}, source, {})


def test_repaired_candidate_still_fails_full_validation():
    atom = _anchor_atom("the evacuation cetnre is open")
    atom["confidence"] = "unknown"
    record = {}
    with pytest.raises(ValueError, match="confidence"):
        _validate_model_atoms({"atoms":[atom]}, "the evacuation centre is open", record)
    assert record["local_repair"]["accepted"] is False


def test_normalised_unicode_whitespace_and_quotes_keep_original_offsets():
    source = "I said, “we’ll  be at the cafe\u0301”."
    raw = {"atoms": [_anchor_atom("we'll be at the café")]}
    record = {}
    atom = _validate_model_atoms(raw, source, record)[0]
    assert atom["text"] == source[atom["source_start"]:atom["source_end"]] == "we’ll  be at the cafe\u0301"
    assert record["local_repair"]["corrections"][0]["score"] == 1


def test_grouping_repair_revalidates_reference_coverage():
    from reflection_engine.Reflection_engine_main.response_repair import repair_after_validation_failure
    fields = ["label", "definition", "source_item_refs"]
    raw = {"group": {"fields": fields, "rows": [["Example", "", [1, 1]]]}}
    def validate(candidate):
        if candidate["groups"]["rows"][0][-1] != [0, 1]:
            raise ValueError("invalid reference coverage")
        return candidate
    outcome = repair_after_validation_failure(
        raw, policy="grouping", context=fields, initial_error=ValueError("missing groups"), validate=validate)
    assert str(outcome.error) == "invalid reference coverage"
    assert [edit["replacement"] for edit in outcome.diagnostics["corrections"]] == ["groups"]
