from __future__ import annotations

from simulation_engine.sub_agents.agent_memory import Memory


def _answer(
    task_id: str,
    ordinal: int,
    *,
    slot_suffix: str,
    key: str,
    label: str,
    raw: str,
) -> dict:
    return {
        "task_id": task_id,
        "task_ordinal": ordinal,
        "answer_slot_id": "slot_" + slot_suffix * 24,
        "kind": "question",
        "title": f"Choice {ordinal}",
        "assignment": f"Make choice {ordinal}.",
        "answer": {
            "key": key,
            "label": label,
            "raw": raw,
        },
    }


def test_self_decision_expands_per_answer_and_keeps_one_backing_event() -> None:
    memory = Memory(
        element_id="agent-1",
        profile={"role": "household"},
        tokens_limit=10_000,
        summarize=False,
    )
    answers = [
        _answer(
            "T1",
            1,
            slot_suffix="1",
            key="EVACUATE",
            label="Evacuate",
            raw="I will evacuate immediately.",
        ),
        _answer(
            "T2",
            2,
            slot_suffix="2",
            key="CALL",
            label="Call neighbours",
            raw="I will call my neighbours.",
        ),
    ]
    memory.append_self_decision(
        answers=answers,
        basis={"task_count": 2},
        decision_context_id="ctx_dp1_tick1_" + "a" * 32,
        decision_point=1,
        tick=1,
    )

    view = memory.freeze_view(decision_point=2, tick=1)
    assert [entry["memory_id"] for entry in view["entries"]] == ["M1", "M2"]
    assert [entry["memory_expansion_ordinal"] for entry in view["entries"]] == [
        1,
        2,
    ]
    assert {entry["memory_event_id"] for entry in view["entries"]} == {"ME1"}
    assert [entry["source_task_id"] for entry in view["entries"]] == ["T1", "T2"]
    assert len({entry["source_answer_unit_id"] for entry in view["entries"]}) == 2
    assert len(view["memory_events"]) == 1
    assert view["memory_events"][0]["memory_event_id"] == "ME1"

    previous = memory.freeze_recent_decision_points(
        decision_point=2,
        through_sequence=1,
        limit=5,
    )
    assert previous == [
        {
            "decision_point": 1,
            "records": [
                {
                    "tick": 1,
                    "answers": [
                        {
                            "task_id": "T1",
                            "kind": "question",
                            "title": "Choice 1",
                            "assignment": "Make choice 1.",
                            "answer": "I will evacuate immediately.",
                        },
                        {
                            "task_id": "T2",
                            "kind": "question",
                            "title": "Choice 2",
                            "assignment": "Make choice 2.",
                            "answer": "I will call my neighbours.",
                        },
                    ],
                }
            ],
        }
    ]


def _append_decision(memory: Memory, *, decision_point: int, tick: int) -> None:
    memory.append_self_decision(
        answers=[
            _answer(
                "T1",
                1,
                slot_suffix=str(decision_point),
                key="YES",
                label="Yes",
                raw=f"Completed objective at DP{decision_point}, tick {tick}.",
            )
        ],
        basis={"task_count": 1},
        decision_context_id=(
            f"ctx_dp{decision_point}_tick{tick}_" + str(decision_point) * 32
        ),
        decision_point=decision_point,
        tick=tick,
    )


def test_recent_decision_points_use_five_numeric_dps_without_backfill() -> None:
    memory = Memory(
        element_id="agent-1",
        tokens_limit=10_000,
        summarize=False,
    )
    assert memory.freeze_recent_decision_points(
        decision_point=1,
        through_sequence=0,
        limit=5,
    ) == []

    for decision_point in range(1, 7):
        _append_decision(
            memory,
            decision_point=decision_point,
            tick=decision_point,
        )

    projected = memory.freeze_recent_decision_points(
        decision_point=7,
        through_sequence=memory.memory_count,
        limit=5,
    )
    assert [item["decision_point"] for item in projected] == [2, 3, 4, 5, 6]
    assert [
        item["records"][0]["answers"][0]["answer"] for item in projected
    ] == [
        "Completed objective at DP2, tick 2.",
        "Completed objective at DP3, tick 3.",
        "Completed objective at DP4, tick 4.",
        "Completed objective at DP5, tick 5.",
        "Completed objective at DP6, tick 6.",
    ]


def test_recent_decision_points_preserve_records_and_snapshot_cut() -> None:
    memory = Memory(
        element_id="agent-1",
        tokens_limit=10_000,
        summarize=False,
    )
    _append_decision(memory, decision_point=1, tick=1)
    _append_decision(memory, decision_point=2, tick=2)
    _append_decision(memory, decision_point=3, tick=3)
    memory.append_inbound(
        source_id="warning-system",
        source_type="signal",
        content=["This is not a completed self-decision."],
        decision_point=3,
        tick=3,
    )
    _append_decision(memory, decision_point=3, tick=4)
    _append_decision(memory, decision_point=5, tick=5)
    through_sequence = memory.memory_count
    _append_decision(memory, decision_point=6, tick=6)

    projected = memory.freeze_recent_decision_points(
        decision_point=7,
        through_sequence=through_sequence,
        limit=5,
    )
    assert [item["decision_point"] for item in projected] == [2, 3, 5]
    assert [
        record["tick"] for record in projected[1]["records"]
    ] == [3, 4]
    assert all(
        set(record) == {"tick", "answers"}
        for item in projected
        for record in item["records"]
    )


def test_protected_previous_answers_degrade_without_exceeding_token_limit() -> None:
    memory = Memory(
        element_id="agent-1",
        tokens_limit=4,
        summarize=False,
    )
    memory.append_self_decision(
        answers=[
            _answer(
                "T1",
                1,
                slot_suffix="1",
                key="OPEN_RESPONSE",
                label="Open response",
                raw="This deliberately long answer cannot fit the hard prompt budget.",
            )
        ],
        basis={"task_count": 1},
        decision_context_id="ctx_dp1_tick1_" + "b" * 32,
        decision_point=1,
        tick=1,
    )

    view = memory.freeze_view(decision_point=2, tick=1)
    assert view["entries"] == []
    assert view["memory_events"] == []
    assert view["omitted_unit_ids"] == ["ME1::answer::T1"]
    assert view["omitted_event_ids"] == ["ME1"]
    assert view["degraded"] is True
    assert view["degraded_reason"] == "token_budget_omission"
    assert view["limit_respected"] is True
