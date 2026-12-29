from __future__ import annotations

import json
import threading

from pre_simulation.pathway_builder.headless.request_previews import (
    TOKEN_LIMIT,
    PathwayRequestPreviewObserver,
    index_path,
    read_request_previews,
    slot_path,
)


class StreamingClient:
    def generate(self, text, *, on_text_delta=None, **_kwargs):
        if on_text_delta:
            on_text_delta(text)
        return text


class CharacterEncoder:
    def __init__(self):
        self.calls = 0

    def encode(self, text, **_kwargs):
        self.calls += 1
        return list(text)

    def decode(self, values, **_kwargs):
        return "".join(values)


def observer(tmp_path, pool_size=2):
    value = PathwayRequestPreviewObserver(
        tmp_path,
        attempt_id="attempt-1",
        pool_size=pool_size,
    )
    value.encoder = CharacterEncoder()
    return value


def cycle(value):
    return value._publish(value._drain())


def test_successive_batches_reuse_fixed_cards_and_keep_separate_logs(tmp_path):
    value = observer(tmp_path, pool_size=15)
    client = StreamingClient()

    for batch in (1, 2, 3):
        with value.observe(client, {
            "role": "Pathway generation",
            "depth": 2,
            "profiles": [f"p{batch}"],
            "batch": batch,
        }) as observed:
            observed.generate(f"response {batch}")
        cycle(value)

    read = read_request_previews(tmp_path, attempt_id="attempt-1")
    index = read["index"]
    assert index["pool_size"] == 15
    assert len(index["slots"]) == 15
    body = read["bodies"][0]
    assert [entry["text"] for entry in body["entries"]] == [
        "response 1", "response 2", "response 3"
    ]
    assert index["slots"][1]["status"] == "idle"
    assert index["slots"][0]["status"] == "completed"


def test_concurrent_requests_occupy_distinct_slots(tmp_path):
    value = observer(tmp_path, pool_size=2)
    entered = threading.Barrier(3)
    release = threading.Event()

    def run(profile):
        with value.observe(StreamingClient(), {
            "role": "Pathway generation",
            "profiles": [profile],
            "batch": 1,
        }) as observed:
            entered.wait()
            release.wait(2)
            observed.generate(profile)

    threads = [threading.Thread(target=run, args=(profile,)) for profile in ("p1", "p2")]
    for thread in threads:
        thread.start()
    entered.wait(timeout=2)
    assert [slot["status"] for slot in value.slots] == ["running", "running"]
    release.set()
    for thread in threads:
        thread.join(timeout=2)
    cycle(value)
    assert all(slot["status"] == "completed" for slot in value.slots)


def test_many_concurrent_slots_stream_and_complete(tmp_path):
    pool_size = 20
    value = observer(tmp_path, pool_size=pool_size)
    entered = threading.Barrier(pool_size + 1)
    release = threading.Event()

    def run(profile):
        with value.observe(StreamingClient(), {
            "role": "Pathway generation",
            "profiles": [profile],
            "batch": 3,
        }) as observed:
            entered.wait()
            release.wait(5)
            for chunk in ("alpha ", "beta ", "gamma"):
                observed.generate(chunk)

    threads = [
        threading.Thread(target=run, args=(f"profile-{index}",))
        for index in range(pool_size)
    ]
    for thread in threads:
        thread.start()
    entered.wait(timeout=5)
    assert all(slot["status"] == "running" for slot in value.slots)
    release.set()
    for thread in threads:
        thread.join(timeout=5)
    cycle(value)

    read = read_request_previews(tmp_path, attempt_id="attempt-1")
    statuses = [slot["status"] for slot in read["index"]["slots"]]
    assert statuses == ["completed"] * pool_size
    texts = {
        entry["text"]
        for body in read["bodies"].values()
        for entry in body["entries"]
    }
    assert texts == {"alpha ", "beta ", "gamma"}


def test_retry_affinity_keeps_the_original_slot(tmp_path):
    value = observer(tmp_path, pool_size=2)
    client = StreamingClient()
    metadata = {"role": "Similarity review", "batch": 7, "attempt": 1}

    with value.observe(client, metadata, affinity="batch-7", retain=True) as observed:
        observed.generate("first attempt")
    first_slot = value.affinities["batch-7"]["slot"]

    metadata["attempt"] = 2
    with value.observe(client, metadata, affinity="batch-7", retain=True) as observed:
        observed.generate("second attempt")
    assert value.affinities["batch-7"]["slot"] == first_slot
    value.finish_affinity("batch-7")
    cycle(value)
    body = read_request_previews(tmp_path, attempt_id="attempt-1")["bodies"][first_slot]
    assert [entry["text"] for entry in body["entries"]] == [
        "first attempt", "second attempt"
    ]


def test_late_events_update_logs_without_overwriting_new_header(tmp_path):
    value = observer(tmp_path, pool_size=1)
    old = value._acquire({"role": "Old", "batch": 1})
    value.submit({**old, "call_id": "old", "call_number": 1,
                  "label": "Old · Batch 1", "text": "late", "status": "streaming"})
    value._release(old, "completed")
    new = value._acquire({"role": "New", "batch": 2})
    value._drain()

    assert value.slots[0]["metadata"]["role"] == "New"
    assert value.slots[0]["request_id"] == new["request_id"]
    assert value.entries[0][0]["text"] == "late"


def test_preview_coalesces_and_joins_once_per_dirty_slot(tmp_path):
    value = observer(tmp_path, pool_size=2)
    lease = value._acquire({"role": "Pathway generation", "batch": 1})
    for index in range(200):
        value.submit({**lease, "call_id": "call-1", "call_number": 1,
                      "text": f" chunk{index}", "status": "streaming"})
    value._release(lease, "completed")
    cycle(value)

    # One join, then one trim of a single entry: tokenization stays bounded
    # regardless of how many provider deltas arrived in the cycle.
    assert value.encoder.calls <= 4
    assert not value.entries.get(0)
    body = read_request_previews(tmp_path, attempt_id="attempt-1")["bodies"][0]
    assert body["entries"][-1]["text"].endswith("chunk199")
    assert body["entries"][-1]["text"].startswith(" chunk0")


def test_only_dirty_slot_files_are_rewritten(tmp_path):
    value = observer(tmp_path, pool_size=4)
    cycle(value)  # initial publication writes every slot once
    before = {
        slot: slot_path(tmp_path, slot).read_bytes()
        for slot in range(4)
    }
    revisions = {
        slot: revision
        for slot, revision in value.revisions.items()
    }

    lease = value._acquire({"role": "Pathway generation", "batch": 2})
    value.submit({**lease, "call_id": "call-9", "call_number": 1,
                  "text": "fresh", "status": "streaming"})
    value._release(lease, "completed")
    cycle(value)

    for slot in range(1, 4):
        assert slot_path(tmp_path, slot).read_bytes() == before[slot]
        assert value.revisions[slot] == revisions[slot]
    assert value.revisions[0] == revisions[0] + 1
    read = read_request_previews(
        tmp_path,
        attempt_id="attempt-1",
        known_revisions=value.revisions,
    )
    assert read["bodies"] == {}
    read = read_request_previews(
        tmp_path,
        attempt_id="attempt-1",
        known_revisions={slot: revisions[slot] for slot in range(4)},
    )
    assert set(read["bodies"]) == {0}
    assert read["bodies"][0]["entries"][-1]["text"] == "fresh"


def test_buffers_are_released_then_reloaded_on_slot_reuse(tmp_path):
    value = observer(tmp_path, pool_size=2)
    with value.observe(StreamingClient(), {"role": "R", "batch": 1}) as observed:
        observed.generate("retained history")
    cycle(value)
    assert 0 in value.released
    assert not value.entries.get(0)
    assert not value.dirty

    with value.observe(StreamingClient(), {"role": "R", "batch": 2}) as observed:
        observed.generate("new request")
    # The reload happens lazily inside the next drain cycle.
    assert 0 in value.released
    cycle(value)
    body = read_request_previews(tmp_path, attempt_id="attempt-1")["bodies"][0]
    assert [entry["text"] for entry in body["entries"]] == [
        "retained history", "new request"
    ]


def test_retained_history_stays_within_the_token_budget(tmp_path):
    value = observer(tmp_path, pool_size=1)
    lease = value._acquire({"role": "R", "batch": 1})
    huge = "x" * (TOKEN_LIMIT * 3) + "tail-marker"
    value.submit({**lease, "call_id": "call-1", "call_number": 1,
                  "text": huge, "status": "streaming"})
    value._release(lease, "completed")
    cycle(value)
    body = read_request_previews(tmp_path, attempt_id="attempt-1")["bodies"][0]
    text = body["entries"][-1]["text"]
    assert len(text) <= TOKEN_LIMIT
    assert text.endswith("tail-marker")


def test_queue_overflow_is_counted_per_slot(tmp_path):
    value = observer(tmp_path, pool_size=2)
    first = value._acquire({"role": "R", "batch": 1})
    second = value._acquire({"role": "R", "batch": 1})
    from pre_simulation.pathway_builder.headless.request_previews import QUEUE_CAPACITY
    for index in range(QUEUE_CAPACITY + 88):
        lease = first if index % 2 == 0 else second
        value.submit({**lease, "call_id": f"call-{index}", "call_number": index + 1,
                      "text": f"chunk-{index}", "status": "streaming"})
    cycle(value)

    read = read_request_previews(tmp_path, attempt_id="attempt-1")
    per_slot = {
        slot["slot"]: slot["dropped_updates"]
        for slot in read["index"]["slots"]
    }
    assert sum(per_slot.values()) == 88
    assert per_slot[0] > 0 and per_slot[1] > 0


def test_reader_reports_empty_and_unavailable_states(tmp_path):
    read = read_request_previews(tmp_path, attempt_id="attempt-1")
    assert read == {"index": None, "bodies": {}, "unavailable": False}

    index_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    index_path(tmp_path).write_text("{ not json", encoding="utf-8")
    read = read_request_previews(tmp_path, attempt_id="attempt-1")
    assert read["unavailable"] is True
    assert read["index"] is None

    cycle(observer(tmp_path, pool_size=2))
    read = read_request_previews(tmp_path, attempt_id="other-attempt")
    assert read["unavailable"] is True


def test_stop_performs_a_final_drain_and_releases_buffers(tmp_path):
    import tiktoken
    tiktoken.get_encoding("cl100k_base")  # warm the encoder so the join is not raced
    value = observer(tmp_path, pool_size=2)
    lease = value._acquire({"role": "R", "batch": 1})
    value.submit({**lease, "call_id": "call-1", "call_number": 1,
                  "text": "final text", "status": "streaming"})
    value.submit({**lease, "call_id": "call-1", "call_number": 1,
                  "text": "", "status": "received"})
    value._release(lease, "completed")
    value.stop()
    value.start()
    value.wait()
    assert not value.thread.is_alive()
    assert not value.queue and not value.entries
    body = json.loads(slot_path(tmp_path, 0).read_text(encoding="utf-8"))
    assert body["entries"][-1]["status"] == "received"
    assert body["entries"][-1]["text"] == "final text"
