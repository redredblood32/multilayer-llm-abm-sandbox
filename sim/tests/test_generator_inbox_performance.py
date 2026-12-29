"""Inbox burst regressions: bounded copying, ordered landing, and safe boundaries."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import patch

from simulation_engine.sub_agents import generator_main as gm


def _payload(index):
    return {
        "sender_id": f"sender-{index}",
        "narrative": "Burst report",
        "content": [{"message": "x" * 100, "index": index}],
    }


def _record_count(value):
    """Count inbound records visited by a copy, including a whole-inbox copy."""
    if isinstance(value, dict):
        if {"sequence", "sender_kind", "docking_narrative", "content"} <= value.keys():
            return 1
        return sum(_record_count(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_record_count(item) for item in value)
    return 0


class GeneratorInboxPerformanceTests(unittest.TestCase):
    def test_copy_preparation_failure_cannot_partially_land(self):
        real_copy = gm._json_copy
        for failed_label in (
            "Generator inbound mirror record",
            "Generator landed inbound record",
        ):
            with self.subTest(failed_label=failed_label):
                generator = gm.Generator("generator-1")
                generator.content_landing(_payload(0))
                before = generator.pending_inbound_snapshot()
                mirror = generator.json_task["memory"]

                def failing_copy(value, *, label):
                    if label == failed_label:
                        raise TypeError("injected copy failure")
                    return real_copy(value, label=label)

                with patch.object(gm, "_json_copy", side_effect=failing_copy):
                    with self.assertRaisesRegex(TypeError, "injected copy failure"):
                        generator.content_landing(_payload(1))
                self.assertEqual(generator.pending_inbound_snapshot(), before)
                self.assertIs(generator.json_task["memory"], mirror)
                self.assertEqual(mirror, before)
                self.assertEqual(generator._inbound_sequence, 1)
                self.assertEqual(generator.content_landing(_payload(2))["sequence"], 2)

    def test_bursts_copy_only_new_records_and_preserve_order(self):
        real_copy = gm._json_copy
        for size in (1000, 2000, 4000):
            with self.subTest(size=size):
                generator = gm.Generator("generator-1")
                copied_records = 0

                def counted_copy(value, *, label):
                    nonlocal copied_records
                    copied_records += _record_count(value)
                    return real_copy(value, label=label)

                # Snapshot reads are deliberately outside the insertion budget.
                with patch.object(gm, "_json_copy", side_effect=counted_copy):
                    for index in range(size):
                        before = copied_records
                        landed = generator.content_landing(_payload(index))
                        self.assertEqual(landed["sequence"], index + 1)
                        self.assertLessEqual(copied_records - before, 3)
                self.assertGreater(copied_records, 0)
                self.assertLessEqual(copied_records, 3 * size)
                records = generator.pending_inbound_snapshot()
                self.assertEqual(len(records), size)
                self.assertEqual([r["sequence"] for r in records], list(range(1, size + 1)))
                self.assertEqual([r["content"][0]["index"] for r in records], list(range(size)))
                self.assertEqual(generator.json_task["memory"], records)

    def test_successful_settlement_keeps_late_mirror_without_copying(self):
        generator = gm.Generator("generator-1")
        generator.content_landing(_payload(0))
        generator._begin_activation()
        generator.content_landing(_payload(1))
        mirror = generator.json_task["memory"]
        generator.content_landing(_payload(2))
        self.assertIs(generator.json_task["memory"], mirror)
        self.assertEqual([r["sequence"] for r in generator.pending_inbound_snapshot()], [2, 3])
        self.assertEqual([r["sequence"] for r in generator._pending_or_active_inbound_snapshot()], [1])

        with patch.object(gm, "_json_copy", side_effect=AssertionError("settlement copied inbox")):
            generator._settle_activation(completed=True)
        self.assertIs(generator.json_task["memory"], mirror)
        self.assertEqual([r["sequence"] for r in mirror], [2, 3])
        self.assertEqual(generator._active_inbound, [])

    def test_failure_rebuilds_mirror_once_from_authoritative_records(self):
        generator = gm.Generator("generator-1")
        generator.content_landing(_payload(0))
        generator._begin_activation()
        generator.content_landing(_payload(1))
        generator.json_task["memory"][0]["content"][0]["index"] = -1
        with patch.object(gm, "_json_copy", wraps=gm._json_copy) as copy_spy:
            generator._settle_activation(completed=False)
        self.assertEqual(copy_spy.call_count, 1)
        records = generator.pending_inbound_snapshot()
        self.assertEqual([r["sequence"] for r in records], [1, 2])
        self.assertEqual([r["content"][0]["index"] for r in records], [0, 1])
        self.assertEqual(generator.json_task["memory"], records)
        generator.json_task["memory"][0]["content"][0]["index"] = -2
        self.assertEqual(generator.pending_inbound_snapshot()[0]["content"][0]["index"], 0)

    def test_concurrent_producers_do_not_lose_or_reorder_committed_messages(self):
        generator = gm.Generator("generator-1")
        workers, per_worker = 8, 100
        barrier = Barrier(workers)

        def produce(worker):
            barrier.wait(timeout=10)
            return [
                generator.content_landing(_payload(worker * per_worker + index))
                for index in range(per_worker)
            ]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(produce, range(workers)))
        receipts = [record for batch in batches for record in batch]
        records = generator.pending_inbound_snapshot()
        self.assertEqual(len(records), workers * per_worker)
        self.assertEqual([r["sequence"] for r in records], list(range(1, len(records) + 1)))
        self.assertEqual({r["content"][0]["index"] for r in records}, set(range(len(records))))
        self.assertEqual(records, sorted(receipts, key=lambda r: r["sequence"]))
        self.assertEqual(generator.json_task["memory"], records)
        for batch in batches:
            sequences = [r["sequence"] for r in batch]
            self.assertEqual(sequences, sorted(sequences))


if __name__ == "__main__":
    unittest.main()
