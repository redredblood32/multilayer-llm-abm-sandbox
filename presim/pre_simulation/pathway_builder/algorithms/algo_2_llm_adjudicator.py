"""LLM adjudicator for Algorithm 2 redundancy decisions."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import replace
from itertools import combinations

from shared_json_io.response_repair import repair_missing_fields

from pre_simulation.shared.json_repair import repair_json_value
from pre_simulation.pathway_builder.algorithms.algo_2_redundancy import (
    CLASSIFIER_CONTRACT_VERSION,
    SemanticPairScore,
    canonical_classifier_pair_key,
)

LLM_RETRY_DELAYS = (5, 10, 30)


ADJUDICATOR_SYSTEM_MESSAGE = (
    "You are Algorithm 2's redundancy adjudicator.\n\n"
    "Decide whether two behavioural pathway sentences express the same "
    "underlying behavioural mechanism.\n\n"
    "Return exclude only when sentence 2 is redundant with sentence 1 and can "
    "be removed without losing a distinct behavioural mechanism.\n\n"
    "Return include when sentence 2 adds a distinct mechanism, condition, "
    "tradeoff, emphasis, conflict, or useful behavioural nuance.\n\n"
    "If uncertain, return include.\n"
    "Judge only the behavioural mechanism expressed in the sentences.\n"
    "Return only valid JSON."
)

SET_ADJUDICATOR_SYSTEM_MESSAGE = (
    "You are Algorithm 2's redundancy adjudicator.\n\n"
    "For each independent comparison set, identify only groups of behavioural "
    "pathway sentences that are effectively the same.\n\n"
    "A duplicate group contains similar sentences that are either identical or "
    "close paraphrases expressing the same underlying behavioural mechanism. "
    "Every sentence in a group must be interchangeable with every other sentence "
    "in that group without losing a distinct behavioural meaning.\n\n"
    "Do not group sentences merely because they discuss the same topic or share "
    "keywords. Keep sentences separate when either sentence adds a distinct "
    "mechanism, condition, cause, consequence, tradeoff, emphasis, conflict, or "
    "useful behavioural nuance. If uncertain, do not create a duplicate group.\n\n"
    "Return only duplicate groups containing two or more zero-based item "
    "positions. Do not return "
    "singleton groups or otherwise return distinct items. Any item omitted from "
    "duplicates is assumed to be distinct and will be kept. Each item position "
    "may appear in at most one duplicate group within its own set. Return every "
    "supplied set "
    "integer exactly once, using an empty duplicates list when that set has no "
    "duplicates. Return only valid JSON."
)


def _normalise_decision(value, fail_policy="include"):
    decision = str(value or "").strip().lower()
    if decision in {"include", "keep", "distinct", "not_redundant"}:
        return "include"
    if decision in {"exclude", "remove", "redundant", "duplicate"}:
        return "exclude"
    fail_policy = str(fail_policy or "include").strip().lower()
    return "exclude" if fail_policy == "exclude" else "include"


def _parse_required_decision(value):
    return value if isinstance(value, str) and value in {"include", "exclude"} else None


def _review_rows(raw_response, collection, fields, corrections):
    """Recover JSON and repair only absent keys in the declared response shape."""
    data = repair_json_value(raw_response)
    if not isinstance(data, dict):
        return None, "invalid_json"
    data = repair_missing_fields(data, (collection,), "", corrections)
    rows = data.get(collection, [])
    if not isinstance(rows, list):
        return None, f"missing_{collection}"
    return [
        repair_missing_fields(row, fields, f"/{collection}/{index}", corrections)
        for index, row in enumerate(rows)
    ], ""


def _batched(items, batch_size):
    batch_size = max(1, int(batch_size or 1))
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def classifier_relationship_is_owned(comparison_set, left_id, right_id):
    """Guard classifier relationships against the set's explicit pair ownership."""
    pair_key = canonical_classifier_pair_key(left_id, right_id)
    return any(
        str(edge.get("pair_key") or "") == pair_key
        for edge in dict(comparison_set or {}).get("owned_pairs", []) or []
        if isinstance(edge, dict)
    )


def _run_coro_sync(coro):
    """Run a coroutine from sync Algorithm 2 code, even if a loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result = {}

    def _runner():
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:  # pragma: no cover - defensive handoff
            result["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


class LLMRedundancyAdjudicator:
    """Batch prompt an LLM for include/exclude redundancy decisions."""

    def __init__(
        self,
        client,
        *,
        batch_size=20,
        fail_policy="include",
        concurrent_requests=1,
        request_kwargs=None,
        retry_delays=None,
        sleep_fn=time.sleep,
        request_observer=None,
        preview_metadata=None,
    ):
        self.client = client
        self.batch_size = max(1, int(batch_size or 1))
        self.fail_policy = _normalise_decision(fail_policy, fail_policy="include")
        self.concurrent_requests = max(1, min(30, int(concurrent_requests or 1)))
        self.request_kwargs = dict(request_kwargs or {})
        self.retry_delays = tuple(
            LLM_RETRY_DELAYS if retry_delays is None else retry_delays
        )
        self.sleep_fn = sleep_fn
        self.system_message = ADJUDICATOR_SYSTEM_MESSAGE
        self.set_system_message = SET_ADJUDICATOR_SYSTEM_MESSAGE
        self._telemetry_lock = threading.Lock()
        self._logical_batch_counter = 0
        self._batch_telemetry = []
        self.request_observer = request_observer
        self.preview_metadata = dict(preview_metadata or {})

    def _observation(self, record):
        if self.request_observer is None:
            return nullcontext(self.client)
        return self.request_observer.observe(self.client, {
            **self.preview_metadata,
            "role": "Similarity review",
            "batch": record.get("batch_index"),
            "attempt": len(record.get("attempt_sizes") or []),
        }, affinity=record.get("request_id"), retain=True)

    def _finish_observation(self, record, status="completed"):
        if self.request_observer is not None:
            self.request_observer.finish_affinity(record.get("request_id"), status)

    def build_prompt(self, scores):
        pairs = []
        for index, score in enumerate(scores):
            pairs.append(
                {
                    "pair_id": f"p{index}",
                    "sentence_1": str(score.left_mechanism or ""),
                    "sentence_2": str(score.right_mechanism or ""),
                }
            )
        return (
            "Decide include or exclude for each pair.\n\n"
            "Decision meanings:\n"
            "- include: keep both sentences as distinct\n"
            "- exclude: pair is redundant\n\n"
            "Pairs:\n"
            f"{json.dumps(pairs, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON:\n"
            "{\n"
            '  "decisions": [\n'
            "    {\n"
            '      "pair_id": "p0",\n'
            '      "decision": "include"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    def build_set_prompt(self, comparison_sets):
        """Build a compact prompt while keeping durable version-3 IDs private."""
        return self._build_indexed_set_prompt(enumerate(comparison_sets or []))

    def _build_indexed_set_prompt(self, indexed_sets):
        """Original batch indexes remain stable when retries omit valid siblings."""
        prompt_sets = []
        for set_ref, payload in indexed_sets:
            payload = dict(payload or {})
            prompt_sets.append({
                "set": set_ref,
                "items": [
                    str(item.get("sentence") or "")
                    for item in payload.get("items", []) or []
                ],
            })
        return (
            "Review every comparison set independently.\n\n"
            "Return only groups of two or more sentences that are identical or "
            "close paraphrases of the same behavioural mechanism. Every member "
            "of a group must be interchangeable with every other member.\n"
            "Do not group sentences that are merely related or that add distinct "
            "conditions, causes, consequences, tradeoffs, emphasis, conflicts, "
            "or useful nuance. If uncertain, omit the relationship.\n"
            "Item references are zero-based positions in each set's items array; "
            "never combine items from different sets. Preserve the supplied set integers. "
            "Do not return singleton groups. Omitted items are distinct and "
            "will be kept. Return each set exactly once; use duplicates "
            "as an empty list when the set has no duplicates.\n\n"
            "Comparison sets:\n"
            f"{json.dumps({'sets': prompt_sets}, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON:\n"
            "{\n"
            '  "sets": [\n'
            "    {\n"
            f'      "set": {prompt_sets[0]["set"] if prompt_sets else 0},\n'
            '      "duplicates": [[0, 1]]\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    def _parse_available_duplicate_groups(
        self, raw_response, comparison_sets, *, set_refs=None, corrections=None
    ):
        """Decode positions to durable IDs, returning pending-list indexes."""
        response_sets, error = _review_rows(
            raw_response, "sets", ("set", "duplicates"), corrections if corrections is not None else [],
        )
        if error:
            return {}, error
        refs = (
            list(range(len(comparison_sets or [])))
            if set_refs is None else list(set_refs)
        )
        expected_refs = set(refs)
        by_set_ref = {}
        repeated_refs = set()
        parsed = {}
        invalid = False
        for entry in response_sets:
            ref = entry.get("set") if isinstance(entry, dict) else None
            if type(ref) is not int or ref not in expected_refs:
                invalid = True
                continue
            if ref in by_set_ref:
                repeated_refs.add(ref)
                invalid = True
            by_set_ref[ref] = entry
        for index, payload in enumerate(comparison_sets or []):
            payload = dict(payload or {})
            ref = refs[index]
            if ref in repeated_refs:
                continue
            entry = by_set_ref.get(ref)
            if not isinstance(entry, dict):
                continue
            duplicate_groups = entry.get("duplicates")
            if not isinstance(duplicate_groups, list):
                invalid = True
                continue
            item_ids = [
                str(item.get("item_id") or "")
                for item in payload.get("items", []) or []
            ]
            normalized_groups = []
            returned_ids = []
            valid = True
            for group in duplicate_groups:
                if not isinstance(group, list) or len(group) < 2:
                    valid = False
                    break
                if any(
                    type(position) is not int or not 0 <= position < len(item_ids)
                    for position in group
                ):
                    valid = False
                    break
                normalized = [item_ids[position] for position in group]
                if len(normalized) != len(set(normalized)):
                    valid = False
                    break
                normalized_groups.append(normalized)
                returned_ids.extend(normalized)
            if (
                not valid
                or len(returned_ids) != len(set(returned_ids))
            ):
                invalid = True
                continue
            parsed[index] = normalized_groups
        if len(parsed) == len(comparison_sets or []):
            return parsed, ""
        return parsed, "invalid_duplicate_groups" if invalid else "missing_set"

    def _apply_duplicate_groups(
        self,
        payload,
        duplicate_groups,
        *,
        error="",
        request_id="",
        batch_index=0,
        batch_position=0,
        batch_size=0,
        attempt_count=0,
    ):
        payload = dict(payload or {})
        item_ids = [
            str(item.get("item_id") or "")
            for item in payload.get("items", []) or []
        ]
        if error:
            duplicate_groups = (
                [item_ids]
                if self.fail_policy == "exclude"
                else []
            )
        group_by_item = {}
        for group_index, group in enumerate(duplicate_groups or []):
            for item_id in group:
                group_by_item[str(item_id)] = group_index

        pair_decisions = []
        for edge in payload.get("owned_pairs", []) or []:
            edge = dict(edge or {})
            left_id = str(edge.get("left_id") or "")
            right_id = str(edge.get("right_id") or "")
            if not classifier_relationship_is_owned(payload, left_id, right_id):
                continue
            pair_decisions.append({
                "pair_key": canonical_classifier_pair_key(left_id, right_id),
                "left_id": left_id,
                "right_id": right_id,
                "decision": (
                    "exclude"
                    if (
                        left_id in group_by_item
                        and group_by_item.get(left_id) == group_by_item.get(right_id)
                    )
                    else "include"
                ),
            })

        ignored_relationships = []
        for group in duplicate_groups or []:
            for left_id, right_id in combinations(group, 2):
                pair_key = canonical_classifier_pair_key(left_id, right_id)
                if not classifier_relationship_is_owned(
                    payload,
                    left_id,
                    right_id,
                ):
                    ignored_relationships.append({
                        "pair_key": pair_key,
                        "left_id": str(left_id),
                        "right_id": str(right_id),
                        "reason": "relationship_not_owned_by_set",
                    })

        return {
            **payload,
            "classifier_contract_version": CLASSIFIER_CONTRACT_VERSION,
            "duplicate_groups": [list(group) for group in duplicate_groups or []],
            "pair_decisions": pair_decisions,
            "ignored_relationships": ignored_relationships,
            "llm_adjudicated": not bool(error),
            "llm_error": str(error or ""),
            "classifier_request_id": str(request_id or ""),
            "classifier_batch_index": int(batch_index or 0),
            "classifier_batch_position": int(batch_position or 0),
            "classifier_batch_size": int(batch_size or 0),
            "classifier_attempt_count": int(attempt_count or 0),
        }

    def _parse_decisions(self, raw_response, scores):
        parsed, error = self._parse_available_decisions(raw_response, scores)
        if len(parsed) != len(scores):
            raise ValueError(error or "missing_decision")
        return [parsed[index] for index in range(len(scores))]

    def _parse_available_decisions(self, raw_response, scores, *, corrections=None):
        """Return every valid decision without discarding valid sibling entries."""
        decisions, error = _review_rows(
            raw_response, "decisions", ("pair_id", "decision"), corrections if corrections is not None else [],
        )
        if error:
            return {}, error
        by_pair_id = {}
        invalid_pair_ids = set()
        for entry in decisions:
            if not isinstance(entry, dict):
                continue
            pair_id = entry.get("pair_id")
            if not isinstance(pair_id, str) or not pair_id:
                continue
            if pair_id in by_pair_id:
                invalid_pair_ids.add(pair_id)
                continue
            decision = _parse_required_decision(entry.get("decision"))
            if decision is None:
                invalid_pair_ids.add(pair_id)
                continue
            by_pair_id[pair_id] = decision
        parsed = {}
        for index, _score in enumerate(scores):
            pair_id = f"p{index}"
            if pair_id in by_pair_id and pair_id not in invalid_pair_ids:
                parsed[index] = by_pair_id[pair_id]
        if len(parsed) == len(scores):
            return parsed, ""
        error = "invalid_decision" if invalid_pair_ids else "missing_decision"
        return parsed, error

    def _apply_decision(
        self,
        score,
        decision,
        *,
        error="",
        request_id="",
        batch_index=0,
        batch_position=0,
        batch_size=0,
        attempt_count=0,
    ):
        decision = _normalise_decision(decision, fail_policy=self.fail_policy)
        return replace(
            score,
            is_redundant=(decision == "exclude"),
            llm_decision=decision,
            llm_adjudicated=not bool(error),
            llm_error=str(error or ""),
            classifier_request_id=str(request_id or ""),
            classifier_batch_index=int(batch_index or 0),
            classifier_batch_position=int(batch_position or 0),
            classifier_batch_size=int(batch_size or 0),
            classifier_attempt_count=int(attempt_count or 0),
        )

    def _apply_error(self, scores, error, **metadata):
        return [
            self._apply_decision(
                score,
                self.fail_policy,
                error=error,
                **metadata,
            )
            for score in scores
        ]

    def _start_logical_batch(self, batch, *, batch_index=None):
        with self._telemetry_lock:
            if batch_index is None:
                self._logical_batch_counter += 1
                batch_index = self._logical_batch_counter
            else:
                batch_index = max(1, int(batch_index))
                self._logical_batch_counter = max(
                    self._logical_batch_counter,
                    batch_index,
                )
            record = {
                "request_id": f"classifier-batch-{batch_index}",
                "batch_index": batch_index,
                "batch_size": len(batch),
                "attempt_sizes": [],
            }
            self._batch_telemetry.append(record)
        return record

    def _record_attempt(self, record, size):
        with self._telemetry_lock:
            record["attempt_sizes"].append(int(size))

    def _record_corrections(self, record, attempt_index, corrections):
        if corrections:
            with self._telemetry_lock:
                record.setdefault("field_repairs", []).extend(
                    {**change, "attempt": attempt_index + 1} for change in corrections
                )

    def telemetry_snapshot(self):
        """Return immutable request-level telemetry for the adjudicator lifetime."""
        with self._telemetry_lock:
            batches = deepcopy(self._batch_telemetry)
        batch_sizes = [int(record["batch_size"]) for record in batches]
        attempt_sizes = [
            int(size)
            for record in batches
            for size in record.get("attempt_sizes", [])
        ]
        capacity = len(batch_sizes) * self.batch_size
        return {
            "classifier_request_count": len(batch_sizes),
            "classifier_batch_sizes": batch_sizes,
            "classifier_http_attempt_count": len(attempt_sizes),
            "classifier_attempt_sizes": attempt_sizes,
            "classifier_batch_fill_rate": (
                sum(batch_sizes) / capacity if capacity else 0.0
            ),
            "classifier_batches": batches,
        }

    def _batch_metadata(self, record, position, attempt_count):
        return {
            "request_id": record["request_id"],
            "batch_index": record["batch_index"],
            "batch_position": int(position) + 1,
            "batch_size": record["batch_size"],
            "attempt_count": attempt_count,
        }

    def _adjudicate_batch_sync(self, batch, record):
        retry_delays = list(self.retry_delays)
        unresolved = list(enumerate(batch))
        resolved = {}
        attempt_counts = {index: 0 for index in range(len(batch))}
        last_error = "missing_decision"
        for attempt_index in range(len(retry_delays) + 1):
            if not unresolved:
                break
            pending_scores = [score for _index, score in unresolved]
            self._record_attempt(record, len(pending_scores))
            for original_index, _score in unresolved:
                attempt_counts[original_index] += 1
            try:
                with self._observation(record) as client:
                    raw_response = client.generate(
                        self.build_prompt(pending_scores),
                        system_message=self.system_message,
                        request_kwargs=self.request_kwargs,
                    )
                corrections = []
                parsed, parse_error = self._parse_available_decisions(
                    raw_response,
                    pending_scores, corrections=corrections,
                )
                self._record_corrections(record, attempt_index, corrections)
                next_unresolved = []
                for pending_index, (original_index, score) in enumerate(unresolved):
                    if pending_index in parsed:
                        resolved[original_index] = self._apply_decision(
                            score,
                            parsed[pending_index],
                            **self._batch_metadata(
                                record,
                                original_index,
                                attempt_counts[original_index],
                            ),
                        )
                    else:
                        next_unresolved.append((original_index, score))
                unresolved = next_unresolved
                last_error = parse_error or "missing_decision"
            except Exception as exc:
                last_error = str(exc) or "llm_error"
            if unresolved and attempt_index < len(retry_delays):
                self.sleep_fn(retry_delays[attempt_index])
        for original_index, score in unresolved:
            resolved[original_index] = self._apply_decision(
                score,
                self.fail_policy,
                error=str(last_error or "llm_error") or "llm_error",
                **self._batch_metadata(
                    record,
                    original_index,
                    attempt_counts[original_index],
                ),
            )
        self._finish_observation(record, "failed" if unresolved else "completed")
        return [resolved[index] for index in range(len(batch))]

    def _adjudicate_set_batch_sync(self, batch, record):
        retry_delays = list(self.retry_delays)
        unresolved = list(enumerate(batch))
        resolved = {}
        attempt_counts = {index: 0 for index in range(len(batch))}
        last_error = "missing_set"
        for attempt_index in range(len(retry_delays) + 1):
            if not unresolved:
                break
            pending_sets = [payload for _index, payload in unresolved]
            self._record_attempt(record, len(pending_sets))
            for original_index, _payload in unresolved:
                attempt_counts[original_index] += 1
            try:
                with self._observation(record) as client:
                    raw_response = client.generate(
                        self._build_indexed_set_prompt(unresolved),
                        system_message=self.set_system_message,
                        request_kwargs=self.request_kwargs,
                    )
                corrections = []
                parsed, parse_error = self._parse_available_duplicate_groups(
                    raw_response,
                    pending_sets,
                    set_refs=[index for index, _payload in unresolved], corrections=corrections,
                )
                self._record_corrections(record, attempt_index, corrections)
                next_unresolved = []
                for pending_index, (original_index, payload) in enumerate(unresolved):
                    if pending_index in parsed:
                        resolved[original_index] = self._apply_duplicate_groups(
                            payload,
                            parsed[pending_index],
                            **self._batch_metadata(
                                record,
                                original_index,
                                attempt_counts[original_index],
                            ),
                        )
                    else:
                        next_unresolved.append((original_index, payload))
                unresolved = next_unresolved
                last_error = parse_error or "missing_set"
            except Exception as exc:
                last_error = str(exc) or "llm_error"
            if unresolved and attempt_index < len(retry_delays):
                self.sleep_fn(retry_delays[attempt_index])
        for original_index, payload in unresolved:
            resolved[original_index] = self._apply_duplicate_groups(
                payload,
                [],
                error=str(last_error or "llm_error"),
                **self._batch_metadata(
                    record,
                    original_index,
                    attempt_counts[original_index],
                ),
            )
        self._finish_observation(record, "failed" if unresolved else "completed")
        return [resolved[index] for index in range(len(batch))]

    def adjudicate_batch(self, scores, *, batch_index):
        """Adjudicate one durable provider batch with a stable batch index."""
        batch = list(scores or [])
        if not batch:
            return []
        if len(batch) > self.batch_size:
            raise ValueError(
                f"Classifier batch contains {len(batch)} scores; "
                f"maximum is {self.batch_size}."
            )
        record = self._start_logical_batch(batch, batch_index=batch_index)
        if self.concurrent_requests > 1 and hasattr(self.client, "async_generate"):
            return _run_coro_sync(
                self._adjudicate_async([(batch, record)])
            )
        return self._adjudicate_batch_sync(batch, record)

    def adjudicate_set_batch(self, comparison_sets, *, batch_index):
        """Adjudicate one durable sparse duplicate-group set batch."""
        # The caller cannot change nested item identity while a request is in flight.
        batch = deepcopy([dict(payload or {}) for payload in comparison_sets or []])
        if not batch:
            return []
        if len(batch) > self.batch_size:
            raise ValueError(
                f"Classifier batch contains {len(batch)} sets; "
                f"maximum is {self.batch_size}."
            )
        record = self._start_logical_batch(batch, batch_index=batch_index)
        if self.concurrent_requests > 1 and hasattr(self.client, "async_generate"):
            results = _run_coro_sync(
                self._adjudicate_set_batches_async([(batch, record)])
            )
            return results[0]
        return self._adjudicate_set_batch_sync(batch, record)

    def adjudicate_set_batches(self, indexed_batches):
        """Adjudicate a durable wave of stable-indexed set batches."""
        batches = []
        for batch_index, comparison_sets in indexed_batches or []:
            # Each concurrent request owns its own durable identity snapshot.
            batch = deepcopy([dict(payload or {}) for payload in comparison_sets or []])
            if not batch:
                continue
            if len(batch) > self.batch_size:
                raise ValueError(
                    f"Classifier batch contains {len(batch)} sets; "
                    f"maximum is {self.batch_size}."
                )
            batches.append((
                batch,
                self._start_logical_batch(batch, batch_index=batch_index),
            ))
        if (
            self.concurrent_requests > 1
            and hasattr(self.client, "async_generate")
            and batches
        ):
            return _run_coro_sync(self._adjudicate_set_batches_async(batches))
        return [
            self._adjudicate_set_batch_sync(batch, record)
            for batch, record in batches
        ]

    async def _sleep_after_async_error(self, delay):
        if self.sleep_fn is time.sleep:
            await asyncio.sleep(delay)
            return
        self.sleep_fn(delay)

    async def _adjudicate_batch_async(self, batch, semaphore, record):
        retry_delays = list(self.retry_delays)
        unresolved = list(enumerate(batch))
        resolved = {}
        attempt_counts = {index: 0 for index in range(len(batch))}
        last_error = "missing_decision"
        for attempt_index in range(len(retry_delays) + 1):
            if not unresolved:
                break
            pending_scores = [score for _index, score in unresolved]
            self._record_attempt(record, len(pending_scores))
            for original_index, _score in unresolved:
                attempt_counts[original_index] += 1
            try:
                async with semaphore:
                    with self._observation(record) as client:
                        raw_response = await client.async_generate(
                            self.build_prompt(pending_scores),
                            system_message=self.system_message,
                            request_kwargs=self.request_kwargs,
                        )
                corrections = []
                parsed, parse_error = self._parse_available_decisions(
                    raw_response,
                    pending_scores, corrections=corrections,
                )
                self._record_corrections(record, attempt_index, corrections)
                next_unresolved = []
                for pending_index, (original_index, score) in enumerate(unresolved):
                    if pending_index in parsed:
                        resolved[original_index] = self._apply_decision(
                            score,
                            parsed[pending_index],
                            **self._batch_metadata(
                                record,
                                original_index,
                                attempt_counts[original_index],
                            ),
                        )
                    else:
                        next_unresolved.append((original_index, score))
                unresolved = next_unresolved
                last_error = parse_error or "missing_decision"
            except Exception as exc:
                last_error = str(exc) or "llm_error"
            if unresolved and attempt_index < len(retry_delays):
                await self._sleep_after_async_error(retry_delays[attempt_index])
        for original_index, score in unresolved:
            resolved[original_index] = self._apply_decision(
                score,
                self.fail_policy,
                error=str(last_error or "llm_error") or "llm_error",
                **self._batch_metadata(
                    record,
                    original_index,
                    attempt_counts[original_index],
                ),
            )
        self._finish_observation(record, "failed" if unresolved else "completed")
        return [resolved[index] for index in range(len(batch))]

    async def _adjudicate_set_batch_async(self, batch, semaphore, record):
        retry_delays = list(self.retry_delays)
        unresolved = list(enumerate(batch))
        resolved = {}
        attempt_counts = {index: 0 for index in range(len(batch))}
        last_error = "missing_set"
        for attempt_index in range(len(retry_delays) + 1):
            if not unresolved:
                break
            pending_sets = [payload for _index, payload in unresolved]
            self._record_attempt(record, len(pending_sets))
            for original_index, _payload in unresolved:
                attempt_counts[original_index] += 1
            try:
                async with semaphore:
                    with self._observation(record) as client:
                        raw_response = await client.async_generate(
                            self._build_indexed_set_prompt(unresolved),
                            system_message=self.set_system_message,
                            request_kwargs=self.request_kwargs,
                        )
                corrections = []
                parsed, parse_error = self._parse_available_duplicate_groups(
                    raw_response,
                    pending_sets,
                    set_refs=[index for index, _payload in unresolved], corrections=corrections,
                )
                self._record_corrections(record, attempt_index, corrections)
                next_unresolved = []
                for pending_index, (original_index, payload) in enumerate(unresolved):
                    if pending_index in parsed:
                        resolved[original_index] = self._apply_duplicate_groups(
                            payload,
                            parsed[pending_index],
                            **self._batch_metadata(
                                record,
                                original_index,
                                attempt_counts[original_index],
                            ),
                        )
                    else:
                        next_unresolved.append((original_index, payload))
                unresolved = next_unresolved
                last_error = parse_error or "missing_set"
            except Exception as exc:
                last_error = str(exc) or "llm_error"
            if unresolved and attempt_index < len(retry_delays):
                await self._sleep_after_async_error(retry_delays[attempt_index])
        for original_index, payload in unresolved:
            resolved[original_index] = self._apply_duplicate_groups(
                payload,
                [],
                error=str(last_error or "llm_error"),
                **self._batch_metadata(
                    record,
                    original_index,
                    attempt_counts[original_index],
                ),
            )
        self._finish_observation(record, "failed" if unresolved else "completed")
        return [resolved[index] for index in range(len(batch))]

    async def _adjudicate_async(self, batches):
        semaphore = asyncio.Semaphore(self.concurrent_requests)
        tasks = [
            self._adjudicate_batch_async(batch, semaphore, record)
            for batch, record in batches
            if batch
        ]
        batch_results = await asyncio.gather(*tasks)
        updated = []
        for batch_result in batch_results:
            updated.extend(batch_result)
        return updated

    async def _adjudicate_set_batches_async(self, batches):
        semaphore = asyncio.Semaphore(self.concurrent_requests)
        tasks = [
            self._adjudicate_set_batch_async(batch, semaphore, record)
            for batch, record in batches
            if batch
        ]
        return await asyncio.gather(*tasks)

    def adjudicate_sets(self, comparison_sets):
        """Adjudicate all sparse duplicate-group sets, batching by set count."""
        indexed_batches = [
            (batch_index, batch)
            for batch_index, batch in enumerate(
                _batched(list(comparison_sets or []), self.batch_size),
                start=1,
            )
        ]
        results = self.adjudicate_set_batches(indexed_batches)
        return [payload for batch_result in results for payload in batch_result]

    def adjudicate(self, scores):
        """Return updated scores in the same order."""
        batches = [
            (batch, self._start_logical_batch(batch))
            for batch in _batched(list(scores or []), self.batch_size)
        ]
        if (
            self.concurrent_requests > 1
            and hasattr(self.client, "async_generate")
            and batches
        ):
            return _run_coro_sync(self._adjudicate_async(batches))

        updated = []
        for batch, record in batches:
            if not batch:
                continue
            updated.extend(self._adjudicate_batch_sync(batch, record))
        return updated


__all__ = [
    "ADJUDICATOR_SYSTEM_MESSAGE",
    "SET_ADJUDICATOR_SYSTEM_MESSAGE",
    "LLM_RETRY_DELAYS",
    "LLMRedundancyAdjudicator",
    "classifier_relationship_is_owned",
]
