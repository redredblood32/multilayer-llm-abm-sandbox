"""Source-linked rolling ledger projections; stored answers never undergo compression."""
import copy
from collections import OrderedDict
from functools import lru_cache

import tiktoken

from pre_simulation.pathway_builder.llm.preview_context import preview_role
from ..json_io import report
from .calls import call, Cancelled, check_cancel
from .contracts import summary_schema, validate_summary
from .repair_policies import summary as summary_repair
from .prompts import dumps, prompt, SUMMARY

TOKEN_LIMIT = 65_000
RECENT_TAIL = 12_000
SUMMARY_LIMIT = 6_000


class RowSerializationCache:
    """Per-respondent, bounded cache of immutable ledger-row variants.

    Keys capture the values, so even accidental row mutation cannot return stale
    text. Token counts always use the complete joined JSON, including boundaries.
    """
    def __init__(self, max_bytes=1_048_576, max_rows=128):
        self.entries = OrderedDict()
        self.max_bytes, self.max_rows, self.size = max_bytes, max_rows, 0

    def dumps(self, rows):
        parts = []
        for row in rows:
            key = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in row.items())
            cached = self.entries.get(key)
            if cached is None:
                text = dumps(row)
                size = len(text.encode("utf-8"))
                cached = (text, size)
                if size <= self.max_bytes:
                    self.entries[key] = cached
                    self.size += size
                    while self.size > self.max_bytes or len(self.entries) > self.max_rows:
                        self.size -= self.entries.popitem(last=False)[1][1]
            else:
                self.entries.move_to_end(key)
            parts.append(cached[0])
        return "[" + ",".join(parts) + "]"


@lru_cache(maxsize=8)
def encoding(model):
    try:
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            return tiktoken.get_encoding("o200k_base")
    except Exception:
        report(event="memory_tokenizer_unavailable", category="conservative_utf8_budget")
        return None


def tokens(value, model="", *, cache=None):
    if not value:
        return 0
    enc = encoding(model)
    text = cache.dumps(value) if cache is not None else dumps(value)
    # UTF-8 bytes are a conservative upper bound, never an optimistic token estimate.
    return len(enc.encode(text, disallowed_special=())) if enc else len(text.encode("utf-8"))


def answer_value(answer, question):
    if answer["answer_status"] != "answered":
        return ""
    if question["question_type"] == "free_text":
        return answer["answer_text"]
    selected = set(answer["selected_option_ids"])
    return [o["label"] for o in question["options"] if o["id"] in selected]


def ledger_rows(answers):
    return [{"id": f"L{unit['question_index'] + 1}", "question": unit["question"]["question"],
             "answer_status": unit["answer"]["answer_status"], "answer": answer_value(unit["answer"], unit["question"]),
             "explanation": unit["answer"]["response"]} for unit in answers]


def _tail(rows, budget, model, *, cache=None):
    # Canonical ledger objects add positive token cost. Count complete JSON
    # suffixes (not a sum of independently tokenized rows) at each boundary.
    low, high = 0, len(rows)
    while low < high:
        count = (low + high + 1) // 2
        size = tokens(rows[-count:], model, cache=cache) if cache is not None else tokens(rows[-count:], model)
        if size <= budget:
            low = count
        else:
            high = count - 1
    return rows[-low:] if low else []


def project_memory(record, instructions, deps):
    rows = record.get("_ledger_rows")
    if rows is None:
        rows = ledger_rows(record["answers"])
    model = deps.chat_descriptor.get("model", "")
    cache = getattr(deps, "memory_serialization_cache", None)
    limit = deps.memory_token_limit
    state = copy.deepcopy(record["memory"])
    summaries = state.get("summaries", {})
    projected = [{"id": row["id"], "question": row["question"], "answer_status": row["answer_status"],
                  "summary": summaries[row["id"]]} if row["id"] in summaries else row for row in rows]
    fallback = False
    estimated = tokens(projected, model, cache=cache)
    if estimated > limit:
        recent = _tail(rows, min(RECENT_TAIL, limit), model, cache=cache)
        older = projected[:len(rows) - len(recent)]
        if older:
            ids = [row["id"] for row in older]
            payload = {"agent_id": getattr(deps, "model_agent_id", None) or record["agent_id"]}
            if instructions:
                payload["survey_instructions_read_only"] = instructions
            payload["historical_answers"] = older
            try:
                deps.on_progress(phase="memory_summary", event="summarize_answer_history")
                with preview_role("memory_summary"):
                    replacement = call(deps.chat_client, prompt(payload, summary_schema(ids)), SUMMARY,
                                       {**deps.chat_descriptor.get("request_kwargs", {}), "max_tokens": SUMMARY_LIMIT},
                                       lambda data: validate_summary(data, ids), "memory_summary", deps,
                                       repair=summary_repair())
                summaries = {item["id"]: item["summary"] for item in replacement}
                projected = [{"id": row["id"], "question": row["question"], "answer_status": row["answer_status"],
                              "summary": summaries[row["id"]]} for row in rows[:len(older)]] + recent
                if tokens(projected, model, cache=cache) > limit:
                    raise ValueError("Summary projection exceeds the memory budget")
            except Cancelled:
                raise
            except Exception as exc:
                check_cancel(deps)
                fallback = True
                report(event="memory_fallback", stage="memory_summary", category="recent_context_fallback", exception_type=type(exc).__name__)
                projected = _tail(rows, limit, model, cache=cache)
            else:
                state["summaries"] = summaries
                state["compaction_count"] = state.get("compaction_count", 0) + 1
        else:
            fallback = True
            projected = _tail(projected, limit, model, cache=cache)
    # An oversized latest answer still supplies a clearly labelled bounded excerpt.
    if rows and not projected:
        latest = rows[-1]
        enc = encoding(model)
        text = dumps({"question": latest["question"], "answer": latest["answer"], "explanation": latest["explanation"]})
        pieces = enc.encode(text, disallowed_special=()) if enc else text.encode("utf-8")
        take = min(len(pieces), limit)
        while take > 0:
            projected = [{"id": latest["id"], "answer_status": latest["answer_status"],
                          "excerpt": enc.decode(pieces[:take]) if enc else pieces[:take].decode("utf-8", errors="ignore"), "truncated": True}]
            if tokens(projected, model, cache=cache) <= limit:
                break
            take //= 2
        if take == 0:
            projected = []
        fallback = True
    visible_ids = {r["id"] for r in projected}
    state.update(estimated_tokens=tokens(projected, model, cache=cache) if estimated > limit else estimated, fallback=fallback,
                 omitted_ids=[row["id"] for row in rows if row["id"] not in visible_ids])
    return projected, state
