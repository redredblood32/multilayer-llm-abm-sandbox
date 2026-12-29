"""Bounded, agent-local preparation for the inclusive 95% text duplicate rule."""
from collections import OrderedDict
from dataclasses import dataclass
import re
import sys
import unicodedata

from rapidfuzz.distance import Levenshtein

TEXT_DUPLICATE_SOURCE = "text_duplicate"
PAIR_BATCH_LIMIT = 1024
PREPARATION_CACHE_BYTES = 8 * 1024 * 1024
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class PreparedText:
    text: str
    length: int


def prepare_text(text: str) -> PreparedText:
    normalized = _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()
    return PreparedText(normalized, len(normalized))


def duplicate_similarity(left: PreparedText, right: PreparedText) -> float | None:
    if not left.length or not right.length:
        return None
    longest = max(left.length, right.length)
    allowed_edits = longest // 20
    if abs(left.length - right.length) > allowed_edits:
        return None
    if left.text == right.text:
        return 1.0
    distance = Levenshtein.distance(left.text, right.text, score_cutoff=allowed_edits)
    if 20 * distance > longest:
        return None
    return 1.0 - distance / longest


class AgentTextCache:
    """One agent per instance; capped retained allocations, including LRU overhead."""
    def __init__(self, agent_id, budget=PREPARATION_CACHE_BYTES):
        self.agent_id = str(agent_id)
        self.budget = max(0, int(budget))
        self._entries = OrderedDict()
        self._entry_bytes = 0

    @property
    def retained_bytes(self):
        return self._entry_bytes + sys.getsizeof(self._entries)

    def prepare(self, agent_id, text):
        if str(agent_id) != self.agent_id:
            raise ValueError("Text duplicate cache cannot compare different agents")
        if text in self._entries:
            self._entries.move_to_end(text)
            return self._entries[text][0]
        prepared = prepare_text(text)
        entry = (prepared, sys.getsizeof(text) + sys.getsizeof(prepared)
                 + sys.getsizeof(prepared.text) + sys.getsizeof(prepared.length) + 128)
        if entry[1] + sys.getsizeof(OrderedDict()) > self.budget:
            return prepared
        self._entries[text] = entry
        self._entry_bytes += entry[1]
        while self._entries and self.retained_bytes > self.budget:
            _, removed = self._entries.popitem(last=False)
            self._entry_bytes -= removed[1]
        if not self._entries:
            self._entries = OrderedDict()
        return prepared
