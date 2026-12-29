from __future__ import annotations

import re
from typing import Any, Iterable


_DASH_TRANSLATION = str.maketrans(
    {
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "−": "-",
    }
)
_WHITESPACE_RE = re.compile(r"\s+")


def canonical_category_label(value: Any) -> str:
    """Comparison key for a category label: dash-unified, space-free, casefolded."""
    return _WHITESPACE_RE.sub("", str(value).translate(_DASH_TRANSLATION)).casefold()


def resolve_category_label(value: str, labels: Iterable[str]) -> str | None:
    """Return the configured label *value* refers to, or None when absent or ambiguous."""
    label_list = list(labels)
    if value in label_list:
        return value
    key = canonical_category_label(value)
    matches = [label for label in label_list if canonical_category_label(label) == key]
    return matches[0] if len(matches) == 1 else None
