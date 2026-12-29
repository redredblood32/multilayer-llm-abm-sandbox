from __future__ import annotations

import ast
import json
import re
from typing import Any, Callable, Iterable, Iterator


JsonValue = dict[str, Any] | list[Any]
ValueRepairTier = Callable[[Any], JsonValue | None]
RepairTier = Callable[[Any], dict[str, Any] | None]
_OPEN_TO_CLOSE = {"{": "}", "[": "]"}
_CLOSE_CHARS = set(_OPEN_TO_CLOSE.values())
_UNSUPPORTED_LITERAL = object()
_FENCE_RE = re.compile(
    r"(```|''')\s*(?:json)?\s*\n?(.*?)\n?\1",
    re.IGNORECASE | re.DOTALL,
)


def _as_json_value(data: Any) -> JsonValue | None:
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        return data
    return None


def _as_json_object(data: Any) -> dict[str, Any] | None:
    return data if isinstance(data, dict) else None


def try_load_json_value(raw_text: Any) -> JsonValue | None:
    """Return a parsed JSON object/list, or ``None`` on failure."""
    if isinstance(raw_text, (dict, list)):
        return raw_text
    try:
        data = json.loads(str(raw_text or "").strip())
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return _as_json_value(data)


def try_load_json_object(raw_text: Any) -> dict[str, Any] | None:
    """Return a parsed JSON object dict, or ``None`` on failure."""
    return _as_json_object(try_load_json_value(raw_text))


def iter_fenced_json_bodies(raw_text: Any) -> Iterator[str]:
    """Yield non-empty fenced JSON-ish bodies from markdown or quote fences."""
    text = str(raw_text or "").strip()
    for fence_match in _FENCE_RE.finditer(text):
        fenced_body = fence_match.group(2).strip()
        if fenced_body:
            yield fenced_body


def extract_fenced_json_body(raw_text: Any) -> str | None:
    """Return fenced JSON body text when present, else ``None``."""
    return next(iter_fenced_json_bodies(raw_text), None)


def iter_balanced_json_values(raw_text: Any) -> Iterator[str]:
    """Yield balanced object/array substrings found inside arbitrary text."""
    text = str(raw_text or "").strip()
    if not text:
        return

    start = 0
    while start < len(text):
        first_char = text[start]
        if first_char not in _OPEN_TO_CLOSE:
            start += 1
            continue

        stack = [_OPEN_TO_CLOSE[first_char]]
        in_string = False
        escaped = False
        yielded = False
        for index in range(start + 1, len(text)):
            char = text[index]

            if escaped:
                escaped = False
                continue

            if in_string:
                if char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
                continue
            if char in _OPEN_TO_CLOSE:
                stack.append(_OPEN_TO_CLOSE[char])
                continue
            if char not in _CLOSE_CHARS:
                continue
            if not stack or char != stack[-1]:
                break

            stack.pop()
            if not stack:
                yield text[start:index + 1]
                start = index + 1
                yielded = True
                break
        if not yielded:
            start += 1


def extract_balanced_json_value(raw_text: Any) -> str | None:
    """Return the first balanced JSON object/array substring, or ``None``."""
    return next(iter_balanced_json_values(raw_text), None)


def extract_balanced_json_object(raw_text: Any) -> str | None:
    """Return the first balanced JSON object substring, or ``None``."""
    for candidate in iter_balanced_json_values(raw_text):
        if candidate.lstrip().startswith("{"):
            return candidate
    return None


def escape_control_chars_inside_json_strings(raw_text: Any) -> str:
    """Escape raw control characters that appear inside JSON strings."""
    text = str(raw_text or "").strip()
    if not text:
        return text

    chunks: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if escaped:
            chunks.append(char)
            escaped = False
            continue

        if in_string:
            if char == "\\":
                chunks.append(char)
                escaped = True
                continue
            if char == '"':
                chunks.append(char)
                in_string = False
                continue
            if char == "\n":
                chunks.append("\\n")
                continue
            if char == "\r":
                chunks.append("\\r")
                continue
            if char == "\t":
                chunks.append("\\t")
                continue
            if ord(char) < 32:
                chunks.append(f"\\u{ord(char):04x}")
                continue

            chunks.append(char)
            continue

        chunks.append(char)
        if char == '"':
            in_string = True

    return "".join(chunks)


def remove_trailing_commas_outside_strings(raw_text: Any) -> str:
    """Remove commas before ``}`` or ``]`` when they appear outside strings."""
    text = str(raw_text or "").strip()
    if not text:
        return text

    chunks: list[str] = []
    in_string = False
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]

        if escaped:
            chunks.append(char)
            escaped = False
            index += 1
            continue

        if in_string:
            chunks.append(char)
            if char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if char == '"':
            chunks.append(char)
            in_string = True
            index += 1
            continue

        if char == ",":
            lookahead = index + 1
            while lookahead < len(text) and text[lookahead] in " \t\r\n":
                lookahead += 1
            if lookahead < len(text) and text[lookahead] in "}]":
                index += 1
                continue

        chunks.append(char)
        index += 1

    return "".join(chunks)


def _unique_candidates(candidates: Iterable[str]) -> Iterator[str]:
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        yield candidate


def _literal_to_json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return _UNSUPPORTED_LITERAL
            normalized_item = _literal_to_json_compatible(item)
            if normalized_item is _UNSUPPORTED_LITERAL:
                return _UNSUPPORTED_LITERAL
            normalized[key] = normalized_item
        return normalized
    if isinstance(value, (list, tuple)):
        normalized_items = []
        for item in value:
            normalized_item = _literal_to_json_compatible(item)
            if normalized_item is _UNSUPPORTED_LITERAL:
                return _UNSUPPORTED_LITERAL
            normalized_items.append(normalized_item)
        return normalized_items
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return _UNSUPPORTED_LITERAL


def try_load_python_literal_value(raw_text: Any) -> JsonValue | None:
    """Return a JSON-compatible dict/list from a safe Python literal."""
    if isinstance(raw_text, (dict, list)):
        return raw_text
    try:
        data = ast.literal_eval(str(raw_text or "").strip())
    except (TypeError, ValueError, SyntaxError):
        return None

    normalized = _literal_to_json_compatible(data)
    if normalized is _UNSUPPORTED_LITERAL:
        return None
    return _as_json_value(normalized)


def _try_value_candidates(
    candidates: Iterable[str],
    loader: Callable[[Any], JsonValue | None],
) -> JsonValue | None:
    for candidate in _unique_candidates(candidates):
        parsed = loader(candidate)
        if parsed is not None:
            return parsed
    return None


def _try_object_candidates(
    candidates: Iterable[str],
    loader: Callable[[Any], dict[str, Any] | None],
) -> dict[str, Any] | None:
    for candidate in _unique_candidates(candidates):
        parsed = loader(candidate)
        if parsed is not None:
            return parsed
    return None


def _balanced_value_candidates(raw_text: Any) -> Iterator[str]:
    yield from iter_balanced_json_values(raw_text)


def repair_value_tier_direct_json(raw_text: Any) -> JsonValue | None:
    """Try direct JSON parsing with no repair."""
    return try_load_json_value(raw_text)


def repair_value_tier_extract_fence(raw_text: Any) -> JsonValue | None:
    """Try parsing the body of a fenced JSON block."""
    return _try_value_candidates(iter_fenced_json_bodies(raw_text), try_load_json_value)


def repair_value_tier_extract_balanced_value(raw_text: Any) -> JsonValue | None:
    """Try parsing the first valid balanced object/list in the text."""
    return _try_value_candidates(_balanced_value_candidates(raw_text), try_load_json_value)


def repair_value_tier_escape_control_chars(raw_text: Any) -> JsonValue | None:
    """Try parsing after escaping invalid control chars inside strings."""
    repaired_text = escape_control_chars_inside_json_strings(raw_text)
    return try_load_json_value(repaired_text)


def repair_value_tier_extract_then_escape(raw_text: Any) -> JsonValue | None:
    """Try extracting balanced values and escaping control chars inside them."""
    candidates = (
        escape_control_chars_inside_json_strings(candidate)
        for candidate in _balanced_value_candidates(raw_text)
    )
    return _try_value_candidates(candidates, try_load_json_value)


def repair_value_tier_remove_trailing_commas(raw_text: Any) -> JsonValue | None:
    """Try parsing after removing trailing commas outside strings."""
    repaired_text = remove_trailing_commas_outside_strings(raw_text)
    return try_load_json_value(repaired_text)


def repair_value_tier_extract_then_remove_trailing_commas(raw_text: Any) -> JsonValue | None:
    """Try extracting balanced values and removing trailing commas."""
    candidates = (
        remove_trailing_commas_outside_strings(candidate)
        for candidate in _balanced_value_candidates(raw_text)
    )
    return _try_value_candidates(candidates, try_load_json_value)


def repair_value_tier_python_literal(raw_text: Any) -> JsonValue | None:
    """Try safe Python literal parsing for single-quoted dict/list output."""
    candidates = [
        str(raw_text or "").strip(),
        *list(iter_fenced_json_bodies(raw_text)),
        *list(_balanced_value_candidates(raw_text)),
    ]
    return _try_value_candidates(candidates, try_load_python_literal_value)


def repair_tier_direct_json(raw_text: Any) -> dict[str, Any] | None:
    """Try direct JSON parsing with no repair."""
    return _as_json_object(repair_value_tier_direct_json(raw_text))


def repair_tier_extract_fence(raw_text: Any) -> dict[str, Any] | None:
    """Try parsing the body of a fenced JSON block."""
    return _as_json_object(repair_value_tier_extract_fence(raw_text))


def repair_tier_extract_balanced_object(raw_text: Any) -> dict[str, Any] | None:
    """Try parsing the first balanced JSON object in the text."""
    return _try_object_candidates(
        (
            candidate
            for candidate in _balanced_value_candidates(raw_text)
            if candidate.lstrip().startswith("{")
        ),
        try_load_json_object,
    )


def repair_tier_escape_control_chars(raw_text: Any) -> dict[str, Any] | None:
    """Try parsing after escaping invalid control chars inside strings."""
    return _as_json_object(repair_value_tier_escape_control_chars(raw_text))


def repair_tier_extract_then_escape(raw_text: Any) -> dict[str, Any] | None:
    """Try extracting the main object and escaping control chars inside it."""
    candidates = (
        escape_control_chars_inside_json_strings(candidate)
        for candidate in _balanced_value_candidates(raw_text)
        if candidate.lstrip().startswith("{")
    )
    return _try_object_candidates(candidates, try_load_json_object)


def repair_tier_remove_trailing_commas(raw_text: Any) -> dict[str, Any] | None:
    """Try parsing after removing trailing commas outside strings."""
    return _as_json_object(repair_value_tier_remove_trailing_commas(raw_text))


def repair_tier_extract_then_remove_trailing_commas(raw_text: Any) -> dict[str, Any] | None:
    """Try extracting the main object and removing trailing commas."""
    candidates = (
        remove_trailing_commas_outside_strings(candidate)
        for candidate in _balanced_value_candidates(raw_text)
        if candidate.lstrip().startswith("{")
    )
    return _try_object_candidates(candidates, try_load_json_object)


def repair_tier_python_literal(raw_text: Any) -> dict[str, Any] | None:
    """Try safe Python literal parsing for single-quoted dict output."""
    return _as_json_object(repair_value_tier_python_literal(raw_text))


VALUE_REPAIR_TIERS: tuple[ValueRepairTier, ...] = (
    repair_value_tier_direct_json,
    repair_value_tier_extract_fence,
    repair_value_tier_extract_balanced_value,
    repair_value_tier_escape_control_chars,
    repair_value_tier_extract_then_escape,
    repair_value_tier_remove_trailing_commas,
    repair_value_tier_extract_then_remove_trailing_commas,
    repair_value_tier_python_literal,
)


REPAIR_TIERS: tuple[RepairTier, ...] = (
    repair_tier_direct_json,
    repair_tier_extract_fence,
    repair_tier_extract_balanced_object,
    repair_tier_escape_control_chars,
    repair_tier_extract_then_escape,
    repair_tier_remove_trailing_commas,
    repair_tier_extract_then_remove_trailing_commas,
    repair_tier_python_literal,
)


def repair_json_value(
    raw_text: Any,
    *,
    tiers: tuple[ValueRepairTier, ...] = VALUE_REPAIR_TIERS,
    strict: bool = False,
    on_repair: Callable[[str], None] | None = None,
) -> JsonValue | None:
    """Return the first successfully repaired JSON object/list, or ``None``."""
    if strict:
        return _strict_repair_value(raw_text, on_repair=on_repair)
    for tier in tiers:
        repaired = tier(raw_text)
        if repaired is not None:
            return repaired
    return None


def repair_json_object(
    raw_text: Any,
    *,
    tiers: tuple[RepairTier, ...] = REPAIR_TIERS,
    strict: bool = False,
    on_repair: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Return the first successfully repaired JSON object, or ``None``."""
    if strict:
        return _as_json_object(_strict_repair_value(raw_text, on_repair=on_repair))
    for tier in tiers:
        repaired = tier(raw_text)
        if repaired is not None:
            return repaired
    return None


class JsonRepairError(ValueError):
    """An ambiguous payload must not be made valid by lossy repair."""


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise JsonRepairError(f"Duplicate JSON key: {key}.")
        result[key] = value
    return result


def _strict_literal(text):
    tree = ast.parse(text, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [ast.literal_eval(key) for key in node.keys]
            if len(keys) != len(set(keys)):
                raise JsonRepairError("Duplicate object key in Python literal.")
    return _literal_to_json_compatible(ast.literal_eval(tree))


def _complete_candidates(text):
    """Scan whole top-level values; never salvage a child of a truncated value."""
    start, stack, quote, escaped = None, [], None, False
    for index, char in enumerate(text):
        if start is None:
            if char in _OPEN_TO_CLOSE:
                start, stack = index, [_OPEN_TO_CLOSE[char]]
            continue
        if escaped:
            escaped = False
        elif quote:
            if char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in {'"', "'"}:
            quote = char
        elif char in _OPEN_TO_CLOSE:
            stack.append(_OPEN_TO_CLOSE[char])
        elif char in _CLOSE_CHARS:
            if not stack or stack.pop() != char:
                raise JsonRepairError("Mismatched JSON delimiters.")
            if not stack:
                yield text[start:index + 1]
                start = None
    if start is not None:
        raise JsonRepairError("Incomplete JSON value; cannot repair missing content.")


def _strict_repair_value(raw_text, *, on_repair=None):
    import math

    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise JsonRepairError("Non-finite JSON number.")
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise JsonRepairError("JSON object keys must be strings.")
            for item in value.values():
                finite(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                finite(item)

    if isinstance(raw_text, (dict, list)):
        finite(raw_text)
        if on_repair:
            on_repair("direct")
        return raw_text
    text = str(raw_text or "").strip()
    if not text:
        return None
    # Saved worker documents and most provider responses are already valid JSON.
    # Do not scan/copy them through every repair tier before attempting a parse.
    try:
        direct = json.loads(text, object_pairs_hook=_unique_pairs)
    except JsonRepairError:
        raise
    except (ValueError, TypeError):
        pass
    else:
        finite(direct)
        if on_repair:
            on_repair("direct")
        return _as_json_value(direct)
    # These are formatting repairs only. Delimiters and missing fields are not invented.
    candidates = list(_complete_candidates(text))
    found = []
    for candidate in candidates:
        parsed = None
        variants = list(_unique_candidates([
            candidate, escape_control_chars_inside_json_strings(candidate),
            remove_trailing_commas_outside_strings(candidate),
            remove_trailing_commas_outside_strings(escape_control_chars_inside_json_strings(candidate)),
        ]))
        for variant in variants:
            try:
                parsed = json.loads(variant, object_pairs_hook=_unique_pairs)
                break
            except JsonRepairError:
                raise
            except (ValueError, TypeError):
                continue
        if parsed is None:
            try:
                parsed = _strict_literal(candidate)
            except JsonRepairError:
                raise
            except (ValueError, TypeError, SyntaxError):
                continue
        if isinstance(parsed, (dict, list)):
            finite(parsed)
            found.append(parsed)
    if len(found) > 1:
        raise JsonRepairError("Ambiguous response: multiple JSON payloads.")
    if not found:
        return None
    if on_repair:
        try:
            json.loads(text, object_pairs_hook=_unique_pairs)
            outcome = "direct"
        except (ValueError, TypeError):
            outcome = "repaired"
        on_repair(outcome)
    return found[0]
