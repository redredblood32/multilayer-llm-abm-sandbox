"""One local correction of a parsed model response after contract validation fails."""
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata


THRESHOLD = .90
MARGIN = .05
POLICY_VERSION = "reflection_response_repair.v1"
ATOM_FIELDS = ("crop_text", "occurrence", "local_label", "semantic_label", "atomic_note",
               "confidence", "text", "source_start", "source_end")
PUNCT = str.maketrans({**dict.fromkeys("‘’ʼ", "'"), **dict.fromkeys("“”", '"'),
                       **dict.fromkeys("‐‑‒–—", "-")})
# Include combining marks in each word's original source offsets.
WORDS = re.compile(r"(?:\w|[\u0300-\u036f])+", re.UNICODE)
NEGATIONS = {"no", "not", "never", "none", "without", "cannot", "neither", "nor", "t", "non"}


def fold(s):
    return " ".join(unicodedata.normalize("NFC", s).translate(PUNCT).casefold().split())


def score(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def winner(candidates):
    ranked = sorted(candidates, key=lambda row: -row[0])
    if not ranked or ranked[0][0] < THRESHOLD:
        return None
    second = ranked[1][0] if len(ranked) > 1 else 0
    if round(ranked[0][0] - second, 9) < MARGIN:
        return None
    return (*ranked[0], second)


def _key_matches(obj, allowed):
    proposed = {}
    for key in sorted(obj.keys() - set(allowed)):
        match = winner((score(fold(key), fold(name)), name) for name in allowed)
        if match and match[1] not in obj:
            proposed.setdefault(match[1], []).append((key, match))
    return {name: sources[0] for name, sources in proposed.items() if len(sources) == 1}


def batch_item_identity(obj):
    """Find the owning item before applying one full item validation and repair."""
    if "item_id" in obj:
        return str(obj["item_id"] or "").strip()
    match = _key_matches(obj, ("atoms", "item_id")).get("item_id")
    return obj.get(match[0]) if match and isinstance(obj.get(match[0]), str) else ""


def repair_keys(obj, allowed, path, edits):
    if not isinstance(obj, dict):
        return
    for name, (key, (best, _, second)) in _key_matches(obj, allowed).items():
        obj[name] = obj.pop(key)
        edits.append(dict(path=f"{path}/{key}", original=key, replacement=name,
                          score=best, runner_up=second, rule="field_name"))


def minor_typo(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or a in NEGATIONS or b in NEGATIONS or not (a.isalpha() and b.isalpha()):
        return False
    # One insertion, deletion, substitution, or adjacent transposition.
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    if len(a) < len(b):
        return a[i:] == b[i+1:]
    return a[i+1:] == b[i+1:] or (a[i:i+2] == b[i:i+2][::-1] and a[i+2:] == b[i+2:])


def repair_quote(atom, source, path, edits):
    quote = atom.get("crop_text")
    if not isinstance(quote, str) or not quote.strip() or (quote == quote.strip() and quote in source):
        return
    query = fold(quote)
    words = list(WORDS.finditer(query))
    if not words:
        return
    spans = list(WORDS.finditer(source))
    lead, tail = query[:words[0].start()], query[words[-1].end():]
    tokens = [w.group() for w in words]
    punctuation = WORDS.sub("#", query)
    candidates = []
    for i in range(len(spans) - len(words) + 1):
        start = spans[i].start() - len(lead)
        end = spans[i+len(words)-1].end() + len(tail)
        if start < 0 or end > len(source):
            continue
        literal = source[start:end]
        normalized = fold(literal)
        if WORDS.sub("#", normalized) != punctuation:
            continue
        other = WORDS.findall(normalized)
        if other != tokens and (sorted(other) == sorted(tokens) or
                                not all(minor_typo(a, b) for a, b in zip(tokens, other))):
            continue
        candidates.append((score(query, normalized), (start, end)))
    exact = [row for row in candidates if row[0] == 1]
    match = winner(exact or candidates)
    if match:
        best, (start, end), second = match
        literal = source[start:end]
        atom["crop_text"] = literal
        edits.append(dict(path=path+"/crop_text", rule="source_quote", original=quote,
                          replacement=literal, source_start=start, source_end=end,
                          score=best, runner_up=second))


@dataclass
class RepairOutcome:
    value: object
    error: Exception | None
    diagnostics: dict


def repair_after_validation_failure(parsed, *, policy, context, initial_error, validate):
    candidate = deepcopy(parsed)
    edits = []
    if policy in {"atomic", "item"}:
        fields = ("atoms", "item_id") if policy == "item" else ("atoms",)
        repair_keys(candidate, fields, "", edits)
        atoms = candidate.get("atoms")
        for i, atom in enumerate(atoms if isinstance(atoms, list) else ()):
            if isinstance(atom, dict):
                path = f"/atoms/{i}"
                repair_keys(atom, ATOM_FIELDS, path, edits)
                repair_quote(atom, context, path, edits)
    elif policy == "batch":
        repair_keys(candidate, ("results",), "", edits)
    elif policy == "grouping":
        repair_keys(candidate, ("groups",), "", edits)
        table = candidate.get("groups")
        repair_keys(table, ("fields", "rows"), "/groups", edits)
        headers = table.get("fields") if isinstance(table, dict) else None
        if isinstance(headers, list) and len(headers) == len(context):
            for i, (field, expected) in enumerate(zip(headers, context)):
                if not isinstance(field, str) or field in context or expected in headers:
                    continue
                match = winner((score(fold(field), fold(name)), name) for name in context)
                if match and match[1] == expected:
                    headers[i] = expected
                    edits.append(dict(path=f"/groups/fields/{i}", original=field, replacement=expected,
                                      rule="field_name", score=match[0], runner_up=match[2]))
    else:
        raise ValueError("Unknown Reflection repair policy")
    if not edits:
        return RepairOutcome(None, initial_error, {})
    diagnostics = dict(policy=policy, version=POLICY_VERSION, corrections=edits,
                       initial_error=str(initial_error), accepted=False)
    try:
        value = validate(candidate)
    except type(initial_error) as error:
        diagnostics["final_error"] = str(error)
        return RepairOutcome(None, error, diagnostics)
    diagnostics["accepted"] = True
    return RepairOutcome(value, None, diagnostics)
