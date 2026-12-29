"""Frozen Reflection codebook and source-specific atomic routing."""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from collections import Counter

SCHEMA = "reflection_labelling_codebook.v1"
METHOD = "source_aware.v1"
LEVELS = {"negative", "mixed", "positive"}
SIGNAL_FIELDS = ("label_origin", "signal_kind", "codebook_key", "category_key", "fallback_reason")
KINDS = {"variable_mention", "scenario_observation", "appraisal", "intention", "social"}


def _index(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Invalid or duplicate codebook {field}: {key!r}")
        result[key] = row
    return result


class LabellingCodebook:
    def __init__(self, document):
        if not isinstance(document, dict) or document.get("schema") != SCHEMA:
            raise ValueError(f"Expected {SCHEMA}")
        self.document = document
        encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        self.sha256 = hashlib.sha256(encoded.encode()).hexdigest()
        self.categories = _index(document["categories"], "category_key")
        self.domains = _index(document["profile_domains"], "domain")
        self.surroundings = document["surroundings"]
        rows = [*self.domains.values(), *document["scenario_codes"], *self.surroundings]
        self.keys = _index(rows, "codebook_key")
        for origin, group in (("profile", self.domains.values()), ("scenario", document["scenario_codes"]),
                              ("surroundings", self.surroundings)):
            for entry in group:
                category = self.categories.get(entry["category_key"])
                if category is None or category.get("origin") != origin:
                    raise ValueError(f"Invalid {origin} category for {entry['codebook_key']}")
        for row in self.categories.values():
            if not row["label"] or not row["definition"]:
                raise ValueError(f"Missing category text for {row['category_key']}")
        for row in self.domains.values():
            if row["level_rule"] not in {"yes_no", "yes_no_inverted", "low_moderate_high", "explicit", "nominal", "numeric_bins"}:
                raise ValueError(f"Unknown level rule for {row['domain']}")
            if row["level_rule"] == "numeric_bins":
                bins = row["numeric_bins"]
                if bins["low_max"] >= bins["high_min"]:
                    raise ValueError(f"Overlapping numeric bins for {row['domain']}")
            elif row["level_rule"] != "nominal" and (
                not row["level_map"] or not set(row["level_map"].values()) <= LEVELS
            ):
                raise ValueError(f"Invalid level map for {row['domain']}")
        self.catalogue = {row["codebook_key"]: row.get("neutral_label") or row["label"]
                          for row in [*self.domains.values(), *document["scenario_codes"]]}
        self.paths = [(row, re.compile(re.escape(row["path_pattern"]).replace(r"\[\*\]", r"\[[^\[\]]+\]")))
                      for row in self.surroundings]
        if any(row["level"] not in LEVELS for row in self.surroundings):
            raise ValueError("Invalid surroundings level")

    def route(self, step):
        """Return (atoms, reason). None means the step needs the atomic labeller."""
        evidence = step.evidence
        typed = evidence.typed
        if evidence.normalized_family == "profile":
            row = self.domains.get(typed["profile_domain"])
            if row is None:
                return None, "unmapped_profile_domain"
            raw_value = typed["profile_value"]
            if raw_value is None:
                return None, "unmapped_profile_value"
            value = str(raw_value).strip()
            if not value:
                return None, "unmapped_profile_value"
            if row["level_rule"] == "numeric_bins":
                bins = row["numeric_bins"]
                unit = bins.get("unit")
                unit_suffix = rf"(?:\s*{re.escape(unit)})?" if unit else ""
                match = re.fullmatch(
                    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)" + unit_suffix,
                    value, flags=re.IGNORECASE,
                )
                if not match:
                    return None, "unmapped_profile_value"
                number = Decimal(match[1])
                level = ("negative" if number <= Decimal(str(bins["low_max"])) else
                         "positive" if number >= Decimal(str(bins["high_min"])) else "mixed")
            else:
                level_map = row.get("level_map") or {}
                if value not in level_map:
                    return None, "unmapped_profile_value"
                level = "mixed" if row["level_rule"] == "nominal" else level_map[value]
            label = row["neutral_label"]
            kind = "variable_mention"
            note = f"Profile fact: {row['domain']} = {value}."
        elif evidence.normalized_family == "surroundings":
            value = typed.get("surrounding_value")
            for row, path in self.paths:
                if row["source"] != typed["surrounding_source"] or not path.fullmatch(typed["surrounding_path"]):
                    continue
                attribute = row.get("attribute")
                if attribute and (not isinstance(value, dict) or attribute not in (value.get("attributes") or {})):
                    continue
                break
            else:
                return [], "unmapped_surroundings"
            label, level, kind = row["label"], row["level"], "system_state"
            note = label.capitalize() + "."
        else:
            return None, None
        text = step.rendered_segment_text
        return [dict(text=text, source_start=0, source_end=len(text), local_label=label,
                     semantic_label=level, atomic_note=note, confidence="high", signal_kind=kind,
                     codebook_key=row["codebook_key"], category_key=row["category_key"],
                     label_origin="deterministic")], None

    def routing_record(self, step):
        atoms, reason = self.route(step)
        route = "llm" if atoms is None else "deterministic" if atoms else "evidence_only"
        return {"labelling_route": route, **({"fallback_reason": reason} if reason else {})}

    def progress_detail(self, units):
        routes = Counter(self.routing_record(step)["labelling_route"] for unit in units for step in unit.chain_steps)
        return ", ".join(f"{count} {route}" for route, count in sorted(routes.items()))

    def prompt_context(self, context, step):
        context = {k: v for k, v in context.items() if k not in {
            "answer_unit_id", "decision_context_id", "task_id", "answer_slot_id", "cohort_id"}}
        typed = step.evidence.typed
        domains = typed.get("pathway_variables") or []
        if step.evidence.normalized_family == "profile":
            domains = [typed["profile_domain"]]
        context["preferred_keys"] = [self.domains[d]["codebook_key"] for d in domains if d in self.domains]
        return context

    @property
    def metadata(self):
        return {"labelling_method": METHOD, "codebook_sha256": self.sha256}


def codebook_from_options(options):
    book = options.get("_labelling_codebook")
    if book is not None:
        return book
    document = options.get("labelling_codebook")
    if document is None and options.get("labelling_codebook_path"):
        document = json.loads(Path(options["labelling_codebook_path"]).read_text(encoding="utf-8"))
    return LabellingCodebook(document) if document is not None else None
