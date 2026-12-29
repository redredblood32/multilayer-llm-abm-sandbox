from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    validate_generator_task_limit,
)


BUILDER_STATE_KEY = "contract_builder"
CONTRACT_EDITOR_SCHEMA_VERSION = 2
GENERATOR_CONTRACT_EDITOR_SCHEMA_VERSION = 3

CONTRACT_KIND_AGENT = "agent"
CONTRACT_KIND_GENERATOR = "generator"
CONTRACT_KIND_CLUSTER_CHILDREN_AGENT = "cluster_children_agent"
CONTRACT_KINDS = (
    CONTRACT_KIND_AGENT,
    CONTRACT_KIND_GENERATOR,
    CONTRACT_KIND_CLUSTER_CHILDREN_AGENT,
)

PROMPT_SECTION_ORDER = (
    "Role",
    "Terminology",
    "Capabilities And Limits",
    "Protocol Rules",
    "Output Rules",
    "Schema Example",
)
GENERATOR_PROMPT_SECTION_ORDER = (
    "Behaviour and Domain Context",
    "Role and Operational Scope",
    "Terminology",
    "Capabilities And Limits",
    "Protocol Rules",
    "Output Rules",
    "Schema Example",
)
GENERATOR_TASK_SECTION_ORDER = (
    "Tool Planning Policy",
    "Broadcast Policy",
    "Content Requirements",
)
GENERATOR_TRACKING_SECTION_ORDER = (
    "Trend Tracking",
    "Snapshot Tracking",
)

GENERATOR_BROADCAST_NEVER = "never"
GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY = "identical_all_only"
GENERATOR_BROADCAST_POLICY_OPTIONS = (
    GENERATOR_BROADCAST_NEVER,
    GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
)
GENERATOR_BROADCAST_POLICY_LABELS = {
    GENERATOR_BROADCAST_NEVER: "Never broadcast",
    GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY: (
        "Allow ALL only for identical broadcasts"
    ),
}
GENERATOR_BROADCAST_POLICY_INSTRUCTIONS = {
    GENERATOR_BROADCAST_NEVER: (
        'Never use "ALL"; create receiver-specific tool tasks only.'
    ),
    GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY: (
        'Use "ALL" only when every currently connected receiver should receive '
        "identical content; otherwise create receiver-specific tool tasks."
    ),
}

TEMPLATE_FILE_BY_KIND = {
    CONTRACT_KIND_AGENT: "base_agent_contract_template.md",
    CONTRACT_KIND_GENERATOR: "base_generator_contract_template.md",
    CONTRACT_KIND_CLUSTER_CHILDREN_AGENT: "base_agent_contract_template.md",
}
TEMPLATE_LABEL_BY_KIND = {
    CONTRACT_KIND_AGENT: "Agent",
    CONTRACT_KIND_GENERATOR: "Generator",
    CONTRACT_KIND_CLUSTER_CHILDREN_AGENT: "Cluster Children Agent",
}
PROPAGATION_SCOPE_BY_KIND = {
    CONTRACT_KIND_CLUSTER_CHILDREN_AGENT: "cluster_children",
}
EDITOR_DRAFT_FIELDS = (
    "schema_version",
    "contract_kind",
    "narrative",
    "role_context",
    "profile",
    "task",
)
GENERATOR_EDITOR_DRAFT_FIELDS = (
    "schema_version",
    "contract_kind",
    "narrative",
    "behaviour_domain_context",
    "role_operational_scope",
    "tool_planning_policy",
    "broadcast_policy",
    "max_tool_tasks",
    "content_requirements",
    "tracking",
)
TOP_LEVEL_SECTION_ORDER = ("Prompt", "Profile", "Task")
GENERATOR_TOP_LEVEL_SECTION_ORDER = ("Prompt", "Task")
GENERATOR_TRACKING_TOP_LEVEL_SECTION_ORDER = ("Prompt", "Task", "Tracking")
LEGACY_GENERATOR_TOP_LEVEL_SECTION_ORDER = TOP_LEVEL_SECTION_ORDER

_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "element_contract_templates"
_LEGACY_GENERATOR_TEMPLATE_PATH = (
    _TEMPLATE_DIR / "base_generator_contract_template_legacy_v2.md"
)


def normalize_contract_kind(contract_kind: Any) -> str:
    normalized = str(contract_kind or "").strip().lower()
    if normalized not in CONTRACT_KINDS:
        raise ValueError(f"Unsupported contract kind: {contract_kind!r}")
    return normalized


def _normalize_compare(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def default_generator_tracking() -> dict[str, dict[str, Any]]:
    return {
        "trend": {"enabled": False, "directive": ""},
        "snapshot": {"enabled": False, "directive": ""},
    }


def normalize_generator_tracking(value: Any) -> dict[str, dict[str, Any]]:
    tracking = default_generator_tracking()
    if not isinstance(value, dict):
        return tracking

    for channel in ("trend", "snapshot"):
        channel_value = value.get(channel)
        if not isinstance(channel_value, dict):
            continue
        enabled = channel_value.get("enabled") is True
        tracking[channel] = {
            "enabled": enabled,
            "directive": (
                str(channel_value.get("directive", "") or "").strip()
                if enabled
                else ""
            ),
        }
    return tracking


def _extract_named_sections(text: str, section_names: tuple[str, ...]) -> dict[str, str]:
    extracted: dict[str, str] = {}
    for target_name in section_names:
        follower_names = tuple(name for name in section_names if name != target_name)
        if follower_names:
            follower_pattern = "|".join(re.escape(name) for name in follower_names)
            pattern = (
                rf"(?is)#+\s*{re.escape(target_name)}\s*:?\s*(.*?)\s*"
                rf"(?=#+\s*(?:{follower_pattern})\b|$)"
            )
        else:
            pattern = rf"(?is)#+\s*{re.escape(target_name)}\s*:?\s*(.*?)\s*$"
        match = re.search(pattern, text or "")
        extracted[target_name] = match.group(1).strip() if match else ""
    return extracted


def parse_runtime_contract_sections(payload: Any) -> dict[str, str]:
    if payload is None:
        return {"prompt": "", "profile": "", "task": ""}
    if isinstance(payload, dict):
        return {
            "prompt": str(payload.get("prompt", "")).strip(),
            "profile": str(payload.get("profile", "")).strip(),
            "task": str(payload.get("task", "")).strip(),
        }

    text = str(payload).strip()
    extracted = _extract_named_sections(text, ("Prompt", "Task", "Profile"))
    prompt = extracted["Prompt"] if extracted["Prompt"] else text
    return {
        "prompt": prompt.strip(),
        "profile": extracted["Profile"].strip(),
        "task": extracted["Task"].strip(),
    }


def parse_generator_runtime_contract_sections(payload: Any) -> dict[str, Any]:
    if payload is None:
        return {"prompt": "", "task": ""}
    if isinstance(payload, dict):
        prompt = str(payload.get("prompt", "")).strip()
        legacy_profile = str(payload.get("profile", "")).strip()
        if legacy_profile:
            prompt = (
                "## Behaviour and Domain Context\n"
                f"{legacy_profile}\n\n"
                f"{prompt}"
            ).strip()
        parsed: dict[str, Any] = {
            "prompt": prompt,
            "task": str(payload.get("task", "")).strip(),
        }
        tracking_directives: dict[str, str] = {}
        if isinstance(payload.get("tracking"), dict):
            tracking = normalize_generator_tracking(payload.get("tracking"))
            tracking_directives = {
                channel: str(tracking[channel]["directive"])
                for channel in ("trend", "snapshot")
                if tracking[channel]["enabled"]
                and str(tracking[channel]["directive"]).strip()
            }
        elif isinstance(payload.get("tracking_directives"), dict):
            runtime_directives = payload["tracking_directives"]
            tracking_directives = {
                channel: str(runtime_directives[channel]).strip()
                for channel in ("trend", "snapshot")
                if isinstance(runtime_directives.get(channel), str)
                and str(runtime_directives[channel]).strip()
            }
        if tracking_directives:
            parsed["tracking_directives"] = tracking_directives
        return parsed

    text = str(payload).strip()
    extracted = _extract_named_sections(
        text,
        ("Prompt", "Task", "Profile", "Tracking"),
    )
    prompt = extracted["Prompt"] if extracted["Prompt"] else text
    legacy_profile = extracted["Profile"].strip()
    if legacy_profile:
        prompt = (
            "## Behaviour and Domain Context\n"
            f"{legacy_profile}\n\n"
            f"{prompt}"
        ).strip()
    parsed = {
        "prompt": prompt.strip(),
        "task": extracted["Task"].strip(),
    }
    tracking_sections = _extract_named_sections(
        extracted["Tracking"],
        GENERATOR_TRACKING_SECTION_ORDER,
    )
    tracking_directives = {
        channel: tracking_sections[heading].strip()
        for channel, heading in (
            ("trend", "Trend Tracking"),
            ("snapshot", "Snapshot Tracking"),
        )
        if tracking_sections[heading].strip()
    }
    if tracking_directives:
        parsed["tracking_directives"] = tracking_directives
    return parsed


def _parse_top_level_sections(
    contract_text: Any,
    expected_order: tuple[str, ...],
) -> dict[str, str] | None:
    if not isinstance(contract_text, str):
        return None

    text = str(contract_text).strip()
    if not text:
        return None

    matches = list(re.finditer(r"(?m)^#(?!#)\s*(.+?)\s*$", text))
    headings = [match.group(1).strip() for match in matches]
    if headings != list(expected_order):
        return None

    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        section_name = headings[idx]
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[section_name] = text[start:end].strip()

    return {name.lower(): sections[name] for name in expected_order}


def parse_canonical_contract_sections(
    contract_text: Any,
    *,
    contract_kind: str = CONTRACT_KIND_AGENT,
    allow_legacy_generator: bool = False,
) -> dict[str, str] | None:
    normalized_kind = normalize_contract_kind(contract_kind)
    if normalized_kind == CONTRACT_KIND_GENERATOR:
        sections = _parse_top_level_sections(
            contract_text,
            GENERATOR_TRACKING_TOP_LEVEL_SECTION_ORDER,
        )
        if sections is not None:
            return sections
        sections = _parse_top_level_sections(
            contract_text,
            GENERATOR_TOP_LEVEL_SECTION_ORDER,
        )
        if sections is not None:
            return sections
        if allow_legacy_generator:
            return _parse_top_level_sections(
                contract_text,
                LEGACY_GENERATOR_TOP_LEVEL_SECTION_ORDER,
            )
        return None
    return _parse_top_level_sections(contract_text, TOP_LEVEL_SECTION_ORDER)


def extract_prompt_subsections(prompt_text: str) -> dict[str, str]:
    return _extract_named_sections(prompt_text, PROMPT_SECTION_ORDER)


def extract_generator_prompt_subsections(prompt_text: str) -> dict[str, str]:
    return _extract_named_sections(prompt_text, GENERATOR_PROMPT_SECTION_ORDER)


def extract_generator_task_subsections(task_text: str) -> dict[str, str]:
    return _extract_named_sections(task_text, GENERATOR_TASK_SECTION_ORDER)


def extract_generator_tracking_subsections(
    tracking_text: str,
) -> dict[str, str]:
    return _extract_named_sections(
        tracking_text,
        GENERATOR_TRACKING_SECTION_ORDER,
    )


def load_template_bundle(contract_kind: str) -> dict[str, Any]:
    normalized_kind = normalize_contract_kind(contract_kind)
    template_path = _TEMPLATE_DIR / TEMPLATE_FILE_BY_KIND[normalized_kind]
    contract_text = template_path.read_text(encoding="utf-8")
    sections = (
        parse_generator_runtime_contract_sections(contract_text)
        if normalized_kind == CONTRACT_KIND_GENERATOR
        else parse_runtime_contract_sections(contract_text)
    )
    bundle = {
        "contract_kind": normalized_kind,
        "template_path": template_path,
        "contract_text": contract_text,
        "prompt": sections["prompt"],
        "task": sections["task"],
        "prompt_sections": (
            extract_generator_prompt_subsections(sections["prompt"])
            if normalized_kind == CONTRACT_KIND_GENERATOR
            else extract_prompt_subsections(sections["prompt"])
        ),
        "label": TEMPLATE_LABEL_BY_KIND[normalized_kind],
        "propagation_scope": PROPAGATION_SCOPE_BY_KIND.get(normalized_kind),
    }
    if normalized_kind != CONTRACT_KIND_GENERATOR:
        bundle["profile"] = sections["profile"]
    return bundle


def build_prompt_from_template(contract_kind: str, role_context: str) -> str:
    template_prompt = load_template_bundle(contract_kind)["prompt"]
    if normalize_contract_kind(contract_kind) == CONTRACT_KIND_GENERATOR:
        return (
            template_prompt.replace("[BEHAVIOUR_DOMAIN_CONTEXT]", "")
            .replace(
                "[ROLE_OPERATIONAL_SCOPE]",
                str(role_context or "").strip(),
            )
            .strip()
        )
    return template_prompt.replace("[ROLE_CONTEXT]", str(role_context or "").strip()).strip()


def build_generator_prompt_from_template(
    behaviour_domain_context: str,
    role_operational_scope: str,
) -> str:
    template_prompt = load_template_bundle(CONTRACT_KIND_GENERATOR)["prompt"]
    return (
        template_prompt.replace(
            "[BEHAVIOUR_DOMAIN_CONTEXT]",
            str(behaviour_domain_context or "").strip(),
        )
        .replace(
            "[ROLE_OPERATIONAL_SCOPE]",
            str(role_operational_scope or "").strip(),
        )
        .strip()
    )


def default_editor_draft(
    contract_kind: str,
    *,
    narrative: str = "",
    import_profile: str = "",
) -> dict[str, Any]:
    normalized_kind = normalize_contract_kind(contract_kind)
    if normalized_kind == CONTRACT_KIND_GENERATOR:
        return {
            "schema_version": GENERATOR_CONTRACT_EDITOR_SCHEMA_VERSION,
            "contract_kind": normalized_kind,
            "narrative": str(narrative or ""),
            "behaviour_domain_context": str(import_profile or ""),
            "role_operational_scope": "",
            "tool_planning_policy": "",
            "broadcast_policy": GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
            "max_tool_tasks": DEFAULT_GENERATOR_MAX_TOOL_TASKS,
            "content_requirements": "",
            "tracking": default_generator_tracking(),
        }
    return {
        "schema_version": CONTRACT_EDITOR_SCHEMA_VERSION,
        "contract_kind": normalized_kind,
        "narrative": str(narrative or ""),
        "role_context": "",
        "profile": str(import_profile or ""),
        "task": "",
    }


def normalize_editor_draft(
    draft: Any,
    *,
    contract_kind: str,
    narrative: str | None = None,
    import_profile: str | None = None,
) -> dict[str, Any]:
    normalized_kind = normalize_contract_kind(contract_kind)
    normalized = default_editor_draft(normalized_kind)
    if normalized_kind == CONTRACT_KIND_GENERATOR:
        if isinstance(draft, dict):
            legacy_to_current = {
                "behaviour_domain_context": "profile",
                "role_operational_scope": "role_context",
                "tool_planning_policy": "task",
            }
            normalized["narrative"] = str(draft.get("narrative", "") or "")
            for field_name, legacy_name in legacy_to_current.items():
                value = draft.get(field_name)
                if value is None:
                    value = draft.get(legacy_name, "")
                normalized[field_name] = str(value or "")
            broadcast_policy = str(
                draft.get(
                    "broadcast_policy",
                    GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
                )
                or ""
            ).strip()
            if broadcast_policy in GENERATOR_BROADCAST_POLICY_OPTIONS:
                normalized["broadcast_policy"] = broadcast_policy
            normalized["max_tool_tasks"] = validate_generator_task_limit(
                draft.get("max_tool_tasks", DEFAULT_GENERATOR_MAX_TOOL_TASKS),
                generator_id=str(draft.get("id", "") or ""),
            )
            normalized["content_requirements"] = str(
                draft.get("content_requirements", "") or ""
            )
            normalized["tracking"] = normalize_generator_tracking(
                draft.get("tracking")
            )

        if narrative is not None:
            normalized["narrative"] = str(narrative or "")
        if import_profile and not normalized["behaviour_domain_context"]:
            normalized["behaviour_domain_context"] = str(import_profile)
        return normalized

    if isinstance(draft, dict):
        for field_name in ("narrative", "role_context", "profile", "task"):
            normalized[field_name] = str(draft.get(field_name, normalized[field_name]) or "")

    if narrative is not None:
        normalized["narrative"] = str(narrative or "")
    if import_profile and not normalized["profile"]:
        normalized["profile"] = str(import_profile)
    return normalized


def drafts_equal(left: Any, right: Any) -> bool:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    try:
        left_kind = normalize_contract_kind(left.get("contract_kind"))
        right_kind = normalize_contract_kind(right.get("contract_kind"))
    except ValueError:
        return False
    return normalize_editor_draft(left, contract_kind=left_kind) == normalize_editor_draft(
        right,
        contract_kind=right_kind,
    )


def compile_contract_markdown(contract_kind: str, draft: dict[str, Any]) -> str:
    normalized_kind = normalize_contract_kind(contract_kind)
    normalized = normalize_editor_draft(draft, contract_kind=normalized_kind)
    if normalized_kind == CONTRACT_KIND_GENERATOR:
        prompt = build_generator_prompt_from_template(
            normalized["behaviour_domain_context"],
            normalized["role_operational_scope"],
        )
        broadcast_instruction = GENERATOR_BROADCAST_POLICY_INSTRUCTIONS[
            normalized["broadcast_policy"]
        ]
        task = (
            "## Tool Planning Policy\n"
            f"{normalized['tool_planning_policy'].strip()}\n\n"
            "### Broadcast Policy\n"
            f"{broadcast_instruction}\n\n"
            "### Content Requirements\n"
            f"{normalized['content_requirements'].strip()}"
        ).strip()
        compiled = (
            "# Prompt\n"
            f"{prompt}\n\n"
            "# Task\n"
            f"{task}"
        ).strip()
        tracking = normalized["tracking"]
        tracking_sections: list[str] = []
        if tracking["trend"]["enabled"]:
            tracking_sections.append(
                "## Trend Tracking\n"
                f"{tracking['trend']['directive'].strip()}"
            )
        if tracking["snapshot"]["enabled"]:
            tracking_sections.append(
                "## Snapshot Tracking\n"
                f"{tracking['snapshot']['directive'].strip()}"
            )
        if tracking_sections:
            compiled = (
                f"{compiled}\n\n"
                "# Tracking\n"
                + "\n\n".join(tracking_sections)
            )
        return compiled.strip()

    prompt = build_prompt_from_template(contract_kind, normalized["role_context"])
    return (
        "# Prompt\n"
        f"{prompt}\n\n"
        "# Profile\n"
        f"{normalized['profile'].strip()}\n\n"
        "# Task\n"
        f"{normalized['task'].strip()}"
    ).strip()


def build_contract_markdown(
    contract_kind: str,
    role_context: str,
    profile: str,
    task: str,
) -> str:
    normalized_kind = normalize_contract_kind(contract_kind)
    if normalized_kind == CONTRACT_KIND_GENERATOR:
        return compile_contract_markdown(
            normalized_kind,
            {
                "schema_version": GENERATOR_CONTRACT_EDITOR_SCHEMA_VERSION,
                "contract_kind": normalized_kind,
                "narrative": "",
                "behaviour_domain_context": str(profile or ""),
                "role_operational_scope": str(role_context or ""),
                "tool_planning_policy": str(task or ""),
                "broadcast_policy": GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
                "content_requirements": str(task or ""),
            },
        )
    return compile_contract_markdown(
        normalized_kind,
        {
            "schema_version": CONTRACT_EDITOR_SCHEMA_VERSION,
            "contract_kind": normalized_kind,
            "narrative": "",
            "role_context": str(role_context or ""),
            "profile": str(profile or ""),
            "task": str(task or ""),
        },
    )


def build_compiled_prompt_sections(
    contract_kind: str,
    role_context: str,
) -> dict[str, str]:
    compiled_prompt = build_prompt_from_template(contract_kind, role_context)
    if normalize_contract_kind(contract_kind) == CONTRACT_KIND_GENERATOR:
        return extract_generator_prompt_subsections(compiled_prompt)
    return extract_prompt_subsections(compiled_prompt)


def extract_role_context(prompt_text: str) -> str:
    return extract_prompt_subsections(prompt_text).get("Role", "").strip()


def _compile_legacy_generator_markdown(
    role_context: str,
    profile: str,
    task: str,
) -> str:
    template_text = _LEGACY_GENERATOR_TEMPLATE_PATH.read_text(encoding="utf-8")
    template_sections = parse_runtime_contract_sections(template_text)
    prompt = template_sections["prompt"].replace(
        "[ROLE_CONTEXT]",
        str(role_context or "").strip(),
    ).strip()
    return (
        "# Prompt\n"
        f"{prompt}\n\n"
        "# Profile\n"
        f"{str(profile or '').strip()}\n\n"
        "# Task\n"
        f"{str(task or '').strip()}"
    ).strip()


def _generator_draft_from_current_sections(
    sections: dict[str, str],
    *,
    narrative: str = "",
) -> dict[str, Any]:
    prompt_sections = extract_generator_prompt_subsections(sections["prompt"])
    task_sections = extract_generator_task_subsections(sections["task"])
    broadcast_instruction = task_sections["Broadcast Policy"].strip()
    broadcast_policy = next(
        (
            key
            for key, instruction in GENERATOR_BROADCAST_POLICY_INSTRUCTIONS.items()
            if _normalize_compare(instruction)
            == _normalize_compare(broadcast_instruction)
        ),
        "",
    )
    tracking_sections = extract_generator_tracking_subsections(
        sections.get("tracking", "")
    )
    trend_directive = tracking_sections["Trend Tracking"].strip()
    snapshot_directive = tracking_sections["Snapshot Tracking"].strip()
    return normalize_editor_draft(
        {
            "narrative": narrative,
            "behaviour_domain_context": prompt_sections[
                "Behaviour and Domain Context"
            ],
            "role_operational_scope": prompt_sections[
                "Role and Operational Scope"
            ],
            "tool_planning_policy": task_sections["Tool Planning Policy"],
            "broadcast_policy": broadcast_policy,
            "content_requirements": task_sections["Content Requirements"],
            "tracking": {
                "trend": {
                    "enabled": bool(trend_directive),
                    "directive": trend_directive,
                },
                "snapshot": {
                    "enabled": bool(snapshot_directive),
                    "directive": snapshot_directive,
                },
            },
        },
        contract_kind=CONTRACT_KIND_GENERATOR,
        narrative=narrative,
    )


def _generator_draft_from_legacy_sections(
    sections: dict[str, str],
    *,
    narrative: str = "",
) -> dict[str, Any]:
    return normalize_editor_draft(
        {
            "narrative": narrative,
            "profile": sections.get("profile", ""),
            "role_context": extract_role_context(sections["prompt"]),
            "task": sections["task"],
            "broadcast_policy": GENERATOR_BROADCAST_IDENTICAL_ALL_ONLY,
            "content_requirements": "",
        },
        contract_kind=CONTRACT_KIND_GENERATOR,
        narrative=narrative,
    )


def _is_current_generator_contract(contract_text: Any) -> bool:
    sections = parse_canonical_contract_sections(
        contract_text,
        contract_kind=CONTRACT_KIND_GENERATOR,
    )
    if sections is None:
        return False
    draft = _generator_draft_from_current_sections(sections)
    return _normalize_compare(
        compile_contract_markdown(CONTRACT_KIND_GENERATOR, draft)
    ) == _normalize_compare(contract_text)


def _is_legacy_generator_contract(contract_text: Any) -> bool:
    sections = _parse_top_level_sections(
        contract_text,
        LEGACY_GENERATOR_TOP_LEVEL_SECTION_ORDER,
    )
    if sections is None:
        return False
    role_context = extract_role_context(sections["prompt"])
    if not role_context:
        return False
    compiled = _compile_legacy_generator_markdown(
        role_context,
        sections.get("profile", ""),
        sections["task"],
    )
    return _normalize_compare(compiled) == _normalize_compare(contract_text)


def detect_unsupported_contract(contract_kind: str, contract_text: Any) -> str | None:
    normalized_kind = normalize_contract_kind(contract_kind)
    if normalized_kind == CONTRACT_KIND_GENERATOR:
        if _is_current_generator_contract(contract_text):
            return None
        if _is_legacy_generator_contract(contract_text):
            return None
        return (
            "Only canonical # Prompt / # Task Generator contracts, optionally "
            "followed by # Tracking, or canonical legacy # Prompt / # Profile / "
            "# Task Generator contracts are supported."
        )

    canonical_sections = parse_canonical_contract_sections(
        contract_text,
        contract_kind=normalized_kind,
    )
    if canonical_sections is None:
        return "Only canonical # Prompt / # Profile / # Task contracts are supported."

    role_context = extract_role_context(canonical_sections["prompt"])
    if not role_context:
        return "The canonical Role section could not be recovered."

    candidate_draft = normalize_editor_draft(
        {
            "role_context": role_context,
            "profile": canonical_sections["profile"],
            "task": canonical_sections["task"],
        },
        contract_kind=normalized_kind,
    )
    compiled_markdown = compile_contract_markdown(normalized_kind, candidate_draft)
    if _normalize_compare(compiled_markdown) != _normalize_compare(contract_text):
        return "The saved contract does not match the canonical builder template."
    return None


def is_canonical_contract(contract_kind: str, contract_text: Any) -> bool:
    return detect_unsupported_contract(contract_kind, contract_text) is None


def load_canonical_editor_state(
    contract_kind: str,
    contract_text: Any,
    *,
    narrative: str = "",
    import_profile: str = "",
    stored_draft: Any = None,
) -> dict[str, Any]:
    normalized_kind = normalize_contract_kind(contract_kind)
    propagation_scope = PROPAGATION_SCOPE_BY_KIND.get(normalized_kind)
    normalized_stored = None
    stored_is_legacy_generator = False

    if isinstance(stored_draft, dict):
        try:
            stored_kind = normalize_contract_kind(stored_draft.get("contract_kind"))
        except ValueError:
            stored_kind = ""
        if stored_kind == normalized_kind:
            stored_is_legacy_generator = (
                normalized_kind == CONTRACT_KIND_GENERATOR
                and int(stored_draft.get("schema_version", 0) or 0)
                < GENERATOR_CONTRACT_EDITOR_SCHEMA_VERSION
            )
            normalized_stored = normalize_editor_draft(
                stored_draft,
                contract_kind=normalized_kind,
                narrative=narrative,
                import_profile=import_profile,
            )
        if (
            normalized_stored is not None
            and isinstance(contract_text, str)
            and str(contract_text).strip()
        ):
            if stored_is_legacy_generator:
                legacy_compiled = _compile_legacy_generator_markdown(
                    str(stored_draft.get("role_context", "") or ""),
                    str(stored_draft.get("profile", "") or ""),
                    str(stored_draft.get("task", "") or ""),
                )
                if _normalize_compare(legacy_compiled) == _normalize_compare(
                    contract_text
                ):
                    return {
                        "status": "migrated",
                        "draft": normalized_stored,
                        "schema_version": GENERATOR_CONTRACT_EDITOR_SCHEMA_VERSION,
                        "contract_kind": normalized_kind,
                        "unsupported_reason": None,
                        "propagation_scope": propagation_scope,
                        "compiled_markdown": compile_contract_markdown(
                            normalized_kind,
                            normalized_stored,
                        ),
                    }
            compiled_from_stored = compile_contract_markdown(normalized_kind, normalized_stored)
            if _normalize_compare(compiled_from_stored) == _normalize_compare(contract_text):
                return {
                    "status": "loaded",
                    "draft": normalized_stored,
                    "schema_version": normalized_stored["schema_version"],
                    "contract_kind": normalized_kind,
                    "unsupported_reason": None,
                    "propagation_scope": propagation_scope,
                    "compiled_markdown": compiled_from_stored,
                }

    if normalized_stored is not None and (not isinstance(contract_text, str) or not str(contract_text).strip()):
        compiled_from_stored = compile_contract_markdown(normalized_kind, normalized_stored)
        return {
            "status": "loaded",
            "draft": normalized_stored,
            "schema_version": normalized_stored["schema_version"],
            "contract_kind": normalized_kind,
            "unsupported_reason": None,
            "propagation_scope": propagation_scope,
            "compiled_markdown": compiled_from_stored,
        }

    if not isinstance(contract_text, str) or not str(contract_text).strip():
        draft = default_editor_draft(
            normalized_kind,
            narrative=narrative,
            import_profile=import_profile,
        )
        return {
            "status": "empty",
            "draft": draft,
            "schema_version": draft["schema_version"],
            "contract_kind": normalized_kind,
            "unsupported_reason": None,
            "propagation_scope": propagation_scope,
            "compiled_markdown": compile_contract_markdown(normalized_kind, draft),
        }

    unsupported_reason = detect_unsupported_contract(normalized_kind, contract_text)
    if unsupported_reason is not None:
        replacement_draft = default_editor_draft(
            normalized_kind,
            narrative=narrative,
            import_profile=import_profile,
        )
        return {
            "status": "unsupported",
            "draft": replacement_draft,
            "schema_version": replacement_draft["schema_version"],
            "contract_kind": normalized_kind,
            "unsupported_reason": unsupported_reason,
            "propagation_scope": propagation_scope,
            "compiled_markdown": compile_contract_markdown(normalized_kind, replacement_draft),
        }

    if normalized_kind == CONTRACT_KIND_GENERATOR:
        canonical_sections = parse_canonical_contract_sections(
            contract_text,
            contract_kind=normalized_kind,
        )
        if canonical_sections is not None:
            draft = _generator_draft_from_current_sections(
                canonical_sections,
                narrative=narrative,
            )
            return {
                "status": "loaded",
                "draft": draft,
                "schema_version": draft["schema_version"],
                "contract_kind": normalized_kind,
                "unsupported_reason": None,
                "propagation_scope": propagation_scope,
                "compiled_markdown": compile_contract_markdown(
                    normalized_kind,
                    draft,
                ),
            }

        legacy_sections = _parse_top_level_sections(
            contract_text,
            LEGACY_GENERATOR_TOP_LEVEL_SECTION_ORDER,
        )
        assert legacy_sections is not None
        draft = _generator_draft_from_legacy_sections(
            legacy_sections,
            narrative=narrative,
        )
        return {
            "status": "migrated",
            "draft": draft,
            "schema_version": draft["schema_version"],
            "contract_kind": normalized_kind,
            "unsupported_reason": None,
            "propagation_scope": propagation_scope,
            "compiled_markdown": compile_contract_markdown(
                normalized_kind,
                draft,
            ),
        }

    canonical_sections = parse_canonical_contract_sections(
        contract_text,
        contract_kind=normalized_kind,
    )
    assert canonical_sections is not None
    role_context = extract_role_context(canonical_sections["prompt"])
    draft = normalize_editor_draft(
        {
            "role_context": role_context,
            "profile": canonical_sections["profile"],
            "task": canonical_sections["task"],
        },
        contract_kind=normalized_kind,
        narrative=narrative,
    )
    return {
        "status": "loaded",
        "draft": draft,
        "schema_version": draft["schema_version"],
        "contract_kind": normalized_kind,
        "unsupported_reason": None,
        "propagation_scope": propagation_scope,
        "compiled_markdown": compile_contract_markdown(normalized_kind, draft),
    }


def child_agent_draft_from_cluster_draft(
    cluster_draft: Any,
    *,
    narrative: str = "",
) -> dict[str, Any]:
    normalized_cluster = normalize_editor_draft(
        cluster_draft,
        contract_kind=CONTRACT_KIND_CLUSTER_CHILDREN_AGENT,
        narrative=narrative,
    )
    return normalize_editor_draft(
        normalized_cluster,
        contract_kind=CONTRACT_KIND_AGENT,
        narrative=narrative,
    )
