"""Offline reservation test helper. The test supplies a fake transport."""
import copy
import time
import requests

from pre_simulation.pathway_builder.survey.harness import evidence, policy, prompts
from pre_simulation.pathway_builder.survey.harness.contracts import answer_schema, validate_answer
from pre_simulation.pathway_builder.survey.json_io import parse_json, prompt_only_kwargs
from pre_simulation.pathway_builder.llm.llm_router_memory_pathway import MemoryPathwayOpenRouterProvider, _extract_chat_response_package
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json, json_fingerprint

VARIANTS = ("pre_upgrade_short", "current_short", "current_full", "revised_full")
MAX_CALLS = 48


def case(name, question, source, selected, paths, *, ledger=(), status="answered", options=()):
    owner = {"project_id": "evaluation", "sim_id": "fixed_cases", "agent_id": str(source["agent_id"]),
             "source_fingerprint": source["fingerprint"]}
    projections = {kind: evidence.project(owner, source, selected, paths, {}, enriched=kind == "full")
                   for kind in ("short", "full")}
    payloads, catalogues = {}, {}
    for kind, package in projections.items():
        payload = {"agent_id": owner["agent_id"], "survey_instructions": "Answer the survey as the assigned synthetic respondent."}
        if ledger:
            payload["answer_ledger"] = copy.deepcopy(list(ledger))
        if package["profile_facts"]:
            payload["profile_facts"] = package["profile_facts"]
        if package["pathways"]:
            payload["pathways"] = package["pathways"]
        payload["current_question"] = question
        payloads[kind] = payload
        catalogues[kind] = {**package["catalogue"], **{row["id"]: {"family": "L"} for row in ledger}}
    return {"name": name, "question": question, "payloads": payloads, "catalogues": catalogues,
            "expected_status": status, "acceptable_option_ids": list(options)}


def slots(manifest):
    return [(f"{repeat + 1:02d}-{index + 1:02d}-{variant}", sample, variant, repeat)
            for repeat in range(2) for index, sample in enumerate(manifest["cases"]) for variant in VARIANTS]


def run_slot(directory, manifest, config, slot):
    name, sample, variant, repeat = slot
    result_path = directory / (name + ".json")
    claim_path = directory / (name + ".claimed")
    # Reserve before touching the network. An interrupted or failed slot is
    # never repeated, including on another process or a resumed tool invocation.
    try:
        with claim_path.open("x") as handle:
            handle.write(manifest["fingerprint"])
    except FileExistsError:
        return name, "already_reserved"
    started = time.monotonic()
    kind = "full" if variant.endswith("full") else "short"
    system_version = "pre_upgrade" if variant.startswith("pre_upgrade") else "revised" if variant.startswith("revised") else "current"
    system = manifest["systems"][system_version][sample["question"]["question_type"]]
    payload = sample["payloads"][kind]
    catalogue = sample["catalogues"][kind]
    descriptor = manifest["descriptor"]
    result = {"slot": name, "case": sample["name"], "variant": variant, "repeat": repeat + 1,
              "payload_fingerprint": json_fingerprint(payload), "system_sha256": policy.text_hash(system),
              "fact_count": len(payload.get("profile_facts", [])), "pathway_count": len(payload.get("pathways", []))}
    try:
        if descriptor["provider"] != "openrouter":
            raise ValueError("This fixed comparison requires the configured OpenRouter provider")
        provider = MemoryPathwayOpenRouterProvider(descriptor["model"], config, request_timeout=descriptor.get("timeout", 120))
        text = prompts.prompt(payload, answer_schema(sample["question"], catalogue))
        body, timeout = provider._payload(text, system_message=system, request_kwargs=prompt_only_kwargs(descriptor.get("request_kwargs", {})))
        # Exactly one HTTP request; no SDK, transport, content or redirect retries.
        response = requests.post(provider.url, headers=provider._headers(), json=body, timeout=timeout, allow_redirects=False)
        result["http_status"] = response.status_code
        response.raise_for_status()
        envelope = response.json()
        package = _extract_chat_response_package(envelope)
        result["finish_reason"] = package.get("finish_reason")
        result["usage"] = envelope.get("usage", {})
        result["raw_output"] = package.get("content", "")
        if package.get("finish_reason") in {"length", "max_tokens"}:
            raise ValueError("Provider output was truncated")
        answer = validate_answer(parse_json(result["raw_output"], label="comparison"), sample["question"], catalogue)
        result["answer"] = answer
        result["contract_valid"] = True
        result["expected_status_match"] = answer["answer_status"] == sample["expected_status"]
        result["acceptable_option_match"] = (not sample["acceptable_option_ids"] or
                                              set(answer["selected_option_ids"]) <= set(sample["acceptable_option_ids"]) and bool(answer["selected_option_ids"]))
    except Exception as exc:
        # Avoid exception strings that might contain transport headers or tokens.
        result["error_type"] = type(exc).__name__
        result.setdefault("contract_valid", False)
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    atomic_write_json(result_path, result)
    return name, result.get("answer", {}).get("answer_status", result.get("error_type"))
