"""Read-only projection of legacy conversations and native survey answer units."""
import copy
import json

from .harness import CHECKPOINT_VERSION
from .harness.profile_only import PROFILE_ONLY, TYPE_LABELS
from .storage_v2 import CHECKPOINT_V2


def cursor(record):
    return record.get("next_question_index", 0) if record.get("schema_version") in {CHECKPOINT_VERSION, CHECKPOINT_V2} else (record.get("conversation", {}).get("active_plan") or {}).get("current_task_index", 0)


def graph_profile(source, record):
    """JSON object key sorting must not change the meaning of native V aliases."""
    if record.get("schema_version") in {CHECKPOINT_VERSION, CHECKPOINT_V2}:
        return {name: source["profile"].get(name) for name in source["variable_names"]}
    return source["profile"]


def interactions(record):
    if record.get("schema_version") != CHECKPOINT_VERSION:
        return copy.deepcopy(record.get("conversation", {}).get("interaction_nodes", []))
    result = []
    for unit in record["answers"]:
        answer, catalogue = unit["answer"], unit["catalogue"]
        used = answer["evidence_chain"]
        pids = [int(i[1:]) for i in used if catalogue[i]["family"] == "P"]
        result.append({"interaction_id": f"q{unit['question_index'] + 1}", "question_text": unit["question"]["question"],
            "survey_answer": {k: answer[k] for k in ("question_id", "answer_status", "selected_option_ids", "answer_text")},
            "response_text": answer["response"], "conclusion": answer["response"],
            "evidence_chain": list(used), "reasoning_steps": copy.deepcopy(answer["reasoning_steps"]),
            "activated_pathway_ids": pids, "pathway_chain": pids,
            "selected_profile_facts": [copy.deepcopy(v["source"]) for v in catalogue.values() if v["family"] == "V"],
            "used_profile_fact_ids": [i for i in used if catalogue[i]["family"] == "V"],
            "candidate_pathways": [copy.deepcopy(v["source"]) for v in catalogue.values() if v["family"] == "P"],
            "retrieval_diagnostics": copy.deepcopy(unit["retrieval_diagnostics"]),
            "evidence_catalogue": copy.deepcopy(catalogue),
            "ledger_sources": {i: copy.deepcopy(catalogue[i]["source"]) for i in used if catalogue[i]["family"] == "L"}})
    return result


def graph_interactions(record, question_id):
    if record.get("schema_version") == CHECKPOINT_VERSION:
        record = {**record, "answers": [u for u in record["answers"] if u["question"]["question_id"] == question_id]}
    selected = [item for item in interactions(record) if item["survey_answer"]["question_id"] == question_id]
    stubs = []
    for item in selected:
        for alias, source in item.get("ledger_sources", {}).items():
            visible = source["visible"]
            stubs.append({"interaction_id": alias, "question_text": visible.get("question", source["question_id"]),
                          "response_text": display_answer(visible.get("answer", visible.get("summary", visible.get("excerpt", "")))),
                          "evidence_chain": [], "context_interactions": []})
    return stubs + selected


def display_answer(value):
    if isinstance(value, list):
        return " and ".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def table_rows(rows):
    rows = list(rows)
    show_types = any(row.get("respondent_type") == PROFILE_ONLY for row in rows)
    result = []
    for row in rows:
        identity = ({"agent_id": row["base_agent_id"], "respondent_type": TYPE_LABELS[row["respondent_type"]]}
                    if show_types else {"agent_id": row["agent_id"]})
        result.append({**identity, "answer_status": row["answer_status"], "answer": display_answer(row["answer"])})
    return result
