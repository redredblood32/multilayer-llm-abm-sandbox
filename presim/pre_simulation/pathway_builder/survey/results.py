"""Pure question distributions, evidence usage and whole-survey CSV export."""
import csv
import io
import json
from collections import Counter

from pre_simulation.pathway_builder.agents.chat_agent import enumerate_pathways
from .harness.profile_only import PATHWAY, PROFILE_ONLY, base_id, variant_of
from .store import TERMINAL
from .json_io import parse_json
from .read_model import interactions as read_interactions, cursor

CSV_COLUMNS = ["sim_id", "agent_id", "question_id", "question", "answer_status", "answer",
               "question_type", "selected_option_ids", "selected_option_labels", "answer_text", "error",
               "used_profile_values", "used_pathways", "evidence_chain", "base_agent_id", "respondent_type"]


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def survey_rows(view, question_id=None):
    questions = (view.get("plan") or {}).get("questions", [])
    rows = []
    for source in view["request"]["agents"]:
        aid = source["agent_id"]
        record = view["agents"].get(aid) or {}
        interactions = read_interactions(record)
        by_question = {i["survey_answer"]["question_id"]: i for i in interactions if "survey_answer" in i}
        pathways = {f"P{p['pid']}": p for p in enumerate_pathways(source["pathways"])}
        for question_index, question in enumerate(questions):
            if question_id is not None and question["question_id"] != question_id:
                continue
            interaction = by_question.get(question["question_id"], {})
            answer = interaction.get("survey_answer", {})
            status = answer.get("answer_status")
            if status is None:
                status = record.get("status", "queued")
                if status not in TERMINAL and view["state"]["status"] in {"failed", "cancelled"}:
                    status = view["state"]["status"]
                if status == "completed":
                    status = "unanswered"
                current_index = cursor(record)
                if status in {"failed", "cancelled"} and (not record or question_index > current_index):
                    status = "not_attempted"
            used = interaction.get("evidence_chain", [])
            facts = {f["fact_id"]: f for f in interaction.get("selected_profile_facts", [])}
            used_facts = [facts[eid] for eid in used if eid.startswith("V") and eid in facts]
            used_paths = [pathways[eid] for eid in used if eid.startswith("P") and eid in pathways]
            if "evidence_catalogue" in interaction:
                catalogue = interaction["evidence_catalogue"]
                used_facts = [catalogue[eid]["source"] for eid in used if catalogue[eid]["family"] == "V"]
                used_paths = [catalogue[eid]["source"] for eid in used if catalogue[eid]["family"] == "P"]
            labels = {option["id"]: option["label"] for option in question["options"]}
            selected = answer.get("selected_option_ids", [])
            value = ([labels[oid] for oid in labels if oid in selected] if question["question_type"] != "free_text"
                     else answer.get("answer_text", "")) if status == "answered" else ""
            rows.append({"sim_id": view["state"]["sim_id"], "agent_id": aid,
                "question_id": question["question_id"], "question": question["question"],
                "answer_status": status, "answer": value, "question_type": question["question_type"],
                "selected_option_ids": selected, "selected_option_labels": [labels[oid] for oid in labels if oid in selected],
                "answer_text": answer.get("answer_text", ""), "error": record.get("error") if status == "failed" else None,
                "used_profile_values": used_facts,
                "used_pathways": used_paths, "evidence_chain": used,
                "base_agent_id": base_id(source), "respondent_type": variant_of(source)})
    return rows


def _distribution(question, rows):
    valid = [row for row in rows if row["answer_status"] == "answered"]
    counts = Counter(tuple(row["answer"]) for row in valid) if question["question_type"] != "free_text" else Counter()
    if question["question_type"] == "single_choice":
        for option in question["options"]:
            counts.setdefault((option["label"],), 0)
        keys = [(o["label"],) for o in question["options"]]
    else:
        order = {o["label"]: i for i, o in enumerate(question["options"])}
        keys = sorted(counts, key=lambda combination: tuple(order[label] for label in combination))
    distribution = [{"Answer": " and ".join(key), "Count": counts[key],
                     "Percent": 100 * counts[key] / len(valid) if valid else 0.0} for key in keys]
    return len(valid), distribution


def _usage(rows):
    fact_counts, pathway_counts = Counter(), Counter()
    for row in rows:
        # Include any committed evidence-bearing response, including an explicit inability.
        fact_counts.update({_json({"field": fact["domain"], "value": fact["value"]}) for fact in row["used_profile_values"]})
        pathway_counts.update({_json({key: value for key, value in path.items()
                                     if key not in {"pid", "source_item_index", "mechanism_index", "profile_fact_ids"}})
                               for path in row["used_pathways"]})
    profile_usage = [{**parse_json(key), "respondents": value} for key, value in fact_counts.most_common()]
    pathway_usage = [{**parse_json(key), "respondents": value} for key, value in pathway_counts.most_common()]
    return profile_usage, pathway_usage


def _summary(question, rows):
    valid_count, distribution = _distribution(question, rows)
    profile_usage, pathway_usage = _usage(rows)
    return {"valid_count": valid_count,
            "status_counts": dict(Counter(row["answer_status"] for row in rows)), "distribution": distribution,
            "profile_usage": profile_usage, "pathway_usage": pathway_usage}


def paired_answer_match(question_type, pathway, profile_only):
    """Compare two completed closed answers, or return None when ineligible."""
    if (question_type == "free_text" or pathway.get("answer_status") != "answered"
            or profile_only.get("answer_status") != "answered"):
        return None
    return pathway["answer"] == profile_only["answer"]


def question_results(view, question_id):
    question = next(q for q in view["plan"]["questions"] if q["question_id"] == question_id)
    rows = survey_rows(view, question_id=question_id)
    result = {"question": question, "rows": rows, **_summary(question, rows)}
    profiles = [row for row in rows if row["respondent_type"] == PROFILE_ONLY]
    if not profiles:
        return result
    pathways = {row["base_agent_id"]: row for row in rows if row["respondent_type"] == PATHWAY}
    result["arms"] = {}
    if pathways:
        result["arms"][PATHWAY] = _summary(question, pathways.values())
        result["pair_agreement"] = None
        if question["question_type"] != "free_text":
            matches = [paired_answer_match(question["question_type"], pathways.get(row["base_agent_id"], {}), row)
                       for row in profiles]
            result["pair_agreement"] = {"pairs_both_answered": sum(match is not None for match in matches),
                                        "same_answer": matches.count(True)}
    result["arms"][PROFILE_ONLY] = _summary(question, profiles)
    return result


def export_csv(view):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for row in survey_rows(view):
        writer.writerow({key: _json(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    return stream.getvalue().encode("utf-8-sig")
