"""Excel download built from saved survey inputs and incremental result rows."""
import io
import json

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from pre_simulation.pathway_builder.agents.chat_agent import enumerate_pathways
from .harness.profile_only import PATHWAY, PROFILE_ONLY, base_id, variant_of
from .results import CSV_COLUMNS, paired_answer_match


PAIRED_COLUMNS = ["base_agent_id", "question_id", "question", "pathway_status", "pathway_answer",
                  "profile_only_status", "profile_only_answer", "same_answer", "pathway_evidence_chain",
                  "profile_only_evidence_chain"]


def _cell(sheet, value, *, header=False):
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if isinstance(value, str) and len(value) > 32767:
        raise ValueError(f"Excel cell text exceeds 32,767 characters in {sheet.title}.")
    cell = WriteOnlyCell(sheet, value=value)
    if isinstance(value, str):
        # Preserve literal source text, including formula-like strings and IDs.
        cell.data_type = "s"
    cell.alignment = Alignment(vertical="top", wrap_text=True)
    if header:
        cell.font = Font(bold=True)
    return cell


def _sheet(book, name, columns, rows, widths):
    sheet = book.create_sheet(name)
    sheet.freeze_panes = "A2"
    sheet.row_dimensions[1].height = 30
    for index, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.append([_cell(sheet, column, header=True) for column in columns])
    count = 1
    for row in rows:
        sheet.append([_cell(sheet, value) for value in row])
        count += 1
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{count}"


def _result_rows(results, pairs):
    for row in results:
        if pairs is not None:
            key = row["base_agent_id"], row["question_id"]
            pair = pairs.setdefault(key, {"question": row["question"], "question_type": row["question_type"]})
            pair[row["respondent_type"]] = {k: row[k] for k in ("answer_status", "answer", "evidence_chain")}
        yield [str(row[key]) if key == "agent_id" else row[key] for key in CSV_COLUMNS]


def _paired_rows(pairs):
    for (aid, qid), pair in pairs.items():
        pathway, profile = pair[PATHWAY], pair[PROFILE_ONLY]
        yield [aid, qid, pair["question"], pathway["answer_status"], pathway["answer"],
               profile["answer_status"], profile["answer"], paired_answer_match(pair["question_type"], pathway, profile),
               pathway["evidence_chain"], profile["evidence_chain"]]


def survey_workbook(agents, results):
    """Stream results and retain the comparison fields only for paired surveys."""
    book = Workbook(write_only=True)
    arms = {variant_of(source) for source in agents}
    pairs = {} if arms == {PATHWAY, PROFILE_ONLY} else None
    _sheet(book, "Results", CSV_COLUMNS, _result_rows(results, pairs),
           [40, 20, 20, 60, 20, 50, 20, 24, 32, 60, 40, 60, 60, 32, 20, 18])
    if pairs:
        _sheet(book, "Paired answers", PAIRED_COLUMNS, _paired_rows(pairs), [16, 16, 60, 16, 40, 16, 40, 14, 50, 50])

    pathways = (
        [base_id(source), f"P{pathway['pid']}", pathway["variables"], pathway["reasoning"]]
        for source in agents
        for pathway in enumerate_pathways(source["pathways"])
    )
    _sheet(book, "Agent pathways", ["agent_id", "pathway_id", "variables", "pathway"],
           pathways, [20, 16, 40, 90])

    variables = list(dict.fromkeys(
        name for source in agents
        for name in [*source.get("variable_names", []), *source["profile"]]
    ))
    base_agents = {}
    for source in agents:
        base_agents.setdefault(base_id(source), source)
    profiles = ([aid, *(source["profile"].get(name) for name in variables)]
                for aid, source in base_agents.items())
    _sheet(book, "Agent profiles", ["agent_id", *variables], profiles, [20, *([28] * len(variables))])
    output = io.BytesIO()
    book.save(output)
    book.close()
    return output.getvalue()
