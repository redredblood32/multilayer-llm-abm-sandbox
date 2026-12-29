"""Application XLSX writer and the column contract used to generate every Guide.

This is a runtime export adapter, independent of Streamlit and model clients.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

ERROR = "ERROR"
MISSING = "Blank: not applicable/not supplied in the source. 0: a recorded zero or measured absence. ERROR: expected data unavailable; see chart_data.xlsx / Data issues."
KEYS = ("simulation_run_id", "agent_id", "decision_point", "tick")
TASK_KEYS = (*KEYS, "task_number")
AGENT_KEYS = KEYS[:2]


@dataclass(frozen=True)
class Column:
    name: str
    definition: str
    type_and_units: str = "Text/category; units not supplied"
    coding: str = MISSING


@dataclass
class ExportSheet:
    name: str
    columns: list[Column]
    rows: list[dict[str, Any]]
    grain: str
    joins: tuple[str, ...] = ()


@dataclass
class ExportIssue:
    workbook: str
    sheet: str
    record: str
    field: str
    explanation: str


@dataclass
class ExportTables:
    workbooks: dict[str, list[ExportSheet]] = field(default_factory=dict)
    issues: list[ExportIssue] = field(default_factory=list)


# Column descriptions are shared by data writers and Guides, never duplicated
# in a hand-maintained documentation sheet.
DEFINITIONS: dict[str, tuple[str, str]] = {
    "simulation_run_id": ("Simulation run owning this record; shared across all four workbooks.", "Text identifier"),
    "agent_id": ("Simulation agent identity. Join static profiles by simulation_run_id and agent_id.", "Text identifier"),
    "agent_type": ("Recorded category/type of simulation agent.", "Category"),
    "decision_point": ("Recorded decision point, not the internal decision-context hash. Combine with tick and agent.", "Integer"),
    "tick": ("Recorded simulation tick at this decision point; retained to distinguish repeated decisions.", "Integer"),
    "task_number": ("Recorded task ordinal within this decision; selects task_N columns in tasks.xlsx. Ordinals alone do not establish comparable assignments.", "Integer"),
    "task_title": ("Recorded title of the routed assignment.", "Text"),
    "abm_colour": ("ABM cell-state colour observed at this decision, when captured.", "Category"),
    "task_count": ("Number of recorded assignments at this decision, including failed tasks.", "Count"),
    "completed_task_count": ("Number of recorded tasks with completed status at this decision.", "Count"),
    "failed_task_count": ("Number of recorded tasks with failed status at this decision.", "Count"),
    "used_docking_protocol": ("Whether this agent made a recorded outgoing docking attempt during this decision. Incoming messages do not count.", "Flag"),
    "docking_total": ("Recorded outgoing attempts during this decision, not a cumulative or final-run total. Equals landed plus rejected.", "Count"),
    "docking_landed": ("Outgoing attempts during this decision with delivery status landed.", "Count"),
    "docking_rejected": ("Outgoing attempts during this decision with delivery status rejected.", "Count"),
    "has_been_contacted": ("A landed inbound message from another known simulation agent was available in memory before this decision; excludes broadcasts and self-messages.", "Flag"),
    "incoming_agent_messages_before_decision": ("Distinct landed message events from other known simulation agents in the decision's frozen memory. Expanded memory entries count once.", "Count"),
    "received_broadcast_before_decision": ("A landed inbound generator broadcast was available in memory before this decision.", "Flag"),
    "incoming_broadcast_messages_before_decision": ("Distinct landed generator message events available in the frozen memory; not the number of expanded content entries.", "Count"),
    "answer_key": ("Recorded categorical answer code from the task outcome contract.", "Category"),
    "answer_label": ("Human-readable label for the recorded answer key.", "Text"),
    "available_outcomes": ("Ordered allowed outcome keys and labels for this routed task, encoded as JSON. Different sets must not be pooled solely by task number.", "JSON text"),
    "reflection_profile_status": ("Availability of the Reflection theme measurement, not the Pre-Simulation demographic profile. frozen means measured; other statuses may have unavailable theme indicators.", "Category"),
    "pathway_count": ("Number of assigned Pre-Simulation pathway records, including pairwise edges; multiple mechanisms in a record count once.", "Count"),
    "pathway_mechanism_count": ("Number of expanded mechanism rows across all assigned pathway records.", "Count"),
    "pathway_number": ("One-based position of the assigned pathway record within this agent's canonical source list.", "Integer"),
    "mechanism_number": ("One-based position of this mechanism within its pathway record.", "Integer"),
    "kind": ("Pathway structure: edge for a pair of variables, pathway for a higher-order variable group.", "Category"),
    "depth": ("Number of variables participating in the pathway record.", "Count"),
    "mechanism": ("Full recorded behavioural mechanism for this pathway entry.", "Text"),
    "explanation": ("Distinct explanatory text supplied with the pathway/entry; repeated copies of the mechanism are omitted.", "Text"),
    "profile_inventory_status": ("Whether the full source profile variable inventory could be established. ERROR indicates that undiscovered variables may also be missing.", "Category"),
    "cohort_number": ("Export-local cohort reference connecting membership, control and distribution tables.", "Text reference"),
    "scope": ("Named selection of cohorts used to calculate the chart; All cohorts means the union of unique observations within this agent type.", "Text"),
    "outcome_scope": ("Ordered allowed outcome keys/labels defining the comparable action space, encoded as JSON.", "JSON text"),
    "observation_count": ("Number of task observations in this cohort/scope, not necessarily distinct agents.", "Count"),
    "agent_count": ("Number of distinct simulation agents represented in this cohort/scope.", "Count"),
    "count": ("Number of observations in the category identified by this row.", "Count"),
    "denominator": ("Number of eligible task observations used as the denominator for this row.", "Count"),
    "proportion": ("Category count divided by its denominator; multiply by 100 for percent.", "Proportion, 0–1"),
    "theme": ("Human-readable high-level theme label.", "Text"),
    "theme_number": ("Export-local reference distinguishing themes with the same display label.", "Text reference"),
    "theme_left": ("First high-level theme in the cooccurrence pair.", "Text reference"),
    "theme_right": ("Second high-level theme in the cooccurrence pair.", "Text reference"),
    "present": ("Whether the measured observation contains this theme.", "Flag, 1/0"),
    "presence_count": ("Number of unique task observations containing the theme.", "Count"),
    "prevalence_percent": ("100 × theme presence count / eligible observation count.", "Percent, 0–100"),
    "positive_count": ("Number of unique mapped signals with positive direction for this theme and scope.", "Count"),
    "negative_count": ("Number of unique mapped signals with negative direction for this theme and scope.", "Count"),
    "mixed_count": ("Number of unique mapped signals with mixed direction for this theme and scope.", "Count"),
    "signal_count": ("Total mapped signal support, counting each observation/signal/theme mapping once.", "Count"),
    "direction_entropy": ("Shannon entropy −Σ p log2(p) of positive, negative and mixed mapped-signal shares. Zero when no signals exist.", "Bits"),
    "both": ("Observations containing both themes.", "Count"),
    "left_only": ("Observations containing only the left theme.", "Count"),
    "right_only": ("Observations containing only the right theme.", "Count"),
    "neither": ("Observations containing neither theme.", "Count"),
    "phi": ("Binary Pearson/phi association: (both×neither − left_only×right_only) divided by the square root of the four marginal-count products. Blank if a marginal is constant.", "Coefficient, −1 to 1"),
    "signal_number": ("Export-local signal reference, connecting occurrence and theme-mapping rows.", "Text reference"),
    "label": ("Recorded human-readable label.", "Text"),
    "definition": ("Definition supplied by the saved measurement.", "Text"),
    "direction": ("Recorded evidence direction: positive, negative or mixed.", "Category"),
    "signal_type": ("Recorded source/evidence family of the low-level signal.", "Category"),
    "atomic_note": ("Recorded explanation of the individual low-level signal.", "Text"),
    "node_number": ("Export-local graph node reference, necessary to reconstruct lineage.", "Text reference"),
    "parent": ("Export-local parent graph node receiving the child grouping.", "Text reference"),
    "child": ("Export-local source graph node or signal leaf.", "Text reference"),
    "operation_kind": ("Recorded grouping operation: exact, semantic_embedding or llm.", "Category"),
    "operation_status": ("Whether the operation combined inputs or retained a grouping.", "Category"),
    "pyramid_level": ("Recorded grouping level; operation offsets determine vertical chart position.", "Integer"),
    "chart": ("Descriptive chart name within this export.", "Text"),
    "family": ("Chart family rendered by Reflection.", "Category"),
    "source_sheets": ("Supporting worksheets used to recreate this chart.", "Text"),
    "x_axis": ("Meaning of the chart's horizontal axis.", "Text"),
    "y_axis": ("Meaning of the chart's vertical axis.", "Text"),
    "ordering": ("Ordering rule used by the chart renderer.", "Text"),
    "colours": ("Colour mapping/settings used by the chart renderer.", "JSON/text"),
    "aggregation": ("Counting, selection and aggregation rule used by the chart.", "Text"),
    "chart_status": ("available or ERROR if the saved data cannot produce this chart.", "Category"),
    "model_number": ("Export-local model reference connecting computed statistical tables.", "Text reference"),
    "workbook": ("Export workbook affected by this data issue.", "Text"),
    "sheet": ("Worksheet containing the affected data or defined column.", "Text"),
    "record": ("Readable shared identifiers locating an affected record.", "Text"),
    "field": ("Column or source field affected by the issue.", "Text"),
}


def column(name: str, *, definition: str | None = None, numeric_flags: bool = False) -> Column:
    if name.startswith("profile__"):
        desc, units = (f"Complete assigned Pre-Simulation profile variable '{name[9:]}'. A source definition and units were not supplied.", "Source numeric/category value; units not supplied")
    elif re.fullmatch(r"variable_\d+", name):
        desc, units = ("Profile variable name at this position in the pathway's recorded variable order.", "Text")
    elif name.startswith("task_") and re.match(r"task_\d+_", name):
        number, suffix = name[5:].split("_", 1)
        if suffix.startswith("profile_role__"):
            desc, units = (f"Role of supplied variable '{suffix[14:]}' for task {number}: direct_candidate or context.", "Category")
        elif suffix.startswith("profile__"):
            desc, units = (f"Value of '{suffix[9:]}' selected and supplied for answering task {number}; not the full assigned profile. Source definition/units not supplied.", "Source numeric/category value; units not supplied")
        else:
            task_defs = {
                "title": "Recorded title", "kind": "Assignment kind: question or task",
                "content": "Full routed instruction supplied to the responder",
                "status": "Recorded execution status: completed or failed; blank means no assignment at this ordinal",
                "available_outcomes": "Ordered allowed answer keys and labels, encoded as JSON",
                "answer_key": "Recorded categorical answer code", "answer_label": "Recorded human-readable answer label",
                "answer_text": "Full recorded response text",
                "pathways_supplied_count": "Number of pathways supplied for answering this task, not all assigned pathways",
            }
            desc = f"Task {number}: {task_defs[suffix]}."
            units = "Count" if suffix.endswith("count") else "Text/category"
    elif name.startswith("control__"):
        desc, units = (f"Cohort-defining control '{name[9:]}' and its applied value.", "Source value/category")
    elif name.startswith(("signal__", "theme__")):
        desc, units = (name, "Flag, 1/0")
    elif name.startswith("state__"):
        desc, units = (name, "Source scalar; units not supplied")
    else:
        desc, units = DEFINITIONS.get(name, (f"Recorded '{name.replace('_', ' ')}' from this sheet's source result; no additional source definition or units were supplied.", "Source value; units not supplied"))
    coding = MISSING
    if units == "Flag":
        units = "Flag, 1/0" if numeric_flags else "Flag, Yes/No"
        coding = ("1 = Yes; 0 = No. " if numeric_flags else "Yes = present/used; No = absent/not used. ") + MISSING
    return Column(name, definition or desc, units, coding)


def make_sheet(name: str, rows: list[dict[str, Any]], grain: str, *, keys: tuple[str, ...] = (), columns: Sequence[str] = (), definitions: Mapping[str, str] | None = None, numeric_flags: bool = False) -> ExportSheet:
    headers = list(columns) or list(dict.fromkeys(key for row in rows for key in row))
    if not headers:
        raise ValueError(f"Export sheet {name!r} must declare columns even when empty.")
    if len(headers) != len(set(headers)):
        raise ValueError(f"Duplicate columns on {name}.")
    unknown = {key for row in rows for key in row} - set(headers)
    if unknown:
        raise ValueError(f"Undeclared columns on {name}: {sorted(unknown)}")
    return ExportSheet(name, [column(h, definition=(definitions or {}).get(h), numeric_flags=numeric_flags) for h in headers], rows, grain, keys)


def scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite numeric value in workbook.")
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= 10**15:
        return str(value)  # Excel cannot preserve more than 15 significant digits.
    if isinstance(value, str):
        # Preserve XML-forbidden characters in a reversible visible form.
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", lambda m: f"\\u{ord(m[0]):04x}", value)
    return value


def write_workbook(path: Path, sheets: Sequence[ExportSheet], *, max_rows: int = 1_048_576, max_columns: int = 16_384, max_text: int = 32_767) -> None:
    """Stream typed cells, lossless continuations, and a generated final Guide."""
    from openpyxl import Workbook, load_workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    if max_rows < 3 or max_columns < 6 or max_text < 100:
        raise ValueError("Workbook limits are too small.")
    book = Workbook(write_only=True)
    guide: list[dict[str, Any]] = []
    long_text: list[dict[str, Any]] = []
    used: set[str] = set()
    expected_shapes: dict[str, tuple[int, int]] = {}

    def sheet_name(base: str) -> str:
        base = re.sub(r"[\\/*?:\[\]]", "_", base).strip("'")[:31]
        name, suffix = base, 2
        while name.casefold() in used or (name == "Guide" and base != "Guide"):
            name = f"{base[:25]}_{suffix}"
            suffix += 1
        used.add(name.casefold())
        return name

    def append(ws: Any, values: Sequence[Any], *, header: bool = False) -> None:
        cells = []
        for raw in values:
            value = scalar(raw)
            cell = WriteOnlyCell(ws, value=value)
            if isinstance(value, str):
                cell.data_type = "s"  # Formula-like answers remain literal text.
            cell.font = Font(name="Calibri", size=11, bold=header, color="FFFFFF" if header else "202020")
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if header:
                cell.fill = PatternFill("solid", fgColor="303A48")
            cells.append(cell)
        ws.append(cells)

    def emit(sheet: ExportSheet, *, is_guide: bool = False) -> None:
        cols = sheet.columns
        wide = len(cols) > max_columns
        chunks = [cols[i:i + max_columns - 1] for i in range(0, len(cols), max_columns - 1)] if wide else [cols]
        rows = sheet.rows
        for ci, subset in enumerate(chunks, 1):
            for ri, start in enumerate(range(0, max(len(rows), 1), max_rows - 1), 1):
                part_cols = ([Column("source_row", "One-based row of the unsplit source sheet, linking horizontal continuation sheets.", "Integer")] if wide else []) + subset
                suffix = (f"_c{ci}" if wide else "") + (f"_r{ri}" if len(rows) > max_rows - 1 else "")
                base = sheet.name[:31-len(suffix)] + suffix
                if is_guide and start + max_rows - 1 >= len(rows):
                    base = "Guide"
                name = sheet_name(base)
                ws = book.create_sheet(name)
                ws.freeze_panes = "A2"
                ws.sheet_properties.pageSetUpPr.fitToPage = True
                ws.print_options.horizontalCentered = True
                ws.print_title_rows = "1:1"
                for index, spec in enumerate(part_cols, 1):
                    width = 52 if spec.name in {"definition", "coding_and_missing_values", "mechanism", "explanation"} or spec.name.endswith(("_text", "_content")) else min(40, max(16, len(spec.name) + 2))
                    if spec.name in {"simulation_run_id", "agent_id"}:
                        width = min(48, max(26, len(spec.name) + 2, *(len(str(row.get(spec.name) or "")) + 3 for row in rows[:100])))
                    elif spec.name == "outcome_scope" or spec.name.endswith("available_outcomes"):
                        width = 64
                    elif spec.name in {"record", "column"}:
                        width = 44
                    elif spec.name in {"chart", "theme", "label", "source_sheets", "agent_type"} or spec.name.endswith(("answer_key", "answer_label", "title")):
                        width = max(width, 28)
                    ws.column_dimensions[get_column_letter(index)].width = width
                append(ws, [c.name for c in part_cols], header=True)
                count = 1
                for pos in range(start, min(start + max_rows - 1, len(rows))):
                    row = rows[pos]
                    values = []
                    for spec in part_cols:
                        value = pos + 1 if wide and spec.name == "source_row" else scalar(row.get(spec.name))
                        if isinstance(value, str) and len(value) > max_text:
                            for part, offset in enumerate(range(max_text, len(value), max_text), 2):
                                long_text.append({"sheet": name, "row_number": count + 1, "column": spec.name, "part_number": part, "text": value[offset:offset + max_text]})
                            value = value[:max_text]
                        values.append(value)
                    append(ws, values)
                    count += 1
                ws.auto_filter.ref = f"A1:{get_column_letter(len(part_cols))}{count}"
                expected_shapes[name] = count, len(part_cols)
                if not is_guide:
                    guide.append({"sheet": name, "column": "[row and joins]", "definition": sheet.grain + (" Join on: " + ", ".join(sheet.joins) + "." if sheet.joins else ""), "type_and_units": "Sheet guide", "coding_and_missing_values": "Long text continues in Long text sheets by sheet/row_number/column/part_number. XML control characters are escaped as \\uXXXX. Integers with 16+ digits are text to preserve precision."})
                    guide.extend({"sheet": name, "column": c.name, "definition": c.definition, "type_and_units": c.type_and_units, "coding_and_missing_values": c.coding} for c in part_cols)

    try:
        for sheet in sheets:
            if sheet.name == "Guide":
                raise ValueError("Guide is reserved for generated definitions.")
            emit(sheet)
        if long_text:
            emit(make_sheet("Long text", long_text.copy(), "Remaining text chunks; append in part_number order to the original cell (part 1).", columns=("sheet", "row_number", "column", "part_number", "text"), definitions={"row_number": "Excel row number of the original cell, including the header row.", "column": "Original column header.", "part_number": "Text chunk order; the original cell contains part 1.", "text": "Continuation of the original cell. Concatenate without separators."}))
        guide_columns = ("sheet", "column", "definition", "type_and_units", "coding_and_missing_values")
        # Guide text is deliberately short; splitting data must not create an
        # unbounded chain of Guide continuations.
        emit(make_sheet("Guide", guide, "Column definitions.", columns=guide_columns), is_guide=True)
        book.save(path)
        with path.open("rb") as source:
            check = load_workbook(source, read_only=True, data_only=False)
            try:
                if check.sheetnames[-1] != "Guide":
                    raise ValueError("Guide must be the last worksheet.")
                for ws in check:
                    count = 0
                    width = expected_shapes[ws.title][1]
                    for row in ws.iter_rows():
                        count += 1
                        if any(c.data_type == "f" for c in row):
                            raise ValueError("Unexpected formula in literal data export.")
                        if count == 1 and len(row) != width:
                            raise ValueError("Workbook header width does not match its schema.")
                    if count != expected_shapes[ws.title][0]:
                        raise ValueError("Workbook row count does not match its source.")
            finally:
                check.close()
    finally:
        book.close()
