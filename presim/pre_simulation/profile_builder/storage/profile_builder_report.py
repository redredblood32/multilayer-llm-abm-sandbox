"""Deterministic Word report generation for successful Profile Builder batches."""

from __future__ import annotations

import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Sequence

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from matplotlib.figure import Figure

from pre_simulation.profile_builder.storage.final_result_quality_testing_module import (
    build_stage1_mmr_comparison_rows,
    build_stage1_target_fit_rows,
    population_count_log,
)


REPORT_FILENAME = "profile_builder_report.docx"
_FIGURE_WIDTH = Inches(9.3)
_CHART_COLORS = (
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
)


@dataclass(frozen=True, slots=True)
class _LineSpec:
    path: tuple[str, ...]
    label: str
    color: str
    linestyle: str = "-"
    log_count: bool = False


@dataclass(frozen=True, slots=True)
class _ChartSpec:
    phase: str
    title: str
    x_key: str
    x_label: str
    y_label: str
    lines: tuple[_LineSpec, ...]
    event_filter: str | None = None


@dataclass(frozen=True, slots=True)
class ReportFigure:
    """One report chart and the section in which it belongs."""

    phase: str
    title: str
    figure: Figure


_STAGE1_CHART_SPECS = (
    _ChartSpec(
        phase="stage1",
        title="Fit Convergence",
        x_key="step",
        x_label="Iteration",
        y_label="Error",
        lines=(
            _LineSpec(
                ("fit_metrics", "e_inf"),
                "Maximum proportion error (E∞)",
                _CHART_COLORS[0],
            ),
            _LineSpec(
                ("fit_metrics", "e_1"),
                "Average proportion error (E₁)",
                _CHART_COLORS[1],
            ),
            _LineSpec(
                ("best_e_inf",),
                "Best maximum error (best E∞)",
                _CHART_COLORS[2],
                "--",
            ),
        ),
    ),
    _ChartSpec(
        phase="stage1",
        title="Steering Dynamics",
        x_key="step",
        x_label="Iteration",
        y_label="Intensity / rate",
        lines=(
            _LineSpec(("lambda_t",), "λt", _CHART_COLORS[0]),
            _LineSpec(("R_t",), "Rₜ", _CHART_COLORS[1]),
        ),
    ),
    _ChartSpec(
        phase="stage1",
        title="Population Health",
        x_key="step",
        x_label="Iteration",
        y_label="Natural log of count",
        lines=(
            _LineSpec(
                ("accepted_count",),
                "ln(Accepted profiles)",
                _CHART_COLORS[0],
                log_count=True,
            ),
            _LineSpec(
                ("alive_count",),
                "ln(Alive paths)",
                _CHART_COLORS[1],
                log_count=True,
            ),
        ),
    ),
    _ChartSpec(
        phase="stage1",
        title="Weight Degeneracy",
        x_key="step",
        x_label="Iteration",
        y_label="ESS / ratio",
        lines=(
            _LineSpec(("ess",), "ESS", _CHART_COLORS[0]),
            _LineSpec(("rho",), "ρ (ESS ratio)", _CHART_COLORS[1]),
        ),
    ),
)

_STAGE2_CHART_SPECS = (
    _ChartSpec(
        phase="stage2",
        title="Fit Convergence (MMR)",
        x_key="selection_step",
        x_label="Selection iteration",
        y_label="Error",
        lines=(
            _LineSpec(
                ("fit_metrics", "e_inf"),
                "Maximum proportion error (E∞)",
                _CHART_COLORS[0],
            ),
            _LineSpec(
                ("fit_metrics", "e_1"),
                "Average proportion error (E₁)",
                _CHART_COLORS[1],
            ),
        ),
    ),
    _ChartSpec(
        phase="stage2",
        title="MMR Scoring Components",
        x_key="selection_step",
        x_label="Selection iteration",
        y_label="Score",
        event_filter="selection",
        lines=(
            _LineSpec(("last_score",), "Score", _CHART_COLORS[0]),
            _LineSpec(("last_relevance",), "Relevance", _CHART_COLORS[2]),
            _LineSpec(("last_redundancy",), "Redundancy", _CHART_COLORS[1]),
            _LineSpec(("last_delta_l2",), "ΔL²", _CHART_COLORS[3]),
        ),
    ),
    _ChartSpec(
        phase="stage2",
        title="Pool Consumption",
        x_key="selection_step",
        x_label="Selection iteration",
        y_label="Count",
        lines=(
            _LineSpec(("selected_count",), "Selected", _CHART_COLORS[0]),
            _LineSpec(
                ("remaining_candidates",),
                "Remaining",
                _CHART_COLORS[1],
            ),
        ),
    ),
)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _nested_number(snapshot: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = snapshot
    for part in path:
        value = _field(value, part)
    if value is None:
        return 0.0
    return float(value)


def _build_figure(
    history: Sequence[dict[str, Any]],
    spec: _ChartSpec,
) -> Figure:
    filtered = [
        snapshot
        for snapshot in history
        if spec.event_filter is None
        or str(snapshot.get("event") or "") == spec.event_filter
    ]
    x_values = [
        snapshot.get(spec.x_key)
        for snapshot in filtered
        if snapshot.get(spec.x_key) is not None
    ]
    snapshots = [
        snapshot
        for snapshot in filtered
        if snapshot.get(spec.x_key) is not None
    ]
    if not x_values:
        raise ValueError(f"{spec.title} has no reportable progress points")

    figure = Figure(figsize=(9.3, 4.3), dpi=100)
    axis = figure.subplots()
    for line in spec.lines:
        y_values = [
            _nested_number(snapshot, line.path) for snapshot in snapshots
        ]
        if line.log_count:
            y_values = [population_count_log(value) for value in y_values]
        axis.plot(
            x_values,
            y_values,
            label=line.label,
            color=line.color,
            linestyle=line.linestyle,
            linewidth=1.8,
            marker="o",
            markersize=3.2,
        )
    axis.set_title(spec.title, fontsize=13, fontweight="bold")
    axis.set_xlabel(spec.x_label)
    axis.set_ylabel(spec.y_label)
    axis.grid(True, color="#D9D9D9", linewidth=0.6, alpha=0.8)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    return figure


def build_report_figures(
    stage1_history: Sequence[dict[str, Any]],
    stage2_history: Sequence[dict[str, Any]],
) -> tuple[ReportFigure, ...]:
    """Build the fixed report chart set without importing the Streamlit UI."""

    if not stage1_history:
        raise ValueError("A completed order requires Stage 1 progress history")
    figures = [
        ReportFigure(spec.phase, spec.title, _build_figure(stage1_history, spec))
        for spec in _STAGE1_CHART_SPECS
    ]
    if stage2_history:
        figures.extend(
            ReportFigure(spec.phase, spec.title, _build_figure(stage2_history, spec))
            for spec in _STAGE2_CHART_SPECS
        )
    return tuple(figures)


def _set_landscape_layout(document: Any) -> None:
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = (
        section.page_height,
        section.page_width,
    )
    section.top_margin = Inches(0.5)
    section.bottom_margin = Inches(0.5)
    section.left_margin = Inches(0.5)
    section.right_margin = Inches(0.5)


def _set_repeat_table_header(row: Any) -> None:
    properties = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    properties.append(repeat)


def _shade_header_cell(cell: Any) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), "D9EAF7")
    properties.append(shading)


def _add_table(
    document: Any,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    font_size: float = 8.0,
) -> Any:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    header_row = table.rows[0]
    _set_repeat_table_header(header_row)
    for cell, header in zip(header_row.cells, headers):
        cell.text = str(header)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        _shade_header_cell(cell)
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(font_size)

    for values in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    return table


def _variables(state: Any) -> list[Any]:
    config = _field(state, "config")
    population = _field(config, "population")
    variables = list(_field(population, "variables", ()) or ())
    if not variables:
        raise ValueError("A completed order has no configured variables")
    return variables


def _achievement_rows(
    agent_type: str,
    stage1_history: Sequence[dict[str, Any]],
    stage2_history: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stage1_marginals = list(stage1_history[-1].get("marginals", []) or [])
    if not stage1_marginals:
        raise ValueError("Stage 1 result has no marginal results")
    stage1_rows = build_stage1_target_fit_rows(agent_type, stage1_marginals)
    mmr_rows: list[dict[str, Any]] = []
    if stage2_history:
        stage2_marginals = list(stage2_history[-1].get("marginals", []) or [])
        if not stage2_marginals:
            raise ValueError("Stage 2 result has no marginal results")
        mmr_rows = build_stage1_mmr_comparison_rows(
            agent_type,
            stage1_marginals,
            stage2_marginals,
        )
    return stage1_rows, mmr_rows


def _stage1_report_rows(rows: Sequence[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            str(row["agent_type"]),
            str(row["var_name"]),
            str(row["value"]),
            f"{float(row['target']):.2%}",
            f"{float(row['stage_1_achieved']):.2%}",
            f"{float(row['stage_1_tvd']):.2%}",
        ]
        for row in rows
    ]


def _mmr_report_rows(rows: Sequence[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            str(row["agent_type"]),
            str(row["var_name"]),
            str(row["value"]),
            f"{float(row['target']):.2%}",
            f"{float(row['stage_1_achieved']):.2%}",
            f"{float(row['stage_2_achieved']):.2%}",
            f"{float(row['improvement']) * 100:+.2f} pp",
            f"{float(row['stage_1_tvd']):.2%}",
            f"{float(row['stage_2_tvd']):.2%}",
        ]
        for row in rows
    ]


def _assignment_expression(assignments: Sequence[Sequence[Any]]) -> str:
    return " AND ".join(
        f"{str(variable)}={str(value)}" for variable, value in assignments
    )


def _source_path_expression(
    source_path: Sequence[Any] | None,
    variables: Sequence[Any],
) -> str:
    if source_path is None:
        return "—"
    values = list(source_path)
    names = [str(_field(variable, "variable", "")) for variable in variables]
    if len(values) == len(names):
        return "; ".join(
            f"{variable}={str(value)}"
            for variable, value in zip(names, values)
        )
    return " / ".join(str(value) for value in values)


def _pruning_rows(
    state: Any,
    stage1_output: Any,
) -> tuple[list[list[str]], int, int]:
    variables = _variables(state)
    rows: list[list[str]] = []
    pre_run_count = 0
    runtime_count = 0
    for index, rule in enumerate(
        list(_field(stage1_output, "pruning_log", ()) or ()),
        start=1,
    ):
        assignments = list(_field(rule, "assignments", ()) or ())
        source_path = _field(rule, "source_path")
        if source_path is None:
            origin = "Confirmed pre-run"
            applied = "Before Stage 1"
            pre_run_count += 1
        else:
            origin = "Runtime-discovered"
            raw_step = _field(rule, "step_found")
            applied = (
                f"Iteration {int(raw_step) + 1}"
                if raw_step is not None
                else "During Stage 1"
            )
            runtime_count += 1
        rows.append(
            [
                str(index),
                origin,
                applied,
                _assignment_expression(assignments),
                _source_path_expression(source_path, variables),
                str(_field(rule, "reason", "") or ""),
            ]
        )
    return rows, pre_run_count, runtime_count


def _run_total_rows(
    stage1_output: Any,
    stage2_history: Sequence[dict[str, Any]],
    *,
    pre_run_rules: int,
    runtime_rules: int,
) -> list[list[str]]:
    viability_calls = int(_field(stage1_output, "total_llm_calls", 0) or 0)
    builder_calls = int(_field(stage1_output, "total_builder_calls", 0) or 0)
    stage1_iterations = int(_field(stage1_output, "total_steps", 0) or 0)
    mmr_iterations = sum(
        1 for snapshot in stage2_history if snapshot.get("event") == "selection"
    )
    return [
        ["Viability LLM calls", str(viability_calls)],
        ["Profile-generation LLM calls", str(builder_calls)],
        ["Total execution LLM calls", str(viability_calls + builder_calls)],
        ["Stage 1 iterations", str(stage1_iterations)],
        ["MMR selection iterations", str(mmr_iterations)],
        ["Total iterations", str(stage1_iterations + mmr_iterations)],
        ["Confirmed pre-run pruning rules", str(pre_run_rules)],
        ["Runtime-discovered pruning rules", str(runtime_rules)],
        ["Total pruning rules", str(pre_run_rules + runtime_rules)],
    ]


def _add_report_figure(document: Any, report_figure: ReportFigure) -> None:
    image = BytesIO()
    try:
        report_figure.figure.savefig(
            image,
            format="png",
            dpi=160,
            metadata={"Software": "Profile Builder"},
        )
        image.seek(0)
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run().add_picture(image, width=_FIGURE_WIDTH)
    finally:
        report_figure.figure.clear()
        image.close()


def _validate_runtime(runtime: Any) -> tuple[Any, Any, list[dict[str, Any]], list[dict[str, Any]]]:
    if str(_field(runtime, "status", "")) != "completed":
        raise ValueError("Reports require every Profile order to be completed")
    state = _field(runtime, "result_state")
    stage1_output = _field(state, "stage1_output")
    if state is None or stage1_output is None:
        raise ValueError("A completed order has no final result state")
    stage1_history = [
        dict(snapshot)
        for snapshot in list(
            _field(runtime, "stage1_progress_history", ()) or ()
        )
    ]
    stage2_history = [
        dict(snapshot)
        for snapshot in list(
            _field(runtime, "stage2_progress_history", ()) or ()
        )
    ]
    if not stage1_history:
        raise ValueError("A completed order has no Stage 1 progress history")
    if (
        str(_field(stage1_output, "source", "") or "") == "stage2_mmr"
        and not stage2_history
    ):
        raise ValueError("An MMR result has no Stage 2 progress history")
    return state, stage1_output, stage1_history, stage2_history


def generate_profile_builder_report(
    destination: str | Path,
    *,
    batch_run_id: str,
    order_runtimes: Sequence[Any],
) -> Path:
    """Generate and atomically replace the report for a successful batch."""

    runtimes = list(order_runtimes)
    if not runtimes:
        raise ValueError("At least one completed order is required")

    validated = [
        (runtime, *_validate_runtime(runtime))
        for runtime in runtimes
    ]
    document = Document()
    _set_landscape_layout(document)
    document.styles["Normal"].font.name = "Aptos"
    document.styles["Normal"].font.size = Pt(9)
    document.core_properties.title = "Profile Builder Run Report"
    document.core_properties.subject = "Deterministic Profile Builder results"
    document.core_properties.author = "Profile Builder"

    document.add_heading("Profile Builder Run Report", level=0)
    document.add_paragraph(f"Batch: {str(batch_run_id)}")

    for runtime_index, (
        runtime,
        state,
        stage1_output,
        stage1_history,
        stage2_history,
    ) in enumerate(validated):
        if runtime_index:
            document.add_page_break()
        order = dict(_field(runtime, "order", {}) or {})
        agent_type = str(order.get("agent_type") or _field(state, "agent_type", ""))
        document.add_heading(f"Agent type: {agent_type}", level=1)

        stage1_fit_rows, mmr_fit_rows = _achievement_rows(
            agent_type,
            stage1_history,
            stage2_history,
        )
        document.add_heading("Stage 1 Target Fit", level=2)
        _add_table(
            document,
            (
                "Agent type",
                "Variable",
                "Value",
                "Target",
                "Stage 1 achieved",
                "Stage 1 TVD",
            ),
            _stage1_report_rows(stage1_fit_rows),
        )
        if mmr_fit_rows:
            document.add_heading("Stage 1 versus MMR Fit", level=2)
            _add_table(
                document,
                (
                    "Agent type",
                    "Variable",
                    "Value",
                    "Target",
                    "Stage 1 achieved",
                    "Stage 2 achieved",
                    "Improvement (pp; + is better)",
                    "Stage 1 TVD",
                    "Stage 2 TVD",
                ),
                _mmr_report_rows(mmr_fit_rows),
                font_size=7.0,
            )

        pruning_rows, pre_run_rules, runtime_rules = _pruning_rows(
            state,
            stage1_output,
        )
        document.add_heading("Run Totals", level=2)
        _add_table(
            document,
            ("Metric", "Value"),
            _run_total_rows(
                stage1_output,
                stage2_history,
                pre_run_rules=pre_run_rules,
                runtime_rules=runtime_rules,
            ),
        )

        document.add_heading("Pruning Rules", level=2)
        if pruning_rows:
            _add_table(
                document,
                (
                    "#",
                    "Origin",
                    "Applied/found at",
                    "Pruned assignment",
                    "Source path",
                    "Reason",
                ),
                pruning_rows,
                font_size=7.0,
            )
        else:
            document.add_paragraph("No pruning rules were applied.")

        figures = build_report_figures(stage1_history, stage2_history)
        document.add_heading("Stage 1 Trends", level=2)
        for report_figure in figures:
            if report_figure.phase == "stage1":
                _add_report_figure(document, report_figure)

        document.add_heading("MMR Trends", level=2)
        if stage2_history:
            for report_figure in figures:
                if report_figure.phase == "stage2":
                    _add_report_figure(document, report_figure)
        else:
            document.add_paragraph("Stage 2/MMR was not run.")

    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=destination_path.parent,
            prefix=f".{destination_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        document.save(str(temporary_path))
        os.replace(temporary_path, destination_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination_path.resolve()


__all__ = [
    "REPORT_FILENAME",
    "ReportFigure",
    "build_report_figures",
    "generate_profile_builder_report",
]
