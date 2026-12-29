"""Deterministic research charts and Word layout; no provider or UI calls."""
from __future__ import annotations

from pathlib import Path
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from docx import Document
from docx.enum.section import WD_SECTION, WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

COLORS = ("#2563eb", "#d97706", "#059669", "#9333ea", "#db2777", "#0891b2")
DENSITY_COLUMNS = ["Agent ID", "Agent type", "Connection density (%)", "Parameters used for that agent type"]


def make_charts(model, output):
    from matplotlib.figure import Figure
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figures = []
    types = sorted({row["agent_type"] for row in model["density"]})
    colors = {kind: COLORS[index % len(COLORS)] for index, kind in enumerate(types)}

    def save(fig, name, title, section):
        fig.tight_layout(pad=1.5)
        path = output / f"{name}.png"
        fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
        fig.clear()
        figures.append({"path": str(path), "title": title, "section": section})

    rows = sorted((r for r in model["density"] if r["density_percent"] is not None),
                  key=lambda r: (-r["density_percent"], r["agent_type"], r["agent_id"]))
    for offset in range(0, len(rows), 30):
        subset = rows[offset:offset + 30]
        fig = Figure(figsize=(8, max(3, len(subset) * .25 + 1)))
        ax = fig.subplots()
        ax.barh(range(len(subset)), [r["density_percent"] for r in subset], color=[colors[r["agent_type"]] for r in subset])
        ax.set_yticks(range(len(subset)), [f"{r['agent_id']} | {r['agent_type']}" for r in subset], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Connection density (%)")
        ax.grid(axis="x", alpha=.2)
        for index, row in enumerate(subset):
            value = row["density_percent"]
            ax.text(min(value + 1, 99), index, f"{value:.2f}", va="center", fontsize=8,
                    ha="right" if value > 94 else "left")
        save(fig, f"density_agents_{offset // 30 + 1:02d}",
             f"Connection density by agent {offset + 1} to {offset + len(subset)}", "density")
    valid_types = [kind for kind in types if any(r["agent_type"] == kind for r in rows)]
    # Keep labels readable even for batches with many types.
    for offset in range(0, len(valid_types), 12):
        kinds = valid_types[offset:offset + 12]
        values = [[r["density_percent"] for r in rows if r["agent_type"] == kind] for kind in kinds]
        fig = Figure(figsize=(8, max(3, len(kinds) * .5 + 1)))
        ax = fig.subplots()
        ax.boxplot(values, vert=False, patch_artist=False, showfliers=False)
        for index, (kind, group) in enumerate(zip(kinds, values), 1):
            jitter = [index + ((i % 7) - 3) * .035 for i in range(len(group))]
            ax.scatter(group, jitter, color=colors[kind], s=14, alpha=.8)
        ax.set_yticks(range(1, len(kinds) + 1), [f"{kind} (n={len(group)})" for kind, group in zip(kinds, values)])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Connection density (%)")
        ax.grid(axis="x", alpha=.2)
        save(fig, f"density_types_{offset // 12 + 1:02d}", "Connection density distribution by agent type", "density")
    for order in model["orders"]:
        oid, metrics = order["order_id"], order["metrics"]
        if all(metrics.get(key) is not None for key in ("raw_count", "removed_count", "retained_count")):
            fig = Figure(figsize=(7, 3.2)); ax = fig.subplots()
            values = [metrics[key] for key in ("raw_count", "removed_count", "retained_count")]
            ax.bar(["Entering final review", "Removed", "Retained"], values, color=COLORS[:3])
            for index, value in enumerate(values):
                ax.annotate(f"{value:,}", (index, value), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
            ax.set_ylim(0, max(values + [1]) * 1.15); ax.set_ylabel("Pathway mechanisms")
            save(fig, f"{oid}_final_review", f"{oid} {order['agent_type']} final review outcomes", "outcomes")
        reasons = [(key, metrics[key]) for key in ("same_group_removed", "same_depth_removed", "cross_depth_removed") if key in metrics]
        if reasons:
            fig = Figure(figsize=(7, 3)); ax = fig.subplots()
            ax.barh([key.replace("_removed", "").replace("_", " ") for key, _ in reasons], [v for _, v in reasons], color=COLORS[1])
            ax.set_xlabel("Removed pathway mechanisms"); ax.set_xlim(0, max([v for _, v in reasons] + [1]) * 1.2)
            save(fig, f"{oid}_removals", f"{oid} removals by recorded stage", "outcomes")
        calibration = sorted([r for r in model["depths"] if r["order_id"] == oid and r["scope"] == "calibration_algo2_results_by_depth"], key=lambda r: int(r["depth"]))
        available = [(key, label) for key, label in (("k_rate", "Retention"), ("xred", "Cross-depth redundancy"), ("novelty_yield", "Novelty yield"))
                     if any(r.get(key) is not None for r in calibration)]
        if calibration and available:
            fig = Figure(figsize=(7, 3.5)); ax = fig.subplots()
            for key, label in available:
                points = [(int(r["depth"]), r[key]) for r in calibration if r.get(key) is not None]
                ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=label)
            ax.set(xlabel="Pathway depth", ylabel="Recorded rate", ylim=(0, 1.05)); ax.legend(fontsize=8); ax.grid(alpha=.2)
            save(fig, f"{oid}_calibration", f"{oid} calibration results by depth", "outcomes")
        sampling = sorted([r for r in model["sampling"] if r["order_id"] == oid], key=lambda r: int(r["depth"]))
        if sampling:
            fig = Figure(figsize=(7, 5)); axes = fig.subplots(2, 1)
            counted = [r for r in sampling if r.get("selected_count") is not None]
            axes[0].bar([int(r["depth"]) for r in counted], [r["selected_count"] for r in counted], color=COLORS[0])
            axes[0].set_ylabel("Selected groups")
            for key, label in (("initial_average_overlap", "Before optimisation"), ("final_average_overlap", "After optimisation")):
                points = [(int(r["depth"]), r[key]) for r in sampling if r.get(key) is not None]
                if points:
                    axes[1].plot([p[0] for p in points], [p[1] for p in points], marker="o", label=label)
            axes[1].set(xlabel="Pathway depth", ylabel="Mean group overlap")
            if axes[1].lines:
                axes[1].legend(fontsize=8)
            save(fig, f"{oid}_sampling", f"{oid} selected groups and overlap improvement", "sampling")
    if model["density"]:
        fig = Figure(figsize=(7, 3.5)); ax = fig.subplots()
        for kind in types:
            values = [r["retained_pathways"] for r in model["density"] if r["agent_type"] == kind]
            ax.hist(values, bins=min(15, max(1, len(set(values)))), alpha=.55, label=kind, color=colors[kind])
        ax.set(xlabel="Retained pathway mechanisms per agent", ylabel="Agents"); ax.legend(fontsize=8)
        save(fig, "retained_distribution", "Retained pathways across agents", "outcomes")
    return figures


def display(value):
    if value is None or value == "":
        return "Not recorded"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def timestamp(value):
    if not value:
        return "Not recorded"
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return str(value) + " (timezone not recorded)"
        return parsed.astimezone(ZoneInfo("Australia/Brisbane")).strftime("%d %B %Y at %I:%M %p AEST")
    except ValueError:
        return str(value)


def configure_section(section, landscape=False):
    section.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    section.page_width = Inches(11 if landscape else 8.5)
    section.page_height = Inches(8.5 if landscape else 11)
    section.top_margin = section.bottom_margin = Inches(.65)
    section.left_margin = section.right_margin = Inches(.65)


def table(doc, headers, rows, widths):
    result = doc.add_table(rows=1, cols=len(headers))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    for column, width in zip(result.columns, widths):
        column.width = Inches(width)
    for index, text in enumerate(headers):
        result.rows[0].cells[index].text = text
    repeat = OxmlElement("w:tblHeader"); result.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        cells = result.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = display(value)
    for row_index, row in enumerate(result.rows):
        # Keep the parameter name, scope and value together across page breaks.
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for index, cell in enumerate(row.cells):
            cell.width = Inches(widths[index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            props = cell._tc.get_or_add_tcPr()
            shade = OxmlElement("w:shd"); shade.set(qn("w:fill"), "17365D" if row_index == 0 else "F2F5F8" if row_index % 2 else "FFFFFF"); props.append(shade)
            margins = OxmlElement("w:tcMar")
            for edge in ("top", "left", "bottom", "right"):
                setting = OxmlElement(f"w:{edge}"); setting.set(qn("w:w"), "90"); setting.set(qn("w:type"), "dxa"); margins.append(setting)
            props.append(margins)
            borders = OxmlElement("w:tcBorders")
            for edge in ("top", "left", "bottom", "right"):
                border = OxmlElement(f"w:{edge}"); border.set(qn("w:val"), "single"); border.set(qn("w:sz"), "4"); border.set(qn("w:color"), "D9D9D9"); borders.append(border)
            props.append(borders)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(3)
                paragraph.paragraph_format.space_before = Pt(3)
                for run in paragraph.runs:
                    run.font.size = Pt(11)
                    if row_index == 0:
                        run.bold = True; run.font.color.rgb = RGBColor(255, 255, 255)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return result


def build_document(model, figures, output):
    """Only this function needs python-docx; charts may be prepared separately."""
    doc = Document()
    configure_section(doc.sections[0])
    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"; normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.08
    for name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        doc.styles[name].font.name = "Aptos"
        doc.styles[name].font.color.rgb = RGBColor(0, 0, 0)
    footer = doc.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Pathway Generation Report  |  ")
    field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE"); footer._p.append(field)
    doc.add_paragraph("Pathway Generation Report", "Title")
    doc.add_paragraph(f"{model['project_name']}\nCompleted {timestamp(model['completed_at'])}")
    doc.add_heading("1 Run overview", 1)
    doc.add_paragraph(f"This run produced {len(model['density']):,} agent profiles with "
                      f"{sum(r['retained_pathways'] for r in model['density']):,} retained pathway mechanisms. "
                      "The report compares agent connectivity and documents the settings, review outcomes, and recorded evidence behind the results.")
    table(doc, ["Run detail", "Value"], [("Project ID", model["project_id"]), ("Completed run ID", model["run_id"]),
        ("Batch ID", model["batch_id"]), ("Source population run", model["source_run_id"]),
        ("Agent types", ", ".join(sorted({r['agent_type'] for r in model['density']})))], [2, 5.2])
    doc.add_heading("2 Agent density comparison", 1)
    doc.add_paragraph("Connection density (%) = 100 × connected variable pairs / [n × (n − 1) / 2], where n is the number of canonical profile variables, including isolated variables.")
    doc.add_paragraph("Each retained higher-order pathway connects every pair of its member variables. Repeated connections count once. Metadata, removed pathways, and survey interactions are excluded. Density measures variable connectivity, not mechanism count or diversity. It is not applicable when fewer than two variables are present.")
    doc.add_paragraph("Variable sets, pathway depth, and generation settings can affect comparisons across agent types. The table includes every agent, grouped by type and ordered by descending density. Complete recorded settings follow in Section 3.")
    configure_section(doc.add_section(WD_SECTION.NEW_PAGE), True)
    table(doc, DENSITY_COLUMNS, [(r["agent_id"], r["agent_type"], f"{r['density_percent']:.2f}%" if r["density_percent"] is not None else "Not applicable", r["parameters"])
        for r in model["density"]], [.8, 1.1, 1.2, 6.6])
    configure_section(doc.add_section(WD_SECTION.NEW_PAGE))
    figure_number = 0
    def insert_figures(section):
        nonlocal figure_number
        for figure in figures:
            if figure["section"] != section:
                continue
            figure_number += 1
            # Constrain tall 30-agent panels to the printable page height.
            from PIL import Image
            with Image.open(figure["path"]) as image:
                ratio = image.height / image.width
            width = min(7.0, 7.8 / ratio)
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            paragraph.add_run().add_picture(figure["path"], width=Inches(width))
            caption = doc.add_paragraph(f"Figure {figure_number}  {figure['title']}", "Caption")
            caption.paragraph_format.space_after = Pt(12)
    insert_figures("density")
    doc.add_heading("3 Parameters used by agent type", 1)
    for order in model["orders"]:
        doc.add_heading(f"{order['order_id']} {order['agent_type']}", 2)
        doc.add_paragraph(f"Requested agents: {display(order['requested_agents'])}. Produced agents: {order['produced_agents']}. "
                          f"Profile variable counts: {', '.join(map(str, order['variable_counts']))}.")
        focus = order["effective"].get("task") or order["requested"].get("focus_lens")
        doc.add_heading("Focus lens", 3); doc.add_paragraph(display(focus))
        requested_focus = order["requested"].get("focus_lens")
        if requested_focus and requested_focus != focus:
            doc.add_paragraph("Requested focus lens (different from the recorded effective lens above):")
            doc.add_paragraph(display(requested_focus))
        params = [r for r in model["parameters"] if r["order_id"] == order["order_id"]]
        # Request rows only repeat a value when it differs from the effective value.
        effective = {r["parameter"]: r["value"] for r in params if r["scope"] == "effective"}
        aliases = {"max_depth_ceiling": "var_depth", "focus_lens": "task"}
        rows = [(r["scope"].capitalize(), r["parameter"].replace("_", " "), r["value"]) for r in params
                if r["parameter"] not in {"task", "focus_lens", "sampler_variable_names"}
                and (r["scope"] == "effective" or aliases.get(r["parameter"], r["parameter"]) not in effective
                     or effective[aliases.get(r["parameter"], r["parameter"])] != r["value"])]
        table(doc, ["Recorded scope", "Parameter", "Value"], rows or [("", "Parameters", None)], [1.05, 2.65, 3.5])
    doc.add_heading("4 Generation and removal outcomes", 1)
    doc.add_paragraph("Calibration, final review, and variable-group sampling are separate scopes. Their counts are not added together. A pathway count refers to a retained mechanism, including separate mechanisms stored within a higher-order pathway entry.")
    table(doc, ["Order and type", "Entering final review", "Removed", "Retained"],
        [(f"{o['order_id']} {o['agent_type']}", o["metrics"].get("raw_count"), o["metrics"].get("removed_count"), o["retained_pathways"]) for o in model["orders"]], [2.4, 1.6, 1.4, 1.8])
    for order in model["orders"]:
        cal = order["calibration"]
        doc.add_heading(f"{order['order_id']} Calibration", 2)
        table(doc, ["Calibration detail", "Recorded value"], [("Selected agents", cal.get("selected_agent_ids")),
            ("Selected count", cal.get("selected_count")), ("Achieved depth", cal.get("calibrated_depth")),
            ("Stopping reason", cal.get("stop_explanation") or cal.get("stop_reason"))], [2.2, 5])
        calibration_rows = sorted((r for r in model["depths"] if r["order_id"] == order["order_id"]
                                   and r["scope"] == "calibration_algo2_results_by_depth"), key=lambda r: int(r["depth"]))
        doc.add_paragraph("Calibration review counts by depth are separate from the final population review above. They must not be added to final-review removals.")
        table(doc, ["Calibration depth", "Entering review", "Removed", "Retained"],
              [(r["depth"], r.get("raw_count"), r.get("removed_count"), r.get("retained_count")) for r in calibration_rows]
              or [(None, None, None, None)], [1.8, 1.8, 1.8, 1.8])
    insert_figures("outcomes")
    doc.add_heading("5 Sampling and execution diagnostics", 1)
    for order in model["orders"]:
        oid = order["order_id"]
        doc.add_heading(f"{oid} Sampling and execution", 2)
        sampling = [r for r in model["sampling"] if r["order_id"] == oid]
        table(doc, ["Depth", "Candidate groups", "Selected groups", "Not selected", "Overlap before", "Overlap after"],
            [(r["depth"], r.get("candidate_count"), r.get("selected_count"), r.get("removed_count"), r.get("initial_average_overlap"), r.get("final_average_overlap")) for r in sampling]
            or [(None, None, None, None, None, None)], [.7, 1.3, 1.3, 1.3, 1.3, 1.3])
        coverage = [r for r in model["coverage"] if r["order_id"] == oid]
        if coverage:
            depths = sorted({int(r["depth"]) for r in coverage})
            table(doc, ["Depth", "Variables covered", "Total variables", "Coverage (%)"],
                [(depth, sum(r["selected_group_frequency"] > 0 for r in coverage if int(r["depth"]) == depth),
                  sum(int(r["depth"]) == depth for r in coverage),
                  100 * sum(r["selected_group_frequency"] > 0 for r in coverage if int(r["depth"]) == depth) / sum(int(r["depth"]) == depth for r in coverage)) for depth in depths], [1, 2, 2, 2.2])
        else:
            doc.add_paragraph("Variable coverage: Not recorded.")
        metrics = order["metrics"]
        telemetry = [(k.replace("_", " ").capitalize(), v) for k, v in metrics.items()
                     if not isinstance(v, (dict, list)) and any(term in k for term in ("pair_count", "classifier_", "evaluated", "inferred", "pruned", "duration", "elapsed", "retry", "retries"))]
        table(doc, ["Execution detail", "Recorded value"], [("Created", timestamp(order["metadata"].get("created_at"))),
            ("Completed", timestamp(order["metadata"].get("updated_at"))),
            ("Retries", metrics.get("retry_count")), *telemetry, *order["audit_counts"].items()], [4.5, 2.7])
    insert_figures("sampling")
    doc.add_heading("Files and historical data gaps", 2)
    doc.add_paragraph("agent_density.csv contains the four-column comparison with unrounded numeric density. density_components.csv provides its numerator and denominator. request_parameters.csv contains all recorded requested and effective settings. The original pathway and simulation-ready CSVs are in results. Detailed review records and comparisons are in audit; saved source bundles are in source; execution records are in logs. The README describes count scopes and the checksum manifest identifies every packaged file.")
    for gap in dict.fromkeys(model["gaps"]):
        doc.add_paragraph(gap)
    if not model["gaps"]:
        doc.add_paragraph("No missing source artifacts were detected for this report.")
    doc.add_paragraph("Only recorded information is reported. Missing token usage, costs, and timing details are not estimated.")
    doc.save(output)
