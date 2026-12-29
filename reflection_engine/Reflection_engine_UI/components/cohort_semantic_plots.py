"""Deterministic semantic plot projections for selected Cohort Results scopes."""

from __future__ import annotations

import html
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import plotly.graph_objects as go

from reflection_engine.Reflection_engine_UI.components.measurement_view import (
    MeasurementViewIndex,
)


BLUE = "#83C3FF"
ORANGE = "#F59A56"
GREEN = "#74D58B"
PINK = "#F08FC0"
TEAL = "#5ACBC2"
FOREGROUND = "#F5F5F5"
MUTED = "#A3A3A3"
BORDER = "#262626"
PLOT_BASE = "#181818"
PLOT_NEUTRAL = "#242424"
PANEL_WIDTH = 640
PANEL_HEIGHT = 620
DIRECTIONS = ("positive", "negative", "mixed")


class CohortSemanticPlotError(ValueError):
    """Raised when a selected-cohort semantic projection is inconsistent."""


@dataclass(frozen=True)
class ActionSpaceProjection:
    action_space_id: str
    axis_label: str
    hover_label: str
    observation_count: int


@dataclass(frozen=True)
class CategoryProjection:
    highlevel_id: str
    label: str
    code: str
    observation_count: int
    prevalence_percent: float
    signal_count: int
    positive_count: int
    negative_count: int
    mixed_count: int
    direction_entropy: float
    prevalence_by_action_space: tuple[float, ...]
    presence_count_by_action_space: tuple[int, ...]

    @property
    def direction_counts(self) -> tuple[int, int, int]:
        return self.positive_count, self.negative_count, self.mixed_count


@dataclass(frozen=True)
class CohortSemanticProjection:
    agent_type_id: str
    cohort_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    action_spaces: tuple[ActionSpaceProjection, ...]
    categories: tuple[CategoryProjection, ...]
    phi_matrix: tuple[tuple[float | None, ...], ...]

    @property
    def observation_count(self) -> int:
        return len(self.observation_ids)

    @property
    def cohort_count(self) -> int:
        return len(self.cohort_ids)


def _rows(value: Any, label: str) -> tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise CohortSemanticPlotError(f"{label} must be an array")
    rows = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise CohortSemanticPlotError(f"{label}[{index}] must be an object")
        rows.append(row)
    return tuple(rows)


def _wrap_axis_label(parts: Sequence[str], *, maximum: int = 18) -> str:
    escaped = [html.escape(str(part), quote=False) for part in parts if str(part)]
    if not escaped:
        return "Unknown"
    lines: list[str] = []
    current = ""
    for part in escaped:
        candidate = f"{current} / {part}" if current else part
        if current and len(candidate) > maximum:
            lines.append(f"{current} /")
            current = part
        else:
            current = candidate
    if current:
        lines.append(current)
    return "<br>".join(lines)


def _action_space_projection(
    measurement: Mapping[str, Any],
    action_space_id: str,
    observation_count: int,
) -> ActionSpaceProjection:
    catalogues = measurement.get("identity_catalogues")
    catalog = (
        catalogues.get("action_space_catalog")
        if isinstance(catalogues, Mapping)
        else None
    )
    raw = catalog.get(action_space_id) if isinstance(catalog, Mapping) else None
    options = raw.get("options") if isinstance(raw, Mapping) else None
    option_rows = _rows(options, "action-space options")
    keys = [str(row.get("key") or "").strip() for row in option_rows]
    keys = [key for key in keys if key]
    hover_parts = []
    for row in option_rows:
        key = str(row.get("key") or "").strip()
        label = str(row.get("label") or key).strip()
        if key:
            hover_parts.append(f"{key} — {label}" if label != key else key)
    axis_label = _wrap_axis_label(keys or [action_space_id])
    hover_label = "<br>".join(html.escape(item) for item in hover_parts)
    if not hover_label:
        hover_label = html.escape(action_space_id)
    return ActionSpaceProjection(
        action_space_id=action_space_id,
        axis_label=axis_label,
        hover_label=hover_label,
        observation_count=observation_count,
    )


def direction_entropy(counts: Sequence[int]) -> float:
    """Return Shannon entropy in bits for non-negative direction counts."""

    normalized = []
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise CohortSemanticPlotError(
                "direction counts must be non-negative integers"
            )
        normalized.append(count)
    total = sum(normalized)
    if total == 0:
        return 0.0
    return -sum(
        (count / total) * math.log2(count / total)
        for count in normalized
        if count
    )


def _phi(left: set[str], right: set[str], population: set[str]) -> float | None:
    both = len(left & right)
    left_only = len(left - right)
    right_only = len(right - left)
    neither = len(population) - both - left_only - right_only
    denominator = math.sqrt(
        (both + left_only)
        * (right_only + neither)
        * (both + right_only)
        * (left_only + neither)
    )
    if denominator == 0:
        return None
    return (both * neither - left_only * right_only) / denominator


def build_cohort_semantic_projection(
    measurement: Mapping[str, Any],
    selected_cohort_ids: Sequence[str],
    *,
    agent_type_id: str,
    index: MeasurementViewIndex,
) -> CohortSemanticProjection:
    """Project all unique observations in the selected type-local cohorts."""

    if not isinstance(measurement, Mapping):
        raise CohortSemanticPlotError("measurement must be an object")
    if not isinstance(index, MeasurementViewIndex):
        raise CohortSemanticPlotError("a measurement view index is required")
    expected_hash = str(measurement.get("measurement_sha256") or "")
    indexed_hash = str(index.measurement.get("measurement_sha256") or "")
    if expected_hash and indexed_hash and expected_hash != indexed_hash:
        raise CohortSemanticPlotError("measurement and index identities differ")
    normalized_type = str(agent_type_id or "").strip()
    if not normalized_type:
        raise CohortSemanticPlotError("agent_type_id is required")

    cohort_ids = tuple(
        sorted({str(value) for value in selected_cohort_ids if str(value)})
    )
    if not cohort_ids:
        raise CohortSemanticPlotError("at least one cohort is required")
    observation_ids: set[str] = set()
    for cohort_id in cohort_ids:
        slots = index.cohort_slots_by_id.get(cohort_id)
        if slots is None:
            raise CohortSemanticPlotError(f"unknown cohort {cohort_id!r}")
        observation_ids.update(str(row["observation_id"]) for row in slots)
    if not observation_ids:
        raise CohortSemanticPlotError("selected cohorts contain no observations")

    observations: dict[str, Mapping[str, Any]] = {}
    profiles = index.profiles_by_observation
    action_space_ids: dict[str, str] = {}
    for observation_id in sorted(observation_ids):
        observation = index.observations_by_id.get(observation_id)
        if observation is None:
            raise CohortSemanticPlotError("cohort refers to a missing observation")
        if str(observation.get("agent_type_id") or "") != normalized_type:
            raise CohortSemanticPlotError("selected cohorts cross Agent-type boundaries")
        profile = profiles.get(observation_id)
        if profile is None or str(profile.get("profile_status") or "") != "frozen":
            raise CohortSemanticPlotError("cohort observation has no frozen profile")
        action = observation.get("realised_action")
        if not isinstance(action, Mapping):
            raise CohortSemanticPlotError("cohort observation has no realised action")
        action_space_id = str(action.get("action_space_id") or "").strip()
        if not action_space_id:
            raise CohortSemanticPlotError("cohort observation has no action space")
        observations[observation_id] = observation
        action_space_ids[observation_id] = action_space_id

    category_rows = [
        row
        for row in index.tables.get("high_level_category_table", ())
        if str(row.get("agent_type_id") or "") == normalized_type
    ]
    category_labels: dict[str, str] = {}
    for row in category_rows:
        highlevel_id = str(row.get("highlevel_id") or row.get("category_id") or "")
        if not highlevel_id:
            raise CohortSemanticPlotError("high-level category identity is missing")
        if highlevel_id in category_labels:
            raise CohortSemanticPlotError("duplicate high-level category identity")
        category_labels[highlevel_id] = str(
            row.get("highlevel_label") or row.get("label") or highlevel_id
        )
    if not category_labels:
        raise CohortSemanticPlotError("Agent type has no high-level categories")

    present_by_category: dict[str, set[str]] = {
        highlevel_id: set() for highlevel_id in category_labels
    }
    for row in index.tables.get("category_presence_table", ()):
        observation_id = str(row.get("observation_id") or "")
        highlevel_id = str(row.get("highlevel_id") or "")
        if observation_id not in observations or highlevel_id not in category_labels:
            continue
        if str(row.get("agent_type_id") or "") != normalized_type:
            raise CohortSemanticPlotError("category presence crosses Agent types")
        if row.get("category_present") is True:
            present_by_category[highlevel_id].add(observation_id)

    direction_by_category: dict[str, Counter[str]] = {
        highlevel_id: Counter() for highlevel_id in category_labels
    }
    seen_mappings: dict[tuple[str, str, str], str] = {}
    for row in index.tables.get("low_to_high_mapping_table", ()):
        observation_id = str(row.get("observation_id") or "")
        highlevel_id = str(row.get("highlevel_id") or "")
        if observation_id not in observations or highlevel_id not in category_labels:
            continue
        if str(row.get("agent_type_id") or "") != normalized_type:
            raise CohortSemanticPlotError("semantic mapping crosses Agent types")
        signal_id = str(row.get("signal_id") or "").strip()
        direction = str(row.get("direction") or "").strip().casefold()
        if not signal_id or direction not in DIRECTIONS:
            raise CohortSemanticPlotError("semantic mapping is incomplete")
        mapping_key = observation_id, signal_id, highlevel_id
        if mapping_key in seen_mappings:
            if seen_mappings[mapping_key] != direction:
                raise CohortSemanticPlotError(
                    "duplicate semantic mapping has conflicting directions"
                )
            continue
        seen_mappings[mapping_key] = direction
        direction_by_category[highlevel_id][direction] += 1

    observations_by_space: dict[str, set[str]] = defaultdict(set)
    for observation_id, action_space_id in action_space_ids.items():
        observations_by_space[action_space_id].add(observation_id)
    action_spaces = tuple(
        _action_space_projection(measurement, action_space_id, len(ids))
        for action_space_id, ids in sorted(
            observations_by_space.items(), key=lambda item: item[0]
        )
    )

    provisional = []
    population_size = len(observations)
    for highlevel_id, label in category_labels.items():
        present = present_by_category[highlevel_id]
        counts = direction_by_category[highlevel_id]
        presence_by_space = tuple(
            len(present & observations_by_space[space.action_space_id])
            for space in action_spaces
        )
        prevalence_by_space = tuple(
            count / action_spaces[index_].observation_count * 100.0
            for index_, count in enumerate(presence_by_space)
        )
        direction_counts = tuple(int(counts[name]) for name in DIRECTIONS)
        provisional.append(
            {
                "highlevel_id": highlevel_id,
                "label": label,
                "observation_count": len(present),
                "prevalence_percent": len(present) / population_size * 100.0,
                "signal_count": sum(direction_counts),
                "direction_counts": direction_counts,
                "direction_entropy": direction_entropy(direction_counts),
                "prevalence_by_action_space": prevalence_by_space,
                "presence_count_by_action_space": presence_by_space,
            }
        )
    provisional.sort(
        key=lambda row: (
            -int(row["observation_count"]),
            str(row["label"]).casefold(),
            str(row["label"]),
            str(row["highlevel_id"]),
        )
    )
    categories = tuple(
        CategoryProjection(
            highlevel_id=str(row["highlevel_id"]),
            label=str(row["label"]),
            code=f"C{index_ + 1}",
            observation_count=int(row["observation_count"]),
            prevalence_percent=float(row["prevalence_percent"]),
            signal_count=int(row["signal_count"]),
            positive_count=int(row["direction_counts"][0]),
            negative_count=int(row["direction_counts"][1]),
            mixed_count=int(row["direction_counts"][2]),
            direction_entropy=float(row["direction_entropy"]),
            prevalence_by_action_space=tuple(row["prevalence_by_action_space"]),
            presence_count_by_action_space=tuple(
                row["presence_count_by_action_space"]
            ),
        )
        for index_, row in enumerate(provisional)
    )
    population = set(observations)
    phi_matrix = tuple(
        tuple(
            _phi(
                present_by_category[left.highlevel_id],
                present_by_category[right.highlevel_id],
                population,
            )
            for right in categories
        )
        for left in categories
    )
    return CohortSemanticProjection(
        agent_type_id=normalized_type,
        cohort_ids=cohort_ids,
        observation_ids=tuple(sorted(observations)),
        action_spaces=action_spaces,
        categories=categories,
        phi_matrix=phi_matrix,
    )


def default_highlight_category(projection: CohortSemanticProjection) -> str:
    variable = [
        category
        for category in projection.categories
        if 0 < category.observation_count < projection.observation_count
    ]
    candidates = variable or list(projection.categories)
    if not candidates:
        raise CohortSemanticPlotError("semantic projection has no categories")
    return sorted(
        candidates,
        key=lambda category: (
            -category.observation_count,
            category.label.casefold(),
            category.label,
            category.highlevel_id,
        ),
    )[0].highlevel_id


def category_by_id(
    projection: CohortSemanticProjection, highlevel_id: str
) -> CategoryProjection:
    for category in projection.categories:
        if category.highlevel_id == highlevel_id:
            return category
    raise CohortSemanticPlotError(f"unknown highlighted category {highlevel_id!r}")


def _base_layout(title: str, *, height: int = PANEL_HEIGHT) -> dict[str, Any]:
    return {
        "title": {"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 17}},
        "height": height,
        "margin": {"l": 185, "r": 30, "t": 62, "b": 82},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": PLOT_BASE,
        "font": {"color": FOREGROUND, "family": "Inter, Arial, sans-serif"},
        "hoverlabel": {
            "bgcolor": "#0A0A0A",
            "bordercolor": BORDER,
            "font": {"color": FOREGROUND},
        },
        "showlegend": False,
    }


def _empty_figure(title: str, message: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(**_base_layout(title, height=420))
    figure.add_annotation(
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        text=message,
        showarrow=False,
        font={"color": MUTED, "size": 14},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def _highlight_shape(index_: int, *, vertical: bool = False) -> dict[str, Any]:
    if vertical:
        return {
            "type": "rect",
            "xref": "x",
            "yref": "paper",
            "x0": index_ - 0.5,
            "x1": index_ + 0.5,
            "y0": 0,
            "y1": 1,
            "line": {"color": FOREGROUND, "width": 2},
            "fillcolor": "rgba(0,0,0,0)",
            "layer": "above",
        }
    return {
        "type": "rect",
        "xref": "paper",
        "yref": "y",
        "x0": 0,
        "x1": 1,
        "y0": index_ - 0.5,
        "y1": index_ + 0.5,
        "line": {"color": FOREGROUND, "width": 2},
        "fillcolor": "rgba(0,0,0,0)",
        "layer": "above",
    }


def build_prevalence_figure(
    projection: CohortSemanticProjection, highlighted_id: str
) -> go.Figure:
    highlighted = category_by_id(projection, highlighted_id)
    x_values = list(range(len(projection.action_spaces)))
    y_values = list(range(len(projection.categories)))
    z = [list(category.prevalence_by_action_space) for category in projection.categories]
    text = [[f"{value:.0f}%" for value in row] for row in z]
    customdata = [
        [
            [
                category.label,
                space.hover_label,
                category.presence_count_by_action_space[column],
                space.observation_count,
            ]
            for column, space in enumerate(projection.action_spaces)
        ]
        for category in projection.categories
    ]
    figure = go.Figure(
        go.Heatmap(
            x=x_values,
            y=y_values,
            z=z,
            zmin=0,
            zmax=100,
            colorscale=[[0, PLOT_BASE], [1, BLUE]],
            text=text,
            texttemplate="%{text}",
            textfont={"color": FOREGROUND, "size": 11},
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                "%{customdata[2]} of %{customdata[3]} observations"
                "<br>%{z:.1f}% present<extra></extra>"
            ),
            colorbar={"title": "%", "tickfont": {"color": MUTED}},
            xgap=3,
            ygap=2,
        )
    )
    layout = _base_layout("Category prevalence by action space")
    layout["shapes"] = [
        _highlight_shape(projection.categories.index(highlighted))
    ]
    figure.update_layout(**layout)
    figure.update_xaxes(
        tickmode="array",
        tickvals=x_values,
        ticktext=[space.axis_label for space in projection.action_spaces],
        title="Action space",
        side="top",
        tickfont={"color": FOREGROUND, "size": 11},
        gridcolor=BORDER,
        zeroline=False,
    )
    figure.update_yaxes(
        tickmode="array",
        tickvals=y_values,
        ticktext=[category.label for category in projection.categories],
        title="High-level category",
        autorange="reversed",
        tickfont={"color": FOREGROUND, "size": 11},
        gridcolor=BORDER,
        zeroline=False,
    )
    return figure


def build_direction_figure(
    projection: CohortSemanticProjection, highlighted_id: str
) -> go.Figure:
    if not any(category.signal_count for category in projection.categories):
        return _empty_figure(
            "Semantic direction composition",
            "No mapped signal data for these cohorts",
        )
    highlighted = category_by_id(projection, highlighted_id)
    y_values = list(range(len(projection.categories)))
    figure = go.Figure()
    for direction, color, index_ in zip(DIRECTIONS, (BLUE, ORANGE, GREEN), range(3)):
        values = []
        counts = []
        totals = []
        for category in projection.categories:
            total = category.signal_count
            count = category.direction_counts[index_]
            values.append(count / total * 100.0 if total else 0.0)
            counts.append(count)
            totals.append(total)
        figure.add_trace(
            go.Bar(
                name=direction.title(),
                orientation="h",
                y=y_values,
                x=values,
                marker={"color": color},
                customdata=list(zip(counts, totals)),
                hovertemplate=(
                    f"<b>{direction.title()}</b><br>"
                    "%{customdata[0]} of %{customdata[1]} mapped signals"
                    "<br>%{x:.1f}%<extra></extra>"
                ),
            )
        )
    layout = _base_layout("Semantic direction composition")
    layout.update(
        {
            "barmode": "stack",
            "showlegend": True,
            "legend": {
                "orientation": "h",
                "x": 0,
                "y": 1.08,
                "font": {"color": FOREGROUND},
            },
            "shapes": [
                _highlight_shape(projection.categories.index(highlighted))
            ],
        }
    )
    figure.update_layout(**layout)
    figure.update_xaxes(
        range=[0, 100],
        ticksuffix="%",
        title="Share of mapped atomic signals",
        gridcolor=BORDER,
        zeroline=False,
    )
    figure.update_yaxes(
        tickmode="array",
        tickvals=y_values,
        ticktext=[category.label for category in projection.categories],
        title="High-level category",
        autorange="reversed",
        tickfont={"size": 11},
        gridcolor=BORDER,
        zeroline=False,
    )
    return figure


def build_cooccurrence_figure(
    projection: CohortSemanticProjection, highlighted_id: str
) -> go.Figure:
    if not any(
        value is not None for row in projection.phi_matrix for value in row
    ):
        return _empty_figure(
            "Category co-occurrence", "Not enough category variation"
        )
    highlighted = category_by_id(projection, highlighted_id)
    values = list(range(len(projection.categories)))
    z = [
        [0.0 if value is None else value for value in row]
        for row in projection.phi_matrix
    ]
    show_numeric_labels = len(projection.categories) <= 12
    text = [
        [
            "N/A"
            if value is None
            else f"{value:.2f}"
            if show_numeric_labels
            else ""
            for value in row
        ]
        for row in projection.phi_matrix
    ]
    customdata = [
        [
            [
                left.label,
                right.label,
                "Undefined" if projection.phi_matrix[i][j] is None else f"{projection.phi_matrix[i][j]:.3f}",
            ]
            for j, right in enumerate(projection.categories)
        ]
        for i, left in enumerate(projection.categories)
    ]
    figure = go.Figure(
        go.Heatmap(
            x=values,
            y=values,
            z=z,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[[0, ORANGE], [0.5, PLOT_NEUTRAL], [1, BLUE]],
            text=text,
            texttemplate="%{text}",
            textfont={"color": FOREGROUND, "size": 9},
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>%{customdata[1]}"
                "<br>Phi: %{customdata[2]}<extra></extra>"
            ),
            colorbar={"title": "Phi", "tickfont": {"color": MUTED}},
            xgap=1,
            ygap=1,
        )
    )
    selected_index = projection.categories.index(highlighted)
    layout = _base_layout("Category co-occurrence")
    layout["margin"] = {"l": 185, "r": 45, "t": 68, "b": 100}
    layout["shapes"] = [
        _highlight_shape(selected_index),
        _highlight_shape(selected_index, vertical=True),
    ]
    figure.update_layout(**layout)
    figure.update_xaxes(
        tickmode="array",
        tickvals=values,
        ticktext=[category.code for category in projection.categories],
        title="Category code",
        side="top",
        gridcolor=BORDER,
        zeroline=False,
    )
    figure.update_yaxes(
        tickmode="array",
        tickvals=values,
        ticktext=[category.label for category in projection.categories],
        title="High-level category",
        autorange="reversed",
        tickfont={"size": 11},
        gridcolor=BORDER,
        zeroline=False,
    )
    return figure


def build_footprint_figure(
    projection: CohortSemanticProjection, highlighted_id: str
) -> go.Figure:
    if not any(category.signal_count for category in projection.categories):
        return _empty_figure(
            "Semantic footprint", "No mapped signal data for these cohorts"
        )
    highlighted = category_by_id(projection, highlighted_id)
    maximum_support = max(category.signal_count for category in projection.categories)
    sizeref = 2.0 * maximum_support / (42.0**2) if maximum_support else 1.0
    ordinary = [
        category
        for category in projection.categories
        if category.highlevel_id != highlighted_id and category.signal_count > 0
    ]
    figure = go.Figure()
    if ordinary:
        figure.add_trace(
            go.Scatter(
                x=[category.prevalence_percent for category in ordinary],
                y=[category.direction_entropy for category in ordinary],
                mode="markers",
                marker={
                    "color": PINK,
                    "opacity": 0.72,
                    "size": [category.signal_count for category in ordinary],
                    "sizemode": "area",
                    "sizeref": sizeref,
                    "sizemin": 6,
                    "line": {"color": BORDER, "width": 1},
                },
                customdata=[
                    [
                        category.label,
                        category.observation_count,
                        projection.observation_count,
                        category.signal_count,
                    ]
                    for category in ordinary
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "%{customdata[1]} of %{customdata[2]} observations"
                    "<br>%{x:.1f}% prevalence"
                    "<br>%{y:.2f} bits direction entropy"
                    "<br>%{customdata[3]} mapped signals<extra></extra>"
                ),
                showlegend=False,
            )
        )
    if highlighted.signal_count > 0:
        figure.add_trace(
            go.Scatter(
                x=[highlighted.prevalence_percent],
                y=[highlighted.direction_entropy],
                mode="markers+text",
                text=[highlighted.label],
                textposition="top center",
                textfont={"color": FOREGROUND, "size": 11},
                marker={
                    "color": TEAL,
                    "size": [highlighted.signal_count],
                    "sizemode": "area",
                    "sizeref": sizeref,
                    "sizemin": 9,
                    "line": {"color": FOREGROUND, "width": 2},
                },
                customdata=[
                    [
                        highlighted.label,
                        highlighted.observation_count,
                        projection.observation_count,
                        highlighted.signal_count,
                    ]
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "%{customdata[1]} of %{customdata[2]} observations"
                    "<br>%{x:.1f}% prevalence"
                    "<br>%{y:.2f} bits direction entropy"
                    "<br>%{customdata[3]} mapped signals<extra></extra>"
                ),
                showlegend=False,
            )
        )
    else:
        figure.add_annotation(
            x=highlighted.prevalence_percent,
            y=0,
            text=f"{html.escape(highlighted.label)} · no mapped signals",
            showarrow=False,
            font={"color": TEAL, "size": 11},
            bgcolor="#050505",
            bordercolor=FOREGROUND,
            borderwidth=1,
        )
    layout = _base_layout("Semantic footprint")
    layout["margin"] = {"l": 75, "r": 35, "t": 62, "b": 72}
    figure.update_layout(**layout)
    figure.update_xaxes(
        range=[0, 105],
        ticksuffix="%",
        title="Observation prevalence",
        gridcolor=BORDER,
        zeroline=False,
    )
    upper_entropy = max(
        math.log2(3),
        max(category.direction_entropy for category in projection.categories) * 1.08,
    )
    figure.update_yaxes(
        range=[0, upper_entropy],
        title="Direction entropy (bits)",
        gridcolor=BORDER,
        zeroline=False,
    )
    return figure


__all__ = [
    "CohortSemanticPlotError",
    "CohortSemanticProjection",
    "PANEL_WIDTH",
    "build_cohort_semantic_projection",
    "build_cooccurrence_figure",
    "build_direction_figure",
    "build_footprint_figure",
    "build_prevalence_figure",
    "category_by_id",
    "default_highlight_category",
    "direction_entropy",
]
