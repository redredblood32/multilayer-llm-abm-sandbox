"""Compact, non-persistent feedback helpers for the Pathway Builder UI."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class PathwayStatus:
    """One badge and its optional explanatory detail."""

    label: str
    color: str
    icon: str
    detail: str = ""
    ready: bool = False


@dataclass(frozen=True)
class PathwayTerminalCopy:
    """Safe terminal copy for the existing Pathway progress card."""

    state: str
    label: str
    description: str


def render_status_badge(status: PathwayStatus) -> None:
    """Render one compact status without a persistent alert component."""
    st.badge(status.label, color=status.color, icon=status.icon)
    if status.detail:
        st.caption(status.detail)


def show_success_toast(
    message: str,
    *,
    icon: str = ":material/check_circle:",
) -> None:
    """Show one short confirmation that does not compete with page content."""
    st.toast(str(message), icon=icon, duration=2)


def pathway_run_readiness_status(
    *,
    project_ready: bool,
    generation_model_ready: bool,
    embedding_ready: bool,
    similarity_model_ready: bool,
    population_ready: bool,
    canonical_manifest_ready: bool,
    coverage_ready: bool,
    thresholds_valid: bool,
) -> PathwayStatus:
    """Return the deterministic, user-facing Pathway run readiness state."""
    blockers: list[str] = []
    checks = (
        (project_ready, "open a project"),
        (generation_model_ready, "lock the Pathway generation model"),
        (embedding_ready, "configure the embedding backend"),
        (similarity_model_ready, "lock the similarity review model"),
        (population_ready, "load a profile population"),
        (canonical_manifest_ready, "use a canonical Profile Builder manifest"),
        (coverage_ready, "configure every detected agent type"),
        (thresholds_valid, "correct the similarity thresholds"),
    )
    for available, instruction in checks:
        if not available:
            blockers.append(instruction)

    if not blockers:
        return PathwayStatus(
            label="Ready to run",
            color="green",
            icon=":material/check_circle:",
            detail="Project, models, population, and pathway configurations are ready.",
            ready=True,
        )
    return PathwayStatus(
        label="Run blocked",
        color="orange",
        icon=":material/lock:",
        detail="Complete: " + " · ".join(blockers),
        ready=False,
    )


def pathway_terminal_copy(
    *,
    has_error: bool,
    failure_kind: str = "",
    cancelled: bool = False,
    complete: bool = False,
    status_text: str = "",
) -> PathwayTerminalCopy | None:
    """Return concise terminal copy without exposing raw failure details."""
    if has_error:
        if str(failure_kind).strip().lower() == "publication":
            return PathwayTerminalCopy(
                state="error",
                label="Pathway results built but could not be saved",
                description=(
                    "The Pathway outputs were built, but project publication "
                    "failed. Review project storage and retry publication."
                ),
            )
        return PathwayTerminalCopy(
            state="error",
            label="Memory-pathway run stopped",
            description=(
                "The run stopped before completion. Review the saved diagnostics "
                "and continue from the latest checkpoint."
            ),
        )
    if cancelled:
        return PathwayTerminalCopy(
            state="cancelled",
            label="Memory-pathway run cancelled",
            description=str(status_text or "The run was cancelled."),
        )
    if complete:
        return PathwayTerminalCopy(
            state="success",
            label="Memory-pathway run complete",
            description=str(
                status_text or "All memory-pathway outputs were saved."
            ),
        )
    return None


__all__ = [
    "PathwayStatus",
    "PathwayTerminalCopy",
    "pathway_run_readiness_status",
    "pathway_terminal_copy",
    "render_status_badge",
    "show_success_toast",
]
