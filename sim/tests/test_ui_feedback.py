from __future__ import annotations

import contextlib

import pytest

from simulation_engine.interface_designs import ui_feedback


class _StreamlitStub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def badge(self, label: str, *, color: str) -> None:
        self.calls.append(("badge", (label, color)))

    def caption(self, message: str) -> None:
        self.calls.append(("caption", message))

    def warning(self, message: str) -> None:
        self.calls.append(("warning", message))

    def error(self, message: str) -> None:
        self.calls.append(("error", message))

    def expander(self, label: str, *, expanded: bool):
        self.calls.append(("expander", (label, expanded)))
        return contextlib.nullcontext()

    def json(self, payload: object) -> None:
        self.calls.append(("json", payload))

    def toast(self, message: str, *, icon: str) -> None:
        self.calls.append(("toast", (message, icon)))


@pytest.fixture
def streamlit_stub(monkeypatch: pytest.MonkeyPatch) -> _StreamlitStub:
    stub = _StreamlitStub()
    monkeypatch.setattr(ui_feedback, "st", stub)
    return stub


def test_compact_items_caps_and_deduplicates_primary_copy() -> None:
    assert ui_feedback.compact_items(
        ["agent-1", "agent-2", "agent-2", "agent-3", "agent-4"],
        limit=3,
    ) == "agent-1, agent-2, agent-3 · +1 more"


def test_metrics_line_omits_empty_parts() -> None:
    assert ui_feedback.metrics_line("4 layers", "", None, "18 agents") == (
        "4 layers · 18 agents"
    )


def test_prerequisite_and_locked_state_use_badges(
    streamlit_stub: _StreamlitStub,
) -> None:
    ui_feedback.render_prerequisite(
        "ABM Design",
        "Lock ABM Design to continue.",
    )
    ui_feedback.render_locked_summary("3 rules · 2 agent types")

    assert streamlit_stub.calls == [
        ("badge", ("Waiting for ABM Design", "gray")),
        ("caption", "Lock ABM Design to continue."),
        ("badge", ("Locked", "green")),
        ("caption", "3 rules · 2 agent types"),
    ]


def test_issue_renders_exactly_one_selected_alert(
    streamlit_stub: _StreamlitStub,
) -> None:
    ui_feedback.render_issue(
        "warning",
        "Animation unavailable",
        "The spread result is ready.",
    )
    ui_feedback.render_issue(
        "error",
        "Simulation stopped",
        "Review the locked settings and try again.",
    )

    assert [kind for kind, _value in streamlit_stub.calls] == [
        "warning",
        "error",
    ]
    assert "Animation unavailable" in streamlit_stub.calls[0][1]
    assert "Simulation stopped" in streamlit_stub.calls[1][1]


@pytest.mark.parametrize(
    "unsafe_copy",
    [
        "ValueError: raw failure",
        "/Users/example/project/artifact.json",
        "Last run 2026-08-04T16:03:14",
        "Affected agents: ['agent-1', 'agent-2']",
    ],
)
def test_primary_feedback_rejects_technical_copy(
    streamlit_stub: _StreamlitStub,
    unsafe_copy: str,
) -> None:
    with pytest.raises(ValueError, match="unsafe technical detail"):
        ui_feedback.render_issue(
            "error",
            "Action failed",
            unsafe_copy,
        )
    assert streamlit_stub.calls == []


def test_json_details_are_closed_and_success_is_transient(
    streamlit_stub: _StreamlitStub,
) -> None:
    payload = {"rules": [{"id": "rule-1"}]}
    ui_feedback.render_json_details("View locked configuration", payload)
    ui_feedback.toast_success("Simulation artifact saved.")

    assert streamlit_stub.calls == [
        ("expander", ("View locked configuration", False)),
        ("json", payload),
        (
            "toast",
            ("Simulation artifact saved.", ":material/check_circle:"),
        ),
    ]
