"""Sparse handoffs must remain usable independently of Plane data."""
import json
from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest
from dashboard import render_dashboard
from dashboard.data import availability
from dashboard.emergence import loader, cohorts
from dashboard.views.evidence import _path


def available_views(app):
    if app.tabs:
        return [tab.label for tab in app.tabs]
    return next(widget.options for widget in app.radio if widget.label == 'View')


def partial():
    return {
        "schema": "reflection_run_artifact",
        "measurement": {
            "run_id": "partial",
            "agent_types": [{"agent_type_id": "citizen", "agent_type": "Citizen"}],
            "observations": [{
                "observation_id": "answer-1", "agent_id": "agent-1", "agent_type_id": "citizen",
                "context": {"decision_point": 0, "task_id": "task", "task_title": "Question"},
                "surfaced_response": "A recorded answer", "responder": {"story": "A recorded story"}
            }],
        }
    }


class HandoffTests(unittest.TestCase):
    def test_optional_agent_sections(self):
        base = dict(agent="agent-1", steps=[], answer="", story="")
        self.assertNotIn("<details", _path(base))
        story = _path(base | {"story": "story"})
        self.assertIn(">Story<", story)
        self.assertNotIn(">Answer<", story)
        step = dict(family="", stage="", text="evidence", why="")
        reasoning = _path(base | {"steps": [step]})
        self.assertIn("evidence", reasoning)
        self.assertNotIn("class=\"ans\"", reasoning)
        both = _path(base | {"story": "story", "answer": "answer", "steps": [step]})
        self.assertIn(">Story<", both)
        self.assertIn(">Answer<", both)
        self.assertEqual(_path(base | {"story": "same", "answer": "same"}).count("same"), 1)

    def test_partial_load_and_public_host(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "partial.json"
            path.write_text(json.dumps(partial()))
            run, inputs = loader.load(path), cohorts.load(path)
            caps = availability(run, inputs, "citizen")
            self.assertFalse(caps["plane"])
            self.assertFalse(caps["correlations"])
            self.assertEqual(inputs.answers["answer-1"]["story"], "A recorded story")
            app = AppTest.from_string(
                "from pathlib import Path\nfrom dashboard import render_dashboard\n"
                f"render_dashboard(Path({str(path)!r}))"
            ).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(available_views(app), ["Cohorts"])
            self.assertNotIn("Contacted before deciding", [p.label for p in app.multiselect])

    def test_corrupt_mapping_still_rejected(self):
        payload = partial()
        payload["measurement"]["tables"] = {"low_to_high_mapping_table": [{
            "observation_id": "missing", "signal_id": "s", "highlevel_id": "h",
            "inventory_id": "i", "agent_type_id": "citizen", "low_level_label": "label",
            "evidence_ref_id": "e", "direction": "positive"
        }]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corrupt.json"
            path.write_text(json.dumps(payload))
            with self.assertRaises(loader.DataError):
                loader.load(path)

    def test_labelled_handoff_without_catalogue_or_story(self):
        source = Path(__file__).parent.parent / "fixtures/tiny_artifact.json"
        payload = json.loads(source.read_text())
        payload["measurement"].get("provenance", {}).pop("evidence_catalog_table", None)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labelled.json"
            path.write_text(json.dumps(payload))
            run, inputs = loader.load(path), cohorts.load(path)
            kind = next(iter(run.types))
            caps = availability(run, inputs, kind)
            self.assertTrue(caps["correlations"])
            self.assertFalse(caps["origins"])
            app = AppTest.from_string(
                "from pathlib import Path\nfrom dashboard import render_dashboard\n"
                f"render_dashboard(Path({str(path)!r}))"
            ).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("Label correlations", available_views(app))

    def test_timeline_request_survives_unchanged_plane_echo(self):
        app = AppTest.from_string(
            "from types import SimpleNamespace\n"
            "from dashboard.selection import shared\n"
            "scope = SimpleNamespace(steps=[0, 1])\n"
            "payload = {'payload_id': 'run', 'series': {}}\n"
            "plane = {'payload_id': 'run', 't': 1}\n"
            "request = {'payload_id': 'run', 'seq': 'click', 'step': 0}\n"
            "assert shared(plane, payload, scope, request)[1] == 0\n"
            "assert shared(plane, payload, scope, request)[1] == 0\n"
            "assert shared({'payload_id': 'run', 't': 0}, payload, scope, request)[1] == 0\n"
            "assert shared(plane, payload, scope, request)[1] == 1\n"
        ).run()
        self.assertFalse(app.exception)
