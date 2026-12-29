"""Verify both supported inspector callers can render the same stage together."""
from tests.fragment_app_test import FragmentAppTest
from tests.test_dashboard_bug_hunt import EXECUTION_APP


def test_default_and_full_inspector_surfaces_do_not_share_widget_keys(tmp_path):
    source = tmp_path / "inspector_surfaces.py"
    source.write_text(
        EXECUTION_APP
        + '\nworkspace.render_execution_inspector(content, locked=False, surface="full")\n'
        + 'workspace.render_execution_inspector(content, locked=False)\n'
    )
    app = FragmentAppTest.from_file(source).run()
    for _ in range(2):
        assert not app.exception
        assert sum(e.value == "Execution inspector" for e in app.subheader) == 2
        assert sum(e.value == "SELECTED STAGE 1 OF 2" for e in app.caption) == 2
        assert sum(e.value == "**Remaining stages**" for e in app.markdown) == 2
        assert sum(e.value.startswith("Stage 2 · ") for e in app.caption) == 2
        app.run()
