"""Streamlit controls for a selected completed run's research report."""
import streamlit as st

from .api import prepare_report, report_status, read_archive


def render_report_download(project_store, project_id, run_id):
    try:
        initial = report_status(project_store, project_id, run_id)
    except (OSError, ValueError, RuntimeError) as exc:
        st.caption(f"Report preparation unavailable: {exc}")
        return
    active = initial["status"] in {"starting", "running"}

    @st.fragment(run_every=2.0 if active else None)
    def controls():
        try:
            state = report_status(project_store, project_id, run_id)
            if (state["status"] in {"starting", "running"}) != active:
                st.rerun(scope="app")
            key = f"pathway_report:{project_id}:{run_id}"
            if state["status"] == "completed":
                st.download_button("Download results and report ZIP",
                    data=lambda: read_archive(project_store, project_id, run_id, state["fingerprint"]),
                    file_name=state["file_name"], mime="application/zip", on_click="ignore", key=key + ":download",
                    help="Word report, agent density comparison, diagnostic charts, pathway results and recorded audit trail.")
                if state.get("gaps"):
                    with st.expander("Report data availability"):
                        for gap in state["gaps"]:
                            st.caption(gap)
            elif active:
                st.caption(state.get("message", "Preparing report"))
            else:
                if state["status"] in {"failed", "stale"}:
                    st.caption(state.get("message"))
                label = "Retry report" if state["status"] == "failed" else "Prepare report"
                if st.button(label, key=key + ":prepare", help="Build the density report and full results package from this completed run."):
                    prepare_report(project_store, project_id, run_id)
                    st.rerun(scope="app")
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Could not prepare this report: {exc}")
    controls()
