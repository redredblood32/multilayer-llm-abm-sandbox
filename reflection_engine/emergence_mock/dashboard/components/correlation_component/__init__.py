from pathlib import Path
from streamlit.components.v1 import declare_component
from ...state import key as state_key

_component = declare_component("label_correlations", path=str(Path(__file__).parent / "frontend"))


def correlations(model, *, plane_selection, times, step, cumulative, level, payload_id, context):
    _component(model=model, plane_selection=plane_selection, times=times, step=step, cumulative=cumulative,
               level=level, payload_id=payload_id, context=context, key=state_key("label_correlations"))
