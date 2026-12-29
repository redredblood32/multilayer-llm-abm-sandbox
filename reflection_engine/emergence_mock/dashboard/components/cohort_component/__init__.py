from ...state import key as state_key
from pathlib import Path
from streamlit.components.v1 import declare_component

_component = declare_component("cohort_list", path=str(Path(__file__).parent / "frontend"))


def cohort_list(decisions: list, selected: dict, colours: list, height: int | None = 720, *, groups=None, key='cohort_list', scope=None) -> dict:
    """Decision rows with outcome bars. Pass height=None when the host panel owns scrolling."""
    # Match the flow component's JSON transport. Keep typed member IDs intact.
    record = dict(decisions=decisions, groups=groups, scope=scope, selected=selected,
                  colours=colours, height=height)
    return _component(records=(record,), key=state_key(key), default=None) or {}
