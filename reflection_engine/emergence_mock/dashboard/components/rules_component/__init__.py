from pathlib import Path

from streamlit.components.v1 import declare_component

rules_component = declare_component("rules", path=str(Path(__file__).parent / "frontend"))
