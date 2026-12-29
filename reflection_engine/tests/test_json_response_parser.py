from __future__ import annotations

import pytest

from reflection_engine.Reflection_engine_main.llm_agents.json_response_parser import (
    extract_first_json_object,
)


def test_extract_first_json_object_uses_shared_json_repair() -> None:
    raw = """Provider preface
```json
{"groups": {"fields": ["label"], "rows": [["Citizen"]]},}
```
"""

    assert extract_first_json_object(raw) == {
        "groups": {"fields": ["label"], "rows": [["Citizen"]]}
    }


def test_extract_first_json_object_rejects_unrepairable_content() -> None:
    with pytest.raises(ValueError, match="repairable JSON object"):
        extract_first_json_object("not JSON")
