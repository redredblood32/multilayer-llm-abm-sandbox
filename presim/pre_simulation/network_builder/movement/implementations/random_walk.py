from __future__ import annotations

from typing import Any


class RandomWalkRuntime:
    def __init__(
        self,
        agent_type: str,
        params: dict[str, Any],
        agent_ids: list[int],
        initial_positions: dict[int, tuple[int, int]],
    ) -> None:
        self.agent_type = agent_type
        self.params = dict(params)
        self.agent_ids = list(agent_ids)
        self.initial_positions = dict(initial_positions)

    def begin_step(self, context: Any) -> None:
        _ = context

    def propose_move(self, agent_id: int, context: Any) -> tuple[int, int]:
        _ = agent_id
        return (
            int(context.rng.randint(-1, 1)),
            int(context.rng.randint(-1, 1)),
        )

    def export_status(self, context: Any) -> dict[str, Any]:
        return {
            "module_id": "random_walk",
            "display_name": "Random Walk",
            "agent_count": len(self.agent_ids),
            "step_index": int(context.step_index),
        }


def _build_runtime(
    agent_type: str,
    params: dict[str, Any],
    agent_ids: list[int],
    initial_positions: dict[int, tuple[int, int]],
) -> RandomWalkRuntime:
    return RandomWalkRuntime(agent_type, params, agent_ids, initial_positions)


def get_module_definition() -> dict[str, Any]:
    return {
        "module_id": "random_walk",
        "display_name": "Random movement",
        "glyph": "↺",
        "allows_cell_overlap": False,
        "description": (
            "Agents move one cell at a time in a randomly selected direction "
            "across the shared grid."
        ),
        "demo_config": {
            "grid_size": 12,
            "subgrid_size": 12,
            "agent_count": 20,
            "steps": 34,
            "seed": 23,
            "fps": 8,
            "dpi": 120,
        },
        "parameter_schema": [],
        "build_runtime": _build_runtime,
    }
