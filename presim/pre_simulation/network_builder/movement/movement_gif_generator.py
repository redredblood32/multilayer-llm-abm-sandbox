from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib import animation
import pandas as pd


MOVEMENT_REGISTRY_MODULE_PATH = Path(__file__).resolve().parent / "movement_registry.py"
NETWORK_SANDBOX_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "runtime"
    / "network_sandbox_v0_0001.py"
)


def _load_local_module(module_name: str, module_path: Path):
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Unable to load local module from {module_path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


MOVEMENT_REGISTRY = _load_local_module(
    "simulation_engine_reimagined_movement_registry_for_gif",
    MOVEMENT_REGISTRY_MODULE_PATH,
)
NETWORK_SANDBOX = _load_local_module(
    "simulation_engine_reimagined_network_sandbox_for_gif",
    NETWORK_SANDBOX_MODULE_PATH,
)


def _build_demo_dataframe(agent_count: int, agent_type: str) -> pd.DataFrame:
    rows = []
    for idx in range(1, agent_count + 1):
        rows.append(
            {
                "agent_id": idx,
                "type": agent_type,
                "profile": f"demo profile {idx}",
            }
        )
    return pd.DataFrame(rows)


def _normalize_demo_config(module_id: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    if hasattr(MOVEMENT_REGISTRY, "get_module_demo_config"):
        config = dict(MOVEMENT_REGISTRY.get_module_demo_config(module_id, overrides=overrides))
    else:
        config = {
            "grid_size": 12,
            "subgrid_size": 12,
            "agent_count": 20,
            "steps": 36,
            "seed": 42,
            "fps": 8,
            "dpi": 120,
            "module_params": dict(MOVEMENT_REGISTRY.default_params_for_module(module_id)),
        }
        if overrides:
            config.update(dict(overrides))

    grid_size = max(4, int(config.get("grid_size", 12)))
    subgrid_size = max(1, min(grid_size, int(config.get("subgrid_size", grid_size))))
    agent_capacity = max(2, (grid_size * grid_size) // 2)
    agent_count = max(2, min(agent_capacity, int(config.get("agent_count", 20))))
    steps = max(4, int(config.get("steps", 36)))
    seed = int(config.get("seed", 42))
    fps = max(2, min(24, int(config.get("fps", 8))))
    dpi = max(72, min(180, int(config.get("dpi", 120))))
    module_params = dict(config.get("module_params", {}) or {})
    agent_type = str(config.get("agent_type", "demo_type")).strip() or "demo_type"

    return {
        "grid_size": grid_size,
        "subgrid_size": subgrid_size,
        "agent_count": agent_count,
        "steps": steps,
        "seed": seed,
        "fps": fps,
        "dpi": dpi,
        "agent_type": agent_type,
        "module_params": module_params,
    }


def _draw_snapshot(
    ax: Any,
    snapshot: dict[int, tuple[int, int]],
    *,
    grid_size: int,
    subgrid_size: int,
    overlays: list[dict[str, Any]] | None,
    frame_label: str,
) -> None:
    ax.clear()

    for i in range(grid_size + 1):
        line_width = 1.6 if (subgrid_size > 0 and i % subgrid_size == 0) else 0.35
        line_color = "#555555" if line_width > 1.0 else "#D0D0D0"
        ax.axhline(y=i, color=line_color, linewidth=line_width, zorder=0)
        ax.axvline(x=i, color=line_color, linewidth=line_width, zorder=0)

    for overlay in overlays or []:
        if str(overlay.get("kind", "")) != "circle":
            continue
        circle = patches.Circle(
            (float(overlay["center_x"]), float(overlay["center_y"])),
            radius=float(overlay["radius"]),
            fill=False,
            edgecolor=str(overlay.get("edgecolor", "#333333")),
            linestyle=str(overlay.get("linestyle", "--")),
            linewidth=float(overlay.get("linewidth", 1.0)),
            zorder=2,
        )
        ax.add_patch(circle)

    xs: list[float] = []
    ys: list[float] = []
    labels: list[tuple[float, float, str]] = []
    for agent_id, (row_idx, col_idx) in sorted(snapshot.items()):
        x_pos = col_idx + 0.5
        y_pos = grid_size - row_idx - 0.5
        xs.append(x_pos)
        ys.append(y_pos)
        labels.append((x_pos + 0.10, y_pos + 0.08, str(agent_id)))

    if xs:
        ax.scatter(xs, ys, s=22, color="black", zorder=3)
        for x_pos, y_pos, label in labels:
            ax.text(
                x_pos,
                y_pos,
                label,
                fontsize=6,
                ha="left",
                va="bottom",
                color="black",
                zorder=4,
            )

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(frame_label, fontsize=9)


def generate_module_gif(
    module_id: str,
    output_path: str | Path | None = None,
    demo_config: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    normalized_module_id = str(module_id).strip()
    if not normalized_module_id:
        return {
            "created": False,
            "path": None,
            "error": "module_id is required",
            "status": "failed",
        }

    try:
        module_spec = MOVEMENT_REGISTRY.get_movement_module_spec(normalized_module_id)
    except Exception as exc:
        return {
            "created": False,
            "path": None,
            "error": str(exc),
            "status": "failed",
        }

    if output_path is None:
        if hasattr(MOVEMENT_REGISTRY, "get_module_gif_asset_path"):
            output = Path(
                MOVEMENT_REGISTRY.get_module_gif_asset_path(normalized_module_id, create_dir=True)
            )
        else:
            output = (
                MOVEMENT_REGISTRY_MODULE_PATH.parent
                / "assets"
                / "movement_gifs"
                / f"{normalized_module_id}.gif"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
    else:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and not overwrite:
        return {
            "created": False,
            "path": str(output),
            "error": None,
            "status": "available",
        }

    config = _normalize_demo_config(normalized_module_id, demo_config)
    demo_agent_type = str(config["agent_type"])
    movement_assignments = {
        demo_agent_type: {
            "module_id": normalized_module_id,
            "params": dict(config["module_params"]),
        }
    }
    logic_assignments = {
        demo_agent_type: {
            "enabled_modules": [
                {
                    "module_id": "density",
                    "params": {"ideal_density": 2.0},
                }
            ],
            "operators": [],
        }
    }

    try:
        sandbox = NETWORK_SANDBOX.NetworkSandbox(verbose=False)
        dataframe = _build_demo_dataframe(int(config["agent_count"]), demo_agent_type)
        sandbox.load_agents_dataframe(dataframe)
        result = sandbox.run_layer_sequence(
            participating_types=[demo_agent_type],
            grid_size=int(config["grid_size"]),
            max_steps=int(config["steps"]),
            seed=int(config["seed"]),
            subgrid_size=int(config["subgrid_size"]),
            movement_assignments=movement_assignments,
            logic_assignments=logic_assignments,
        )
        layer_result = list(result.isolated_layer_results)[0]

        snapshots = [dict(snapshot) for snapshot in layer_result.movement_history]
        if not snapshots:
            snapshots = [dict(layer_result.final_positions)]

        agent_ids = [int(agent_id) for agent_id in snapshots[0].keys()]
        overlays = MOVEMENT_REGISTRY.build_preview_overlays(
            movement_assignments,
            {demo_agent_type: agent_ids},
            dict(snapshots[0]),
            int(config["grid_size"]),
            int(config["subgrid_size"]),
            {demo_agent_type: "#2D6A4F"},
        )

        fig, ax = plt.subplots(figsize=(4.8, 4.8))

        def _update(frame_index: int):
            frame_label = (
                f"{module_spec.display_name} demo "
                f"({frame_index}/{max(0, len(snapshots) - 1)})"
            )
            _draw_snapshot(
                ax,
                dict(snapshots[frame_index]),
                grid_size=int(config["grid_size"]),
                subgrid_size=int(config["subgrid_size"]),
                overlays=overlays,
                frame_label=frame_label,
            )
            return []

        interval_ms = int(1000 / max(1, int(config["fps"])))
        anim = animation.FuncAnimation(
            fig,
            _update,
            frames=len(snapshots),
            interval=interval_ms,
            blit=False,
            repeat=True,
        )

        tmp_output = output.with_suffix(".tmp.gif")
        writer = animation.PillowWriter(fps=int(config["fps"]))
        anim.save(str(tmp_output), writer=writer, dpi=int(config["dpi"]))
        tmp_output.replace(output)
        plt.close(fig)
    except Exception as exc:
        try:
            if "tmp_output" in locals() and Path(tmp_output).exists():
                Path(tmp_output).unlink()
        except OSError:
            pass
        try:
            if "fig" in locals():
                plt.close(fig)
        except Exception:
            pass
        return {
            "created": False,
            "path": str(output),
            "error": str(exc),
            "status": "failed",
        }

    return {
        "created": True,
        "path": str(output),
        "error": None,
        "status": "generated",
    }
