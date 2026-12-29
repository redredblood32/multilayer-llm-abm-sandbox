from __future__ import annotations

from collections.abc import Callable
import io
import tempfile
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from PIL import Image

from simulation_engine.spread_modules.base_module import SpreadFrame, SpreadGridSpec, SpreadRunResult


SpreadFigureDecorator = Callable[[Figure], None]


GRID_COLOR_HEX: dict[str, str] = {
    "white": "#FFFFFF",
    "yellow": "#FFD700",
    "orange": "#FFA500",
    "red": "#FF4444",
    "blue": "#4488FF",
}


@dataclass(frozen=True)
class RenderedSpreadGif:
    gif_bytes: bytes
    frame_count: int
    fps: int
    dpi: int
    temp_path: str | None


def render_spread_frame_figure(
    frame: SpreadFrame,
    grid_spec: SpreadGridSpec,
    *,
    title: str | None = None,
    selected_subgrid: int | None = None,
) -> Figure:
    """Render one spread frame using the ABM grid visual style."""
    grid_size = int(grid_spec.grid_size)
    subgrid_size = int(grid_spec.subgrid_size)
    subgrids_per_side = int(grid_spec.subgrids_per_side)

    fig, ax = plt.subplots(figsize=(5, 5))
    for subgrid_id in range(subgrids_per_side * subgrids_per_side):
        row_idx = subgrid_id // subgrids_per_side
        col_idx = subgrid_id % subgrids_per_side
        x_pos = col_idx * subgrid_size
        y_pos = (subgrids_per_side - 1 - row_idx) * subgrid_size
        face_color = GRID_COLOR_HEX.get(
            str(frame.subgrid_colors.get(subgrid_id, "white")),
            GRID_COLOR_HEX["white"],
        )
        is_selected = selected_subgrid == subgrid_id
        border_width = 2.5 if is_selected else 0.8
        border_color = "#000000" if is_selected else "#444444"
        ax.add_patch(
            patches.Rectangle(
                (x_pos, y_pos),
                subgrid_size,
                subgrid_size,
                facecolor=face_color,
                edgecolor=border_color,
                linewidth=border_width,
            )
        )
        ax.text(
            x_pos + 0.15,
            y_pos + subgrid_size - 0.2,
            str(subgrid_id),
            fontsize=7,
            va="top",
            ha="left",
            color="black",
        )

    for line_index in range(grid_size + 1):
        ax.axhline(y=line_index, color="#CCCCCC", linewidth=0.3)
        ax.axvline(x=line_index, color="#CCCCCC", linewidth=0.3)

    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(str(title), fontsize=9)
        fig.tight_layout(pad=0.25)
    else:
        fig.tight_layout(pad=0)
    return fig


def render_figure_to_png_bytes(figure: Figure, *, dpi: int = 120) -> bytes:
    buffer = io.BytesIO()
    try:
        figure.savefig(buffer, format="png", dpi=int(dpi), bbox_inches="tight", pad_inches=0)
        return buffer.getvalue()
    finally:
        buffer.close()


def _figure_to_palette_image(figure: Figure, *, dpi: int) -> Image.Image:
    buffer = io.BytesIO()
    try:
        buffer.write(render_figure_to_png_bytes(figure, dpi=dpi))
        buffer.seek(0)
        with Image.open(buffer) as image:
            rgba_image = image.convert("RGBA")
        palette_image = rgba_image.convert("P", palette=Image.ADAPTIVE)
        rgba_image.close()
        return palette_image
    finally:
        buffer.close()


def build_spread_result_gif(
    result: SpreadRunResult,
    *,
    fps: int = 4,
    dpi: int = 120,
    figure_decorator: SpreadFigureDecorator | None = None,
) -> RenderedSpreadGif:
    """Build a GIF artifact from a spread run result and return its bytes."""
    if not result.frames:
        raise ValueError("Spread result must contain at least one frame to render a GIF")

    normalized_fps = max(1, int(fps))
    normalized_dpi = max(72, int(dpi))
    frame_images: list[Image.Image] = []
    gif_buffer = io.BytesIO()
    temp_path: str | None = None

    try:
        for frame in result.frames:
            figure = render_spread_frame_figure(
                frame,
                result.grid_spec,
                title=f"Step {frame.step_index}",
            )
            try:
                if figure_decorator is not None:
                    figure_decorator(figure)
                frame_images.append(_figure_to_palette_image(figure, dpi=normalized_dpi))
            finally:
                plt.close(figure)

        frame_duration_ms = max(20, int(round(1000 / normalized_fps)))
        frame_images[0].save(
            gif_buffer,
            format="GIF",
            save_all=True,
            append_images=frame_images[1:],
            duration=frame_duration_ms,
            loop=0,
            optimize=False,
            disposal=2,
        )
        gif_bytes = gif_buffer.getvalue()

        with tempfile.NamedTemporaryFile(
            prefix="spread_result_",
            suffix=".gif",
            delete=False,
        ) as temp_file:
            temp_file.write(gif_bytes)
            temp_path = temp_file.name

        return RenderedSpreadGif(
            gif_bytes=gif_bytes,
            frame_count=len(result.frames),
            fps=normalized_fps,
            dpi=normalized_dpi,
            temp_path=temp_path,
        )
    finally:
        gif_buffer.close()
        for frame_image in frame_images:
            frame_image.close()
