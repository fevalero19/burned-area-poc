"""Figure of one scene: pre, post, dNBR, ground truth and predictions. Needs matplotlib."""

from __future__ import annotations

import math
import textwrap
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from burnscan.indices import dnbr
from burnscan.models import BurnModel
from burnscan.scene import NIR, RED, SWIR2, FloatArray, Scene


def false_color(stack: FloatArray) -> np.ndarray:
    """SWIR-2 / NIR / red composite, the usual view for burn scars (they look dark red-brown)."""
    rgb = np.stack([stack[SWIR2], stack[NIR], stack[RED]], axis=-1)
    return np.asarray(np.clip(rgb / 0.4, 0, 1))


#: Width of one panel in inches (85 % of the original 4.5).
PANEL_WIDTH = 3.8


def plot_scene(
    scene: Scene,
    models: Sequence[BurnModel],
    path: str | Path,
    columns: int = 2,
    caption: str | None = None,
) -> None:
    """Grid of panels, filled row by row: pre, post, dNBR, ground truth, then each model.

    ``caption`` is printed under the grid, wrapped to the figure width.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels: list[tuple[str, np.ndarray, str | None]] = [
        ("Pre-fire (SWIR/NIR/red)", false_color(scene.pre), None),
        ("Post-fire (SWIR/NIR/red)", false_color(scene.post), None),
        ("dNBR", np.where(scene.valid, dnbr(scene.pre, scene.post), np.nan), "RdYlGn_r"),
        ("Ground truth", np.where(scene.valid, scene.burned, np.nan), "Reds"),
    ]
    for m in models:
        pred = m.predict(scene.pre, scene.post)
        panels.append((m.name, np.where(scene.valid, pred, np.nan), "Reds"))

    rows = math.ceil(len(panels) / columns)
    h, w = scene.burned.shape
    fig_w = PANEL_WIDTH * columns
    title_in = 0.6  # inches reserved for the overall title
    lines = textwrap.wrap(caption, width=int(fig_w * 12.5)) if caption else []
    caption_in = 0.2 * len(lines) + (0.3 if lines else 0)  # 10 pt lines plus a margin
    grid_in = rows * (PANEL_WIDTH * h / w + 0.35)
    fig_h = grid_in + title_in + caption_in
    fig, axes = plt.subplots(rows, columns, figsize=(fig_w, fig_h), squeeze=False)
    flat = axes.ravel()
    for ax in flat[len(panels) :]:
        ax.set_visible(False)  # empty slot when the panel count is odd
    for ax, (title, img, cmap_name) in zip(flat, panels, strict=False):
        if cmap_name is None:
            ax.imshow(img)
        else:
            cmap = plt.get_cmap(cmap_name).with_extremes(bad="lightgrey")  # NaN = cloud
            vmin, vmax = (-0.3, 0.9) if cmap_name == "RdYlGn_r" else (0, 1)
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(
        f"Scene {scene.scene_id} (region: {scene.region}); grey = cloud or not mapped", fontsize=11
    )
    if lines:
        fig.text(
            0.04,
            (caption_in - 0.15) / fig_h,
            "\n".join(lines),
            fontsize=10,
            va="top",
            ha="left",
            linespacing=1.4,
        )
    fig.tight_layout(rect=(0, caption_in / fig_h, 1, 1 - title_in / fig_h))
    fig.savefig(path, dpi=120)
    plt.close(fig)
