"""Figure of one scene: pre, post, dNBR, ground truth and predictions. Needs matplotlib."""

from __future__ import annotations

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


def plot_scene(scene: Scene, models: Sequence[BurnModel], path: str | Path) -> None:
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

    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.3))
    for ax, (title, img, cmap_name) in zip(axes, panels, strict=True):
        if cmap_name is None:
            ax.imshow(img)
        else:
            cmap = plt.get_cmap(cmap_name).with_extremes(bad="lightgrey")  # NaN = cloud
            vmin, vmax = (-0.3, 0.9) if cmap_name == "RdYlGn_r" else (0, 1)
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Scene {scene.scene_id} (region: {scene.region}); grey = cloud", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
