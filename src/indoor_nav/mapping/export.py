"""Export and reload probabilistic occupancy maps, topological graphs, and previews."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from indoor_nav.mapping.probabilistic_map import ProbabilisticMap


def save_probabilistic_map(
    prob_map: ProbabilisticMap,
    out_dir: str | Path,
    topo_graph: dict[str, Any] | None = None,
    doors: list[dict[str, Any]] | None = None,
    name: str = "floor_map",
) -> dict[str, Path]:
    """Save NPZ probability layers, JSON metadata/graph, and a PNG preview."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    npz_path = root / f"{name}.npz"
    np.savez_compressed(
        npz_path,
        p_free=prob_map.p_free,
        p_occ=prob_map.p_occ,
        p_unknown=prob_map.p_unknown,
    )

    meta = {
        "name": name,
        "height": prob_map.height,
        "width": prob_map.width,
        "resolution_m_per_px": prob_map.resolution_m_per_px,
        "origin_x_m": prob_map.origin_x_m,
        "origin_y_m": prob_map.origin_y_m,
        "rotation_rad": prob_map.rotation_rad,
        "metadata": prob_map.metadata,
        "doors": doors or [],
        "topological_graph": topo_graph or {"nodes": [], "edges": []},
    }
    json_path = root / f"{name}_meta.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    png_path = root / f"{name}_preview.png"
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(prob_map.to_rgb(), extent=prob_map.extent_m, origin="lower")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"Probabilistic Map: {name}")
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)

    return {"npz": npz_path, "meta": json_path, "preview": png_path}


def load_probabilistic_map(npz_path: str | Path, meta_path: str | Path | None = None) -> ProbabilisticMap:
    """Reload a saved ProbabilisticMap from NPZ + JSON metadata."""
    npath = Path(npz_path)
    if not npath.exists():
        raise FileNotFoundError(f"Map archive not found: {npath}")
    mpath = Path(meta_path) if meta_path else npath.with_name(f"{npath.stem}_meta.json")
    meta: dict[str, Any] = {}
    if mpath.exists():
        with mpath.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)

    data = np.load(npath)
    return ProbabilisticMap(
        p_free=data["p_free"],
        p_occ=data["p_occ"],
        p_unknown=data["p_unknown"],
        resolution_m_per_px=float(meta.get("resolution_m_per_px", 0.05)),
        origin_x_m=float(meta.get("origin_x_m", 0.0)),
        origin_y_m=float(meta.get("origin_y_m", 0.0)),
        rotation_rad=float(meta.get("rotation_rad", 0.0)),
        metadata=dict(meta.get("metadata", {})),
    )
