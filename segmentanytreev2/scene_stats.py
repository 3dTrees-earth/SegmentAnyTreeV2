"""Per-scene statistics of the merged dataset (points, trees, area, density, tree sizes/heights).
Writes configs/scene_stats.json. Run on a compute node (BlueCat train has 400 M points).

  python -m segmentanytreev2.scene_stats --splits train,val,test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from segmentanytreev2.scenes import list_scenes, REPO


def stats_for(scene):
    coord, segment, instance = scene.load()
    n = coord.shape[0]
    mn = coord.min(0); mx = coord.max(0)
    ext = mx - mn
    # occupied area at 1 m resolution
    g = np.floor(coord[:, :2]).astype(np.int64)
    g -= g.min(0)
    area = np.unique(g[:, 0] * (g[:, 1].max() + 1) + g[:, 1]).size
    seg_counts = {int(k): int(v) for k, v in zip(*np.unique(segment, return_counts=True))}
    pos = instance > 0
    out = {"name": scene.name, "split": scene.split, "region": scene.region, "n_points": int(n),
           "extent_xyz": ext.tolist(), "area_m2_occupied": int(area), "pts_per_m2": float(n / max(area, 1)),
           "seg_counts": seg_counts, "n_trees": 0}
    if pos.any():
        ids = instance[pos]
        u, cnt = np.unique(ids, return_counts=True)
        zmin = np.full(u.max() + 1, np.inf); zmax = np.full(u.max() + 1, -np.inf)
        np.minimum.at(zmin, ids, coord[pos, 2]); np.maximum.at(zmax, ids, coord[pos, 2])
        h = (zmax - zmin)[u]
        out.update({"n_trees": int(u.size), "trees_per_ha": float(u.size / max(area, 1) * 1e4),
                    "tree_points_q": np.percentile(cnt, [5, 25, 50, 75, 95]).tolist(),
                    "tree_height_q": np.percentile(h, [5, 25, 50, 75, 95]).tolist(),
                    "frac_trees_below_5m": float((h < 5).mean()), "frac_trees_below_2m": float((h < 2).mean()),
                    "frac_trees_lt_300pts": float((cnt < 300).mean())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--data-root", default="", help="dataset root (default: $SATV2_DATA or data/FOR-instanceV2)")
    ap.add_argument("--out", default=str(REPO / "configs" / "scene_stats.json"))
    args = ap.parse_args()
    rows = []
    for split in args.splits.split(","):
        for sc in list_scenes(split, "all", data_root=args.data_root or None):
            r = stats_for(sc)
            rows.append(r)
            print(f"{split} {sc.name}: {r['n_points']/1e6:.1f}M pts, {r['n_trees']} trees, {r['pts_per_m2']:.0f} pts/m2", flush=True)
            Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
