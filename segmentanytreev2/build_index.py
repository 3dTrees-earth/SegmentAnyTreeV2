"""Build spatial crop indexes for large scenes (segmentanytreev2 fast cylinder crops).

For each scene with more than --min-points points, writes <index_root>/<split>/<scene>/ with the scene arrays
re-ordered by 2-D cell (cell size --cell m) and cells.npz (cell keys, start offsets, counts, origin, zmin, per-instance
point counts). IndexedForestDataset + IndexedCylinderCrop then read only the cells a crop overlaps (memory mapped).
Crops are identical in distribution to CenterShift + CylinderCropSubsampling on the full scene.

  python -m segmentanytreev2.build_index --splits train,val --out data/index    # then train with SATV2_INDEX=data/index
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from segmentanytreev2.scenes import resolve_data_root


def build(scene_dir: Path, out: Path, cell: float):
    t = time.time()
    coord = np.load(scene_dir / "coord.npy").astype(np.float32)
    seg = np.load(scene_dir / "segment.npy").reshape(-1)
    inst = np.load(scene_dir / "instance.npy").reshape(-1)
    origin = coord[:, :2].min(0)
    g = np.floor((coord[:, :2] - origin) / cell).astype(np.int64)
    ny = int(g[:, 1].max()) + 1
    key = g[:, 0] * ny + g[:, 1]
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    uk, starts, counts = np.unique(key_s, return_index=True, return_counts=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "coord.npy", coord[order])
    np.save(out / "segment.npy", seg[order])
    np.save(out / "instance.npy", inst[order])
    inst_counts = np.bincount((inst.astype(np.int64) + 1).clip(0))
    np.savez(out / "cells.npz", keys=uk, starts=starts, counts=counts, origin=origin, ny=ny, cell=cell,
             zmin=float(coord[:, 2].min()), n=len(coord), inst_counts=inst_counts)
    return len(coord), len(uk), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--data-root", default="", help="dataset root (default: $SATV2_DATA or data/FOR-instanceV2)")
    ap.add_argument("--out", default="data/index")
    ap.add_argument("--min-points", type=int, default=5_000_000)
    ap.add_argument("--cell", type=float, default=4.0)
    args = ap.parse_args()
    for split in args.splits.split(","):
        for d in sorted((resolve_data_root(args.data_root or None) / split).iterdir()):
            n = os.path.getsize(d / "coord.npy") // 12
            if n < args.min_points:
                continue
            o = Path(args.out) / split / d.name
            if (o / "cells.npz").exists():
                continue
            npts, ncell, sec = build(d, o, args.cell)
            print(f"{split}/{d.name}: {npts/1e6:.1f}M points, {ncell} cells, {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
