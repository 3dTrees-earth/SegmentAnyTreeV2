"""Segment individual trees in your own point clouds.

    python -m segmentanytreev2.predict plot.laz                       # -> predictions/plot_segmented.laz + plot_trees.csv
    python -m segmentanytreev2.predict data/*.laz --out results/      # several files
    python -m segmentanytreev2.predict plots/ --format ply --tta      # a directory, PLY output, 4-rotation TTA

Input: LAS/LAZ, PLY, NPY/NPZ (first three columns x, y, z) or text (x y z per line). Only x, y, z are used.
Output per input file:
  <stem>_segmented.<format>  all input points with PredInstance (0 = no tree, 1..K = tree id) and
                             PredSemantic (0 ground, 1 wood, 2 leaf); LAS/LAZ keep their original attributes
  <stem>_trees.csv           one row per tree: id, points, top position, base height, height, score
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

# expandable segments: no fragmentation of the CUDA cache between windows of different size (must precede CUDA init)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from segmentanytreev2.io import POINT_CLOUD_SUFFIXES, PointCloud, read_point_cloud, write_point_cloud
from segmentanytreev2.model import REPO, flash_supported, load_model
from segmentanytreev2.pipeline import InferenceSettings, fuse, semantic_from_votes, window_candidates
from segmentanytreev2.voxel import voxelize

DEFAULT_CONFIG = REPO / "configs" / "segmentanytreev2_forinstance_v3.py"
DEFAULT_WEIGHTS = REPO / "weights" / "segmentanytreev2_forinstance_v3.pth"


def segment_points(model, xyz: np.ndarray, s: InferenceSettings, verbose: bool = True):
    """Segment one point cloud. xyz: (N, 3) float64.
    Returns per-point instance ids (0 none, 1..K), semantic classes (0 ground, 1 wood, 2 leaf) and the
    selection score of every tree (index = id)."""
    offset = xyz.min(0)
    coord = (xyz - offset).astype(np.float32)       # local coordinates keep full precision in float32
    return segment_coord(model, coord, s, verbose)


def segment_coord(model, coord: np.ndarray, s: InferenceSettings, verbose: bool = True):
    """segment_points on local float32 coordinates (xyz minus its minimum); the caller may free xyz first.
    The points are only needed for voxelizing: when the caller holds no other reference to coord, its memory is
    released before the window loop."""
    t0 = time.time()
    N = coord.shape[0]
    vs = voxelize(coord, s.grid, rep="mean", keep_grid=False)
    del coord
    cands, sem_acc, n_win = window_candidates(model, vs, s)
    sem_vox = semantic_from_votes(sem_acc)
    del sem_acc
    label_vox, rank = fuse(cands, vs, sem_vox, s)
    del cands
    # consecutive tree ids 1..K, mapped on the voxels before going to the points
    ids = np.unique(label_vox[label_vox > 0])
    lut = np.zeros(max(int(label_vox.max()), 0) + 1, np.int32)
    lut[ids] = np.arange(1, ids.size + 1)
    vox_out = np.where(label_vox > 0, lut[np.maximum(label_vox, 0)], 0).astype(np.int32)
    out = vox_out[vs.inverse]
    sem = sem_vox.astype(np.uint8)[vs.inverse]
    scores = np.concatenate([[0.0], rank[ids]]) if ids.size else np.zeros(1)
    if verbose:
        print(f"  {N / 1e6:.2f} M points, {vs.coord.shape[0] / 1e6:.2f} M voxels, {n_win} windows, "
              f"{ids.size} trees, {time.time() - t0:.0f} s", flush=True)
    return out, sem, scores


def tree_table(xyz: np.ndarray, inst: np.ndarray, scores: np.ndarray):
    """One row per tree: point count, highest point, lowest point and their height difference."""
    m = inst > 0
    if not m.any():
        return []
    ids, z = inst[m], xyz[m, 2]
    order = np.lexsort((z, ids))                      # by tree, then by height
    ids_s = ids[order]
    first = np.r_[0, np.flatnonzero(np.diff(ids_s)) + 1]
    last = np.r_[first[1:] - 1, ids_s.size - 1]
    pts = xyz[m][order]
    rows = []
    for a, b in zip(first, last):
        t = int(ids_s[a]); top = pts[b]; base = float(pts[a, 2])
        rows.append({"tree_id": t, "n_points": int(b - a + 1), "top_x": round(float(top[0]), 3),
                     "top_y": round(float(top[1]), 3), "top_z": round(float(top[2]), 3), "base_z": round(base, 3),
                     "height_m": round(float(top[2]) - base, 3), "score": round(float(scores[t]), 4)})
    return rows


class TreeStats:
    """tree_table built chunk by chunk (points in file order): per tree the point count, the lowest z and the highest
    point (the last of equal highest z in file order, as the stable sort in tree_table picks). Same rows."""

    def __init__(self, n_trees: int):
        self.n = np.zeros(n_trees + 1, np.int64)
        self.zmin = np.full(n_trees + 1, np.inf)
        self.top = np.full((n_trees + 1, 3), -np.inf)

    def update(self, xyz: np.ndarray, inst: np.ndarray):
        m = inst > 0
        if not m.any():
            return
        ids, p = inst[m], xyz[m]
        order = np.lexsort((p[:, 2], ids))
        ids_s = ids[order]
        first = np.r_[0, np.flatnonzero(np.diff(ids_s)) + 1]
        last = np.r_[first[1:] - 1, ids_s.size - 1]
        t = ids_s[first]
        self.n[t] += last - first + 1
        self.zmin[t] = np.minimum(self.zmin[t], p[order[first], 2])
        top = p[order[last]]
        new = top[:, 2] >= self.top[t, 2]          # a later chunk wins a tie, as the later point does in tree_table
        self.top[t[new]] = top[new]

    def rows(self, scores: np.ndarray):
        rows = []
        for t in np.flatnonzero(self.n):
            top = self.top[t]; base = float(self.zmin[t])
            rows.append({"tree_id": int(t), "n_points": int(self.n[t]), "top_x": round(float(top[0]), 3),
                         "top_y": round(float(top[1]), 3), "top_z": round(float(top[2]), 3), "base_z": round(base, 3),
                         "height_m": round(float(top[2]) - base, 3), "score": round(float(scores[t]), 4)})
        return rows


def collect_inputs(inputs):
    files = []
    for x in inputs:
        p = Path(x)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in POINT_CLOUD_SUFFIXES)
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    if not files:
        raise SystemExit("no point cloud files found")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="point cloud files or directories")
    ap.add_argument("--out", default="predictions", help="output directory (default: predictions)")
    ap.add_argument("--format", default="", choices=["", "laz", "las", "ply", "npz", "txt", "csv"],
                    help="output format (default: laz for LAS/LAZ input, ply otherwise)")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--tta", action="store_true", help="4 rotations about z (0/90/180/270 deg): ~4x slower, "
                                                       "+0.2 pp F1 on the FOR-instanceV2 test split")
    ap.add_argument("--no-flash", action="store_true", help="run without flash attention (chosen automatically when flash-attn or the GPU cannot run it)")
    ap.add_argument("--max-voxels", type=int, default=1_200_000, help="voxel cap per window; lower it if the GPU "
                                                                       "runs out of memory (default 1,200,000)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("SegmentAnyTreeV2 inference needs a CUDA GPU")
    s = InferenceSettings(max_voxels=args.max_voxels, tta_rot=(0.0, 90.0, 180.0, 270.0) if args.tta else (0.0,))
    files = collect_inputs(args.inputs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flash = not args.no_flash and flash_supported()
    if not args.no_flash and not flash:
        print("flash-attn not available on this GPU: running without it (same model, fp32 attention)", flush=True)
    model, _ = load_model(args.config, args.weights, flash=flash)
    print(f"SegmentAnyTreeV2: {len(files)} file(s), weights {Path(args.weights).name}, "
          f"{'4-rotation TTA' if args.tta else 'single pass'}", flush=True)
    for f in files:
        print(f"{f.name}", flush=True)
        pc: PointCloud = read_point_cloud(f)
        inst, sem, scores = segment_points(model, pc.xyz, s)
        fmt = args.format or ("laz" if f.suffix.lower() in (".las", ".laz") else "ply")
        dst = out / f"{f.stem}_segmented.{fmt}"
        write_point_cloud(dst, pc, inst, sem)
        rows = tree_table(pc.xyz, inst, scores)
        with open(out / f"{f.stem}_trees.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["tree_id", "n_points", "top_x", "top_y", "top_z", "base_z",
                                               "height_m", "score"])
            w.writeheader()
            w.writerows(rows)
        print(f"  -> {dst} and {f.stem}_trees.csv", flush=True)


if __name__ == "__main__":
    main()
