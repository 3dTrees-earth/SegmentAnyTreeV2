"""Whole-scene voxelization and cylinder window generation."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import List

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class VoxelScene:
    coord: np.ndarray        # (V,3) float32 mean coordinate of the points in each voxel (after center shift)
    inverse: np.ndarray      # (N,) int64 point -> voxel
    counts: np.ndarray       # (V,) int32 points per voxel
    grid: np.ndarray         # (V,3) int32 integer grid coordinates
    grid_size: float
    shift: np.ndarray        # (3,) shift applied to the scene (CenterShift apply_z=True)
    seg_gt: np.ndarray | None = None   # (V,) majority GT semantic per voxel (0 ground,1 wood,2 leaf,-1)
    inst_gt: np.ndarray | None = None  # (V,) majority GT instance per voxel


def center_shift(coord: np.ndarray) -> np.ndarray:
    mn = coord.min(0)
    mx = coord.max(0)
    return np.array([(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, mn[2]], dtype=np.float32)


def voxelize(coord: np.ndarray, grid_size: float, segment: np.ndarray | None = None,
             instance: np.ndarray | None = None, rep: str = "mean") -> VoxelScene:
    """Voxelize a scene. rep='mean' uses the mean point per voxel, rep='first' the first point (GridSample-like)."""
    shift = center_shift(coord)
    c = coord - shift
    g = np.floor(c / grid_size).astype(np.int64)
    g -= g.min(0)
    dims = g.max(0) + 1
    key = (g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2]
    uniq, first_idx, inverse = np.unique(key, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1).astype(np.int64)
    V = uniq.shape[0]
    counts = np.bincount(inverse, minlength=V).astype(np.int32)
    if rep == "mean":
        vc = np.zeros((V, 3), dtype=np.float64)
        for d in range(3):
            vc[:, d] = np.bincount(inverse, weights=c[:, d], minlength=V)
        vc /= counts[:, None]
        vc = vc.astype(np.float32)
    else:
        vc = c[first_idx].astype(np.float32)
    grid = g[first_idx].astype(np.int32)
    vs = VoxelScene(vc, inverse, counts, grid, grid_size, shift)
    if segment is not None:
        vs.seg_gt = majority_label(inverse, segment - 1, V, n_labels=3)  # shift 1,2,3 -> 0,1,2 ; <=0 -> -1
    if instance is not None:
        vs.inst_gt = majority_instance(inverse, instance, V)
    return vs


def majority_label(inverse: np.ndarray, label: np.ndarray, V: int, n_labels: int) -> np.ndarray:
    valid = (label >= 0) & (label < n_labels)
    counts = np.zeros((V, n_labels), dtype=np.int32)
    np.add.at(counts, (inverse[valid], label[valid]), 1)
    out = counts.argmax(1).astype(np.int32)
    out[counts.sum(1) == 0] = -1
    return out


def majority_instance(inverse: np.ndarray, instance: np.ndarray, V: int) -> np.ndarray:
    """Majority instance id per voxel among points with id>0; -1 when no such point."""
    valid = instance > 0
    if not valid.any():
        return np.full(V, -1, dtype=np.int32)
    inv = inverse[valid]
    ins = instance[valid].astype(np.int64)
    key = inv * (ins.max() + 1) + ins
    uk, cnt = np.unique(key, return_counts=True)
    vox = uk // (ins.max() + 1)
    iid = uk % (ins.max() + 1)
    order = np.lexsort((-cnt, vox))  # per voxel, highest count first
    vox_o, iid_o = vox[order], iid[order]
    first = np.r_[True, vox_o[1:] != vox_o[:-1]]
    out = np.full(V, -1, dtype=np.int32)
    out[vox_o[first]] = iid_o[first]
    return out


def window_centers(xy: np.ndarray, step: float) -> np.ndarray:
    """Grid of cylinder centres covering the XY extent (same construction as the frozen pipeline)."""
    mn = xy.min(0)
    mx = xy.max(0)
    w = mx - mn
    nx = max(1, ceil(w[0] / step) + 1)
    ny = max(1, ceil(w[1] / step) + 1)
    xs = mn[0] + np.arange(nx) * step
    ys = mn[1] + np.arange(ny) * step
    return np.array([(x, y) for x in xs for y in ys], dtype=np.float32)


def window_members(vox_xy: np.ndarray, centers: np.ndarray, radius: float, min_voxels: int = 50) -> List[np.ndarray]:
    tree = cKDTree(vox_xy)
    out = []
    for c in centers:
        idx = tree.query_ball_point(c, r=radius)
        idx = np.asarray(idx, dtype=np.int64)
        out.append(idx if idx.size >= min_voxels else np.empty(0, dtype=np.int64))
    return out


def iter_window_members(vox_xy: np.ndarray, centers: np.ndarray, radius: float, min_voxels: int = 50):
    """SATv2-opt: window_members one centre at a time (same query, same order), for a preparation thread that
    overlaps the GPU work instead of a 16 s search before the first window."""
    tree = cKDTree(vox_xy)
    for c in centers:
        idx = np.asarray(tree.query_ball_point(c, r=radius), dtype=np.int64)
        yield idx if idx.size >= min_voxels else np.empty(0, dtype=np.int64)
