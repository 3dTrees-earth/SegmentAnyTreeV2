"""Candidate ranking signals beyond the model score: cross-window consensus and the oracle (true IoU) bound.

Each voxel of a scene is covered by ~pi*R^2/step^2 (about 50) windows, so a real tree is re-predicted by many
windows; fragments and absorbers are not. consensus(c) = (#windows that contain a candidate with IoU >= tau to c)
/ (#windows covering c's centroid)."""
from __future__ import annotations

from typing import List

import os

import numpy as np
import scipy.sparse as sp

from segmentanytreev2.postprocess import WindowCandidates


def flatten(cands: List[WindowCandidates], views: bool = False):
    """views=True: identity = window x rotation (each TTA view votes separately)."""
    idx, win, score = [], [], []
    for wc in cands:
        for j, a in enumerate(wc.idx):
            idx.append(a); win.append(wc.window_id if views else wc.window_id // 100); score.append(wc.score[j])
    return idx, np.asarray(win), np.asarray(score, np.float32)


_FAST = os.environ.get("SATV2_OPT_FUSION", "1") == "1"
LAST_OVERLAP = {}   # SATv2-opt: consensus overlap matrix, reused by fusion._pairwise for the filtered candidates


def _threaded_gram(C: sp.csr_matrix, threads: int = 0, blocks: int = 40) -> sp.csr_matrix:
    """C @ C.T by row blocks in threads (scipy releases the GIL). Entries are counts of shared voxels: sums of ones in
    float32 below 2^24, so the result is identical to the serial product."""
    from concurrent.futures import ThreadPoolExecutor
    threads = threads or int(os.environ.get("SATV2_OPT_THREADS", "8"))
    CT = C.T.tocsr()
    b = np.linspace(0, C.shape[0], blocks + 1).astype(np.int64)
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(lambda r: C[r[0]:r[1]] @ CT, zip(b[:-1], b[1:])))
    return sp.vstack(parts).tocsr()


def candidate_matrix(idx_list, V: int, stride: int = 1) -> sp.csr_matrix:
    if _FAST:
        # SATv2-opt: build the CSR directly from per-candidate offsets (same entries, no COO round trip)
        sizes = np.fromiter((a.size for a in idx_list), np.int64, len(idx_list))
        cols = np.concatenate(idx_list) if idx_list else np.zeros(0, np.int64)
        ends = np.cumsum(sizes)
        if stride > 1:
            keep = (cols % stride) == 0
            ck = np.concatenate([[0], np.cumsum(keep)])
            indptr = ck[np.concatenate([[0], ends])]
            cols = cols[keep]
        else:
            indptr = np.concatenate([[0], ends])
        return sp.csr_matrix((np.ones(cols.size, np.float32), cols.astype(np.int64), indptr.astype(np.int64)),
                             shape=(len(idx_list), V))
    rows = np.concatenate([np.full(a.size, i, np.int64) for i, a in enumerate(idx_list)]) if idx_list else np.zeros(0, np.int64)
    cols = np.concatenate(idx_list) if idx_list else np.zeros(0, np.int64)
    if stride > 1:
        keep = (cols % stride) == 0
        rows, cols = rows[keep], cols[keep]
    return sp.csr_matrix((np.ones(rows.size, np.float32), (rows, cols)), shape=(len(idx_list), V))


def consensus(cands: List[WindowCandidates], V: int, vox_xyz: np.ndarray, centers: np.ndarray, radius: float,
              tau: float = 0.5, stride: int = 2):
    idx_list, win, score = flatten(cands, views=True)
    n_rot = max(len({wc.window_id % 100 for wc in cands}), 1)
    n = len(idx_list)
    if n == 0:
        return np.zeros(0, np.float32), win, score
    C = candidate_matrix(idx_list, V, stride)
    size = np.asarray(C.sum(1)).ravel()
    if _FAST and n > 2000:
        inter = _threaded_gram(C)   # SATv2-opt: integer counts, exact in any order
    else:
        inter = (C @ C.T)
    if _FAST:
        LAST_OVERLAP.clear(); LAST_OVERLAP.update(inter=inter.tocsr(), size=size, n=n, stride=stride)
    inter = inter.tocoo()
    i, j, it = inter.row, inter.col, inter.data
    union = size[i] + size[j] - it
    iou = it / np.maximum(union, 1)
    good = (iou >= tau) & (win[i] != win[j])
    # distinct supporting windows per candidate
    key = i[good].astype(np.int64) * (win.max() + 1) + win[j[good]]
    key = np.unique(key)
    support = np.bincount(key // (win.max() + 1), minlength=n).astype(np.float32) + 1.0  # + own window
    # windows covering the centroid
    cen = np.stack([vox_xyz[a, :2].mean(0) for a in idx_list])
    from scipy.spatial import cKDTree
    tree = cKDTree(centers)
    cover = np.array([len(x) for x in tree.query_ball_point(cen, r=radius - 1.0)], np.float32)
    cons = np.clip(support / np.maximum(cover * n_rot, 1), 0, 1)
    return cons.astype(np.float32), win, score


def oracle_iou(cands: List[WindowCandidates], inst_gt_vox: np.ndarray, vox_counts: np.ndarray):
    """Best point-weighted IoU of each candidate with any GT tree (voxel-level, counts-weighted)."""
    idx_list, win, score = flatten(cands)
    gt_valid = inst_gt_vox > 0
    gt_sizes = np.bincount(inst_gt_vox[gt_valid], weights=vox_counts[gt_valid])
    out = np.zeros(len(idx_list), np.float32)
    for k, a in enumerate(idx_list):
        g = inst_gt_vox[a]
        w = vox_counts[a]
        m = g > 0
        if not m.any():
            continue
        inter = np.bincount(g[m], weights=w[m], minlength=gt_sizes.size)
        ids = np.flatnonzero(inter)
        size = w.sum()
        iou = inter[ids] / (gt_sizes[ids] + size - inter[ids])
        out[k] = iou.max()
    return out, win, score
