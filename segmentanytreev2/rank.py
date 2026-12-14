"""Candidate ranking signals beyond the model score: cross-window consensus and the oracle (true IoU) bound.

Each voxel of a scene is covered by ~pi*R^2/step^2 (about 50) windows, so a real tree is re-predicted by many
windows; fragments and absorbers are not. consensus(c) = (#windows that contain a candidate with IoU >= tau to c)
/ (#windows covering c's centroid)."""
from __future__ import annotations

from typing import List

import os

import numpy as np
import scipy.sparse as sp

from segmentanytreev2.candstore import CandidateIdx, as_candidate_idx
from segmentanytreev2.postprocess import WindowCandidates


def flatten(cands: List[WindowCandidates], views: bool = False):
    """views=True: identity = window x rotation (each TTA view votes separately)."""
    stored = as_candidate_idx(cands)
    if stored is not None:   # SATv2-lean: candidates in a CandidateStore, no array is read
        win = np.concatenate([np.full(len(wc.idx), wc.window_id if views else wc.window_id // 100, np.int64)
                              for wc in cands])
        return stored, win, np.concatenate([np.asarray(wc.score, np.float32) for wc in cands])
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
    if isinstance(idx_list, CandidateIdx):
        idx_list = list(idx_list)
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


def _index_dtype(n: int):
    return np.int32 if n < 2 ** 31 else np.int64


def _strided_arrays(idx_list, sel, stride: int):
    """Voxel arrays at the given stride of the candidates sel (read from the store's strided copy when there is one)."""
    if isinstance(idx_list, CandidateIdx) and stride == 2:
        return [idx_list.strided(int(k)) for k in sel]
    out = []
    for k in sel:
        a = idx_list[int(k)]
        out.append(a[(a % stride) == 0] if stride > 1 else a)
    return out


def strided_candidate_matrix(idx_list, V: int, stride: int = 1, sel=None, transpose: bool = False) -> sp.csr_matrix:
    """SATv2-lean: candidate_matrix of the candidates sel (all by default), each candidate array read once, with
    32-bit indices when they fit. transpose=True returns the (V x n) transpose as CSR, built without the (n x V)
    matrix kept. Same entries as candidate_matrix(idx_list, V, stride) (rows in sel order)."""
    sel = np.arange(len(idx_list)) if sel is None else np.asarray(sel)
    parts = _strided_arrays(idx_list, sel, stride)
    n = len(parts)
    sizes = np.fromiter((p.size for p in parts), np.int64, n)
    nnz = int(sizes.sum())
    it = _index_dtype(max(V, nnz, n))
    cols = np.concatenate(parts).astype(it, copy=False) if parts else np.zeros(0, it)
    del parts
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(sizes, out=indptr[1:])
    C = sp.csr_matrix((np.ones(nnz, np.float32), cols, indptr.astype(it)), shape=(n, V))
    del cols
    if not transpose:
        return C
    CT = C.T.tocsr()       # scipy's CSR -> CSC conversion: input + output entries only
    del C
    return CT


CELL = float(os.environ.get("SATV2_CONSENSUS_CELL", "36"))   # SATv2-lean: block size (m) of the overlap computation


def _blocked_consensus(idx_list, V, stride, size, win, wxy, radius, tau, tau_keep, threads, cell=None, sub_rows=500):
    """SATv2-lean: the candidate overlaps C @ C.T block by block. The rows of a block are the candidates whose window
    centre lies in one cell x cell square; their partners are the candidates whose window centre lies within
    2 * radius of that square in x and y (two candidates sharing a voxel have window centres within 2 * radius on
    both axes). Only the partners' transposed matrix and one block are in memory; sub-blocks of rows run in threads.
    Returns the supporting-window keys of consensus and, for fusion, only the overlaps with IoU >= tau_keep (the
    clustering never reads lower ones). Same overlap counts as the full product."""
    from concurrent.futures import ThreadPoolExecutor
    cell = cell or CELL
    n = len(idx_list)
    W = win.max() + 1
    reach = 2.0 * radius + 1e-3
    org = wxy.min(0)
    cid = np.floor((wxy - org) / cell).astype(np.int64)
    flat_cell = cid[:, 0] * (int(cid[:, 1].max()) + 1) + cid[:, 1]
    keys, ki, kj, kd = [], [], [], []

    def sub(args):
        a, b, rows, Cr, parts_idx, CTp = args
        inter = (Cr[a:b] @ CTp).tocoo()
        i = rows[inter.row.astype(np.int64) + a]
        j = parts_idx[inter.col]
        it = inter.data
        del inter
        union = size[i] + size[j] - it
        iou = it / np.maximum(union, 1)
        good = (iou >= tau) & (win[i] != win[j])
        key = np.unique(i[good] * W + win[j[good]])
        keep = iou >= tau_keep
        return key, i[keep], j[keep], it[keep]

    with ThreadPoolExecutor(threads) as ex:
        for c in np.unique(flat_cell):
            rows = np.flatnonzero(flat_cell == c)
            lo = wxy[rows].min(0) - reach
            hi = wxy[rows].max(0) + reach
            parts_idx = np.flatnonzero(np.all((wxy >= lo) & (wxy <= hi), axis=1))
            CTp = strided_candidate_matrix(idx_list, V, stride, sel=parts_idx, transpose=True)
            Cr = strided_candidate_matrix(idx_list, V, stride, sel=rows)
            jobs = [(a, min(rows.size, a + sub_rows), rows, Cr, parts_idx, CTp) for a in range(0, rows.size, sub_rows)]
            for key, i, j, it in ex.map(sub, jobs):
                keys.append(key); ki.append(i); kj.append(j); kd.append(it)
            del CTp, Cr, jobs
    key = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    it_ = _index_dtype(n)
    keep_m = sp.csr_matrix((np.concatenate(kd), (np.concatenate(ki).astype(it_), np.concatenate(kj).astype(it_))),
                           shape=(n, n))
    return key, keep_m


_LEAN = os.environ.get("SATV2_LEAN", "1") == "1"   # SATv2-lean: band-wise overlaps, thresholded overlap cache
TAU_KEEP = 0.5 - 1e-3   # overlaps kept for fusion: every clustering IoU threshold used (tau = 0.5) is above this


def consensus(cands: List[WindowCandidates], V: int, vox_xyz: np.ndarray, centers: np.ndarray, radius: float,
              tau: float = 0.5, stride: int = 2):
    idx_list, win, score = flatten(cands, views=True)
    n_rot = max(len({wc.window_id % 100 for wc in cands}), 1)
    n = len(idx_list)
    if n == 0:
        return np.zeros(0, np.float32), win, score
    wxy = centers[win // 100] if centers is not None and len(centers) else None
    if _FAST and _LEAN and wxy is not None:
        # strided size of each candidate, as C.sum(1) of the full matrix gives it (float32 counts)
        if isinstance(idx_list, CandidateIdx) and stride == 2:
            size = idx_list.strided_size
        else:
            size = np.fromiter(((a.size if stride == 1 else int(np.count_nonzero((a % stride) == 0)))
                                for a in idx_list), np.float32, n)
        threads = int(os.environ.get("SATV2_OPT_THREADS", "8"))
        key, keep_m = _blocked_consensus(idx_list, V, stride, size, win, wxy, radius, tau, min(TAU_KEEP, tau), threads)
        LAST_OVERLAP.clear(); LAST_OVERLAP.update(inter=keep_m, size=size, n=n, stride=stride,
                                                  tau_keep=min(TAU_KEEP, tau))
        support = np.bincount(key // (win.max() + 1), minlength=n).astype(np.float32) + 1.0  # + own window
    else:
        C = candidate_matrix(idx_list, V, stride)
        size = np.asarray(C.sum(1)).ravel()
        if _FAST and n > 2000:
            inter = _threaded_gram(C)   # SATv2-opt: integer counts, exact in any order
        else:
            inter = (C @ C.T)
        if _FAST:
            LAST_OVERLAP.clear(); LAST_OVERLAP.update(inter=inter.tocsr(), size=size, n=n, stride=stride, tau_keep=0.0)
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
    if isinstance(idx_list, CandidateIdx):
        cen = idx_list.centroid            # SATv2-lean: computed when the candidate was stored, same expression
    else:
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
