"""Hypothesis-fusion merge: cluster candidates that describe the same tree, fuse them by voxel voting,
score each cluster, then select non-overlapping clusters greedily.

1. Leader clustering in descending rank: an unassigned candidate seeds a cluster; unassigned candidates with IoU >= tau
   to the seed join it.
2. Fused mask = voxels present in >= rho of the cluster's members (the seed's voxels if that is empty).
3. Cluster score (score_mode): 'seed' = seed rank; 'mean' = mean member rank; 'cons' = mean rank x support, support =
   distinct views in the cluster / views covering the seed centroid.
4. Greedy selection with the asymmetric overlap rule, optional carve-out, ground overwrite and minimum size, as in
   segmentanytreev2.postprocess.merge_candidates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from segmentanytreev2.candstore import as_candidate_idx
from segmentanytreev2.postprocess import WindowCandidates
from segmentanytreev2.voxel import window_centers

import os

_FAST_HYP = os.environ.get("SATV2_OPT_FUSION", "1") == "1"   # SATv2-opt: two-pass threaded hypothesis build


@dataclass
class FusionParams:
    tau: float = 0.5
    rho: float = 0.5
    score_mode: str = "cons"
    min_cluster: int = 1
    score_thr: float = 0.0
    conf_thr: float = 0.05
    boundary_filter: bool = False
    ground_filter: bool = True
    ground_ratio: float = 0.6041
    min_tree_height: float = 1.4825
    global_overlap: float = 0.1473
    min_points: int = 20
    carve_thr: Optional[float] = None
    carve_ratio: float = 3.0
    carve_owner_frac: float = 0.8


def _filtered(cands, rank, p):
    """Candidates passing the confidence, boundary and ground filters: their voxel lists (no array is read when the
    candidates are in a CandidateStore), views and ranks."""
    view_l, r_l, flat = [], [], []
    k = 0
    for wc in cands:
        for j in range(len(wc.idx)):
            ok = wc.score[j] >= p.conf_thr and not (p.boundary_filter and wc.near_boundary[j])
            if ok and p.ground_filter and np.isfinite(wc.ground_zdiff[j]):
                if wc.ground_zdiff[j] > p.ground_ratio * wc.tree_height[j] or wc.tree_height[j] < p.min_tree_height:
                    ok = False
            if ok:
                view_l.append(wc.window_id); r_l.append(rank[k]); flat.append(k)
            k += 1
    _filtered.flat = flat   # SATv2-opt: flat candidate index of every kept candidate
    stored = as_candidate_idx(cands)
    if stored is not None:
        idx_l = stored[np.asarray(flat, np.int64)]
    else:
        all_idx = [a for wc in cands for a in wc.idx]
        idx_l = [all_idx[f] for f in flat]
    return idx_l, np.asarray(view_l), np.asarray(r_l, np.float32)


def _pairwise(idx_l, V, stride):
    idx_l = list(idx_l)
    n = len(idx_l)
    rows = np.concatenate([np.full(a.size, i, np.int64) for i, a in enumerate(idx_l)])
    cols = np.concatenate(idx_l)
    if stride > 1:
        keep = (cols % stride) == 0
        rows, cols = rows[keep], cols[keep]
    C = sp.csr_matrix((np.ones(rows.size, np.float32), (rows, cols)), shape=(n, V))
    size = np.maximum(np.asarray(C.sum(1)).ravel(), 1)
    return (C @ C.T).tocsr(), size


def build_hypotheses(cands, V, vox_xyz, rank, step, radius, p: FusionParams, cache: Optional[dict] = None, stride: int = 2):
    """Clusters + fused masks + per-cluster scores; cached per (filters) and (filters, tau)."""
    cache = {} if cache is None else cache
    fkey = ("f", p.conf_thr, p.boundary_filter, p.ground_filter)
    if fkey not in cache:
        idx_l, view, r = _filtered(cands, rank, p)
        from segmentanytreev2 import rank as _rank
        ov = _rank.LAST_OVERLAP
        if idx_l and _rank._FAST and ov.get("stride") == stride and ov.get("n") == sum(len(wc.idx) for wc in cands) \
                and ov.get("tau_keep", 0.0) <= p.tau:
            # SATv2-opt: the filtered candidates' overlaps are a sub-matrix of the consensus overlaps (same stride)
            f = np.asarray(_filtered.flat, np.int64)
            P = ov["inter"][f][:, f].tocsr()
            size = np.maximum(ov["size"][f], 1)
        else:
            P, size = _pairwise(idx_l, V, stride) if idx_l else (None, None)
        cache[fkey] = (idx_l, view, r, P, size)
    idx_l, view, r, P, size = cache[fkey]
    hkey = fkey + ("h", p.tau, p.rho)
    if hkey in cache:
        return cache[hkey]
    hyps = []
    if idx_l:
        n_rot = max(len(np.unique(view % 100)), 1)
        order = np.argsort(-r, kind="stable")
        assigned = np.zeros(len(idx_l), bool)
        centers = window_centers(vox_xyz[:, :2], step)
        tree = cKDTree(centers)
        if _FAST_HYP:
            hyps = _hypotheses_two_pass(order, P, size, idx_l, view, r, vox_xyz, tree, radius, n_rot, p)
            cache[hkey] = hyps
            return hyps
        for s_ in order:
            if assigned[s_]:
                continue
            lo, hi = P.indptr[s_], P.indptr[s_ + 1]
            j, it = P.indices[lo:hi], P.data[lo:hi]
            iou = it / (size[s_] + size[j] - it)
            mem = j[(iou >= p.tau) & ~assigned[j]]
            mem = np.unique(np.concatenate([[s_], mem]))
            assigned[mem] = True
            allv = np.concatenate([idx_l[m] for m in mem])
            u, c = np.unique(allv, return_counts=True)
            fused = u[c >= p.rho * len(mem)]
            if fused.size == 0:
                fused = idx_l[s_]
            cover = len(tree.query_ball_point(vox_xyz[idx_l[s_], :2].mean(0), r=radius - 1.0)) * n_rot
            support = min(len(np.unique(view[mem])) / max(cover, 1), 1.0)
            hyps.append({"mask": fused, "n": len(mem), "seed": float(r[s_]), "mean": float(r[mem].mean()),
                         "cons": float(r[mem].mean() * support)})
    cache[hkey] = hyps
    return hyps


def _hypotheses_two_pass(order, P, size, idx_l, view, r, vox_xyz, tree, radius, n_rot, p):
    """SATv2-opt: the leader clustering (sequential, it depends on earlier assignments) first, then each cluster's
    fused mask, support and scores in worker threads. Same clusters, same values, same order as the single loop."""
    from concurrent.futures import ThreadPoolExecutor
    assigned = np.zeros(len(idx_l), bool)
    clusters = []
    for s_ in order:
        if assigned[s_]:
            continue
        lo, hi = P.indptr[s_], P.indptr[s_ + 1]
        j, it = P.indices[lo:hi], P.data[lo:hi]
        iou = it / (size[s_] + size[j] - it)
        mem = j[(iou >= p.tau) & ~assigned[j]]
        mem = np.unique(np.concatenate([[s_], mem]))
        assigned[mem] = True
        clusters.append((s_, mem))

    def one(c):
        s_, mem = c
        allv = np.concatenate([idx_l[m] for m in mem])
        u, cnt = np.unique(allv, return_counts=True)
        fused = u[cnt >= p.rho * len(mem)]
        if fused.size == 0:
            fused = idx_l[s_]
        cover = len(tree.query_ball_point(vox_xyz[idx_l[s_], :2].mean(0), r=radius - 1.0)) * n_rot
        support = min(len(np.unique(view[mem])) / max(cover, 1), 1.0)
        return {"mask": fused, "n": len(mem), "seed": float(r[s_]), "mean": float(r[mem].mean()),
                "cons": float(r[mem].mean() * support)}
    with ThreadPoolExecutor(int(os.environ.get("SATV2_OPT_THREADS", "8"))) as ex:
        return list(ex.map(one, clusters))


def select_hypotheses(hyps, V, vox_counts, sem_final, p: FusionParams, info: Optional[dict] = None):
    """info (optional, filled in place): 'rank' = selection score of each final instance id (index = id)."""
    label = np.full(V, -1, np.int32)
    hyps = [h for h in hyps if h["n"] >= p.min_cluster and h[p.score_mode] >= p.score_thr]
    if info is not None:
        info["rank"] = np.zeros(1, np.float32)
    if not hyps:
        return label
    masks = [h["mask"] for h in hyps]
    sc = np.array([h[p.score_mode] for h in hyps])
    sizes = np.array([m.size for m in masks])
    order = np.lexsort((-sizes, -sc))
    taken = np.zeros(V, bool)
    kept_o = set()
    rank_of = [0.0]
    nid = 1
    for o in order:
        idx = masks[o]
        if taken[idx].mean() > p.global_overlap:
            continue
        free = idx[~taken[idx]]
        taken[free] = True
        label[free] = nid
        kept_o.add(o); rank_of.append(float(sc[o])); nid += 1
    if p.carve_thr is not None:
        inst_w = np.bincount(label[label > 0], minlength=nid + len(order)).astype(np.float64)
        carved = set()
        for o in order:
            if sc[o] < p.carve_thr or o in kept_o:
                continue
            idx = masks[o]
            lab = label[idx]
            tk = lab > 0
            if not tk.any():
                continue
            owners, inv = np.unique(lab[tk], return_inverse=True)
            ow = np.bincount(inv)
            q = int(ow.argmax()); owner = int(owners[q])
            if owner in carved or ow[q] < p.carve_owner_frac * ow.sum() or inst_w[owner] < p.carve_ratio * idx.size:
                continue
            sel = (lab == owner) | (lab <= 0)
            label[idx[sel]] = nid
            inst_w[owner] -= np.sum(sel & (lab == owner))
            if nid >= inst_w.size:
                inst_w = np.concatenate([inst_w, np.zeros(nid + 1 - inst_w.size)])
            inst_w[nid] = sel.sum(); carved.add(nid); kept_o.add(o); rank_of.append(float(sc[o])); nid += 1
    if info is not None:
        info["rank"] = np.asarray(rank_of, np.float32)
    label[sem_final == 0] = -1
    if p.min_points > 0 and nid > 1:
        pts = np.bincount(label[label > 0], weights=vox_counts[label > 0], minlength=nid)
        small = np.flatnonzero(pts[1:] < p.min_points) + 1
        if small.size:
            label[np.isin(label, small)] = -1
    return label


def fuse_and_merge(cands: List[WindowCandidates], V: int, vox_counts: np.ndarray, sem_final: np.ndarray,
                   vox_xyz: np.ndarray, rank: np.ndarray, step: float, radius: float, p: FusionParams,
                   cache: Optional[dict] = None, info: Optional[dict] = None):
    hyps = build_hypotheses(cands, V, vox_xyz, rank, step, radius, p, cache=cache)
    return select_hypotheses(hyps, V, vox_counts, sem_final, p, info=info)
