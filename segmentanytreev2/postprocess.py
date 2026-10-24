"""Per-window candidate extraction and global merging (re-implementation of the original SegmentAnyTreeV2 pipeline logic
on voxels, vectorized). Candidates keep enough statistics that filters can be re-applied at merge time."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
from scipy.spatial import cKDTree


@dataclass
class WindowCandidates:
    """Masks predicted in one window, as global voxel indices."""
    window_id: int
    idx: List[np.ndarray]            # per candidate: global voxel indices (int64)
    score: np.ndarray                # (P,) model confidence
    near_boundary: np.ndarray        # (P,) bool: any voxel within margin of the cylinder edge
    ground_zdiff: np.ndarray         # (P,) min_z - local ground z (nan if no ground estimate)
    tree_height: np.ndarray          # (P,) max_z - local ground z
    n_points: np.ndarray             # (P,) points represented by the voxels
    mask_prob: Optional[np.ndarray] = None    # (P,) mean sigmoid mask prob over the candidate's voxels
    mask_margin: Optional[np.ndarray] = None  # (P,) mean (own prob - best other mask prob) over its voxels


def mask_nms(binary: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> torch.Tensor:
    """Greedy mask NMS. binary: (P,N) bool on GPU. Returns kept indices (sorted by score desc)."""
    P = binary.shape[0]
    if P == 0:
        return torch.empty(0, dtype=torch.long, device=binary.device)
    order = torch.argsort(scores, descending=True)
    b = binary[order].half()
    area = b.sum(1).float()
    inter = (b @ b.T).float()
    union = area[:, None] + area[None, :] - inter
    iou = inter / union.clamp(min=1)
    iou_np = iou.cpu().numpy()
    keep = []
    suppressed = np.zeros(P, dtype=bool)
    for i in range(P):
        if suppressed[i]:
            continue
        keep.append(i)
        suppressed |= iou_np[i] > iou_thr
        suppressed[i] = True
    return order[torch.tensor(keep, device=binary.device, dtype=torch.long)]


def extract_window_candidates(
    window_id: int,
    members: np.ndarray,            # global voxel indices of the window (N,)
    coord_local: np.ndarray,        # (N,3) local coords (xy centred on the window centre, z shifted)
    center_offset_xy: np.ndarray,   # (2,) local xy offset of the geometric cylinder centre (0,0 if centred)
    radius: float,
    mask_logits: torch.Tensor,      # (Q,N)
    scores: torch.Tensor,           # (Q,)
    seg_pred: np.ndarray,           # (N,) predicted semantic label 0 ground / 1 wood / 2 leaf
    vox_counts: np.ndarray,         # (N,) points per voxel
    score_min: float = 0.05,
    mask_thr: float = 0.5,
    nms_iou: float = 0.1,
    boundary_margin: float = 0.5,
    ground_k: int = 13,
) -> WindowCandidates:
    keep = scores > score_min
    ml = mask_logits[keep]
    sc = scores[keep]
    binary = ml > 0.0 if mask_thr == 0.5 else torch.sigmoid(ml) > mask_thr
    nonempty = binary.sum(1) > 0
    binary, sc, ml = binary[nonempty], sc[nonempty], ml[nonempty]
    kept = mask_nms(binary, sc, nms_iou)
    binary, sc, ml = binary[kept], sc[kept], ml[kept]
    P, N = binary.shape
    empty = WindowCandidates(window_id, [], np.zeros(0, np.float32), np.zeros(0, bool),
                             np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
    if P == 0:
        return empty
    # per-voxel assignment: highest-score mask containing the voxel (masks are ordered by score desc)
    weighted = binary.float() * sc[:, None]
    best_val, best = weighted.max(0)
    assigned = best_val > 0
    probs = torch.sigmoid(ml.float())
    ar = torch.arange(N, device=probs.device)
    own_p = probs[best, ar]
    if P >= 2:
        top2 = probs.topk(2, dim=0).values
        other_p = torch.where(top2[0] == own_p, top2[1], top2[0])
    else:
        other_p = torch.zeros_like(own_p)
    own_p = own_p.cpu().numpy()
    margin_v = (own_p - other_p.cpu().numpy())
    best = best.cpu().numpy()
    assigned = assigned.cpu().numpy()
    sc_np = sc.cpu().numpy().astype(np.float32)
    # group voxels by instance
    inst = np.where(assigned, best, -1)
    order = np.argsort(inst, kind="stable")
    inst_sorted = inst[order]
    start = np.searchsorted(inst_sorted, np.arange(P), side="left")
    end = np.searchsorted(inst_sorted, np.arange(P), side="right")
    r = np.hypot(coord_local[:, 0] - center_offset_xy[0], coord_local[:, 1] - center_offset_xy[1])
    near = (radius - r) <= boundary_margin
    ground_xyz = coord_local[seg_pred == 0]
    idx_list, score_l, near_l, zdiff_l, height_l, npts_l = [], [], [], [], [], []
    mprob_l, mmarg_l = [], []
    inst_min_nodes = []
    local_rows = []
    for p in range(P):
        rows = order[start[p]:end[p]]
        if rows.size == 0:
            continue
        local_rows.append(rows)
        zmin_i = rows[np.argmin(coord_local[rows, 2])]
        inst_min_nodes.append(coord_local[zmin_i])
        idx_list.append(members[rows])
        score_l.append(sc_np[p])
        near_l.append(bool(near[rows].any()))
        npts_l.append(int(vox_counts[rows].sum()))
        mprob_l.append(float(own_p[rows].mean()))
        mmarg_l.append(float(margin_v[rows].mean()))
    if not idx_list:
        return empty
    nodes = np.asarray(inst_min_nodes, dtype=np.float32)
    # ground estimate: real ground voxels, else artificial ground from instance base nodes (pipeline fallback)
    if ground_xyz.shape[0] >= ground_k:
        gpts = ground_xyz
    else:
        gpts = np.vstack([nodes, ground_xyz]) if ground_xyz.size else nodes
    tree = cKDTree(gpts[:, :2])
    k = min(ground_k, gpts.shape[0])
    d, nn = tree.query(nodes[:, :2], k=k)
    d = np.atleast_2d(d)
    nn = np.atleast_2d(nn)
    w = 1.0 / (d + 1e-6)
    w /= w.sum(1, keepdims=True)
    gz = (gpts[nn, 2] * w).sum(1)
    zdiff = nodes[:, 2] - gz
    heights = np.array([coord_local[rows, 2].max() for rows in local_rows]) - gz
    return WindowCandidates(
        window_id, idx_list, np.asarray(score_l, np.float32), np.asarray(near_l, bool),
        zdiff.astype(np.float32), heights.astype(np.float32), np.asarray(npts_l, np.int64),
        np.asarray(mprob_l, np.float32), np.asarray(mmarg_l, np.float32),
    )


@dataclass
class MergeParams:
    conf_thr: float = 0.5667
    boundary_filter: bool = True
    ground_filter: bool = True
    ground_ratio: float = 0.6041        # adaptive: remove if zdiff > ratio * tree_height
    min_tree_height: float = 1.4825
    global_overlap: float = 0.1473       # suppress if fraction of voxels already taken > this
    min_points: int = 20                 # global size filter in points
    score_mode: str = "max_conf"
    overwrite_ground: bool = True        # voxels with final semantic ground lose their instance
    point_weighted: bool = False         # overlap fraction and size order in points (original pipeline uses point indices)
    carve_thr: Optional[float] = None    # absorption-aware merge: rank value needed to carve a suppressed candidate
    carve_ratio: float = 3.0             # ... out of ONE accepted instance at least this many times larger
    carve_owner_frac: float = 0.8        # ... that holds at least this share of the candidate's taken weight


def merge_candidates(cands: List[WindowCandidates], n_vox: int, vox_counts: np.ndarray,
                     sem_final: np.ndarray, p: MergeParams, rank: np.ndarray | None = None,
                     rank_thr: float | None = None):
    """Global greedy asymmetric-overlap merge. Returns (inst_label per voxel (V,) int32 with -1 none, kept list).
    rank: optional per-candidate ordering value (flat order over cands) replacing the model score for the greedy
    order; rank_thr drops candidates whose rank value is below it."""
    scores, items = [], []
    flat = 0
    for wc in cands:
        for j, idx in enumerate(wc.idx):
            k = flat
            flat += 1
            if p.boundary_filter and wc.near_boundary[j]:
                continue
            if wc.score[j] < p.conf_thr:
                continue
            if rank is not None and rank_thr is not None and rank[k] < rank_thr:
                continue
            if p.ground_filter and np.isfinite(wc.ground_zdiff[j]):
                if wc.ground_zdiff[j] > p.ground_ratio * wc.tree_height[j] or wc.tree_height[j] < p.min_tree_height:
                    continue
            scores.append(wc.score[j] if rank is None else float(rank[k]))
            items.append((wc.window_id, j, idx))
    label = np.full(n_vox, -1, dtype=np.int32)
    if not items:
        return label, []
    scores = np.asarray(scores)
    w = vox_counts.astype(np.float64) if p.point_weighted else np.ones(n_vox)
    sizes = np.asarray([w[it[2]].sum() for it in items])
    order = np.lexsort((-sizes, -scores))
    taken = np.zeros(n_vox, dtype=bool)
    kept = []
    next_id = 1
    for o in order:
        idx = items[o][2]
        if idx.size == 0:
            continue
        wi = w[idx]
        frac = (wi * taken[idx]).sum() / max(wi.sum(), 1e-9)
        if frac > p.global_overlap:
            continue
        free = idx[~taken[idx]]
        taken[free] = True
        label[free] = next_id
        kept.append((next_id, items[o][0], items[o][1], float(scores[o])))
        next_id += 1
    if p.carve_thr is not None:
        # second pass, best-ranked first: carve small, confidently ranked candidates out of one larger owner
        inst_w = np.bincount(label[label > 0], weights=w[label > 0], minlength=next_id + len(order))
        kept_items = {(k[1], k[2]) for k in kept}
        carved_ids = set()
        for o in order:
            if scores[o] < p.carve_thr or (items[o][0], items[o][1]) in kept_items:
                continue
            idx = items[o][2]
            lab = label[idx]
            wi = w[idx]
            tk = lab > 0
            if not tk.any():
                continue
            owners, inv = np.unique(lab[tk], return_inverse=True)
            ow = np.bincount(inv, weights=wi[tk])
            k = int(ow.argmax())
            owner = int(owners[k])
            if owner in carved_ids:
                continue
            if ow[k] < p.carve_owner_frac * ow.sum():
                continue
            size_c = wi.sum()
            if inst_w[owner] < p.carve_ratio * size_c:
                continue
            sel = (lab == owner) | (lab <= 0)
            label[idx[sel]] = next_id
            inst_w[owner] -= wi[sel & (lab == owner)].sum()
            if next_id >= inst_w.size:
                inst_w = np.concatenate([inst_w, np.zeros(next_id + 1 - inst_w.size)])
            inst_w[next_id] = wi[sel].sum()
            carved_ids.add(next_id)
            kept.append((next_id, items[o][0], items[o][1], float(scores[o])))
            kept_items.add((items[o][0], items[o][1]))
            next_id += 1
    if p.overwrite_ground:
        label[sem_final == 0] = -1
    # size filter in points
    if p.min_points > 0 and kept:
        pts = np.bincount(label[label > 0], weights=vox_counts[label > 0], minlength=next_id)
        small = np.flatnonzero(pts[1:] < p.min_points) + 1
        if small.size:
            label[np.isin(label, small)] = -1
            kept = [k for k in kept if k[0] not in set(small.tolist())]
    return label, kept
