"""Plot-level inference of SegmentAnyTreeV2: overlapping windows, candidate extraction and hypothesis fusion.

This module holds the settings of the reported model (paper, Section 3.8) and the two steps shared by
`segmentanytreev2.predict` (any point cloud) and `segmentanytreev2.infer` / `segmentanytreev2.remerge` (benchmark
evaluation):

1. `window_candidates`: the plot is voxelized once; cylindrical windows of radius 12 m are placed on a 3 m grid;
   the network predicts semantic logits and up to Q tree masks per window; candidates with a predicted quality
   below 0.05 are dropped, masks are binarized at 0.5 and near-duplicates removed by mask NMS (IoU 0.1);
   semantic probabilities are summed over all windows that contain a voxel.
2. `fuse`: candidates are ranked by score x consensus (agreement across windows), clustered at IoU 0.5 and fused
   by majority vote; clusters are selected greedily under the global-overlap rule; ground voxels are removed from
   trees, trees with fewer than 20 points and crown fragments are discarded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import os

import numpy as np
import torch

from segmentanytreev2.fusion import FusionParams, fuse_and_merge
from segmentanytreev2.model import predict_window
from segmentanytreev2.postprocess import WindowCandidates, extract_window_candidates
from segmentanytreev2.rank import consensus
from segmentanytreev2.candstore import CandidateStore
from segmentanytreev2.voxel import VoxelScene, iter_window_members, window_centers, window_members


_OVERLAP = os.environ.get("SATV2_OPT_OVERLAP", "1") == "1"   # SATv2-opt: CPU half of extraction in worker threads
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=int(os.environ.get("SATV2_OPT_THREADS", "8")))
    return _POOL


_BATCH_VOXELS = int(os.environ.get("SATV2_OPT_BATCH_VOXELS", "400000"))   # SATv2-opt: voxels per forward pass (0 = one window at a time)
_BATCH_MAX = int(os.environ.get("SATV2_OPT_BATCH_MAX", "256"))        # SATv2-opt: windows per forward pass at most
_POST_THREADS = int(os.environ.get("SATV2_OPT_POST_THREADS", "2"))   # SATv2-opt: workers for the CPU half (overlap)
_EMPTY_CACHE_GIB = float(os.environ.get("SATV2_OPT_EMPTY_CACHE_GIB", "0"))  # SATv2-opt: free cache above this slack


@dataclass
class InferenceSettings:
    """Settings of the reported model (single pass). The paper's numbers use exactly these values."""
    grid: float = 0.1                 # voxel size (m); must match the trained model (0.1 reported, 0.2 base)
    radius: float = 12.0              # window radius (m)
    step: float = 3.0                 # spacing of window centres (m)
    max_voxels: int = 1_200_000       # random voxel cap per window (memory)
    score_min: float = 0.05           # candidate quality threshold
    nms_iou: float = 0.1              # in-window mask NMS
    mask_thr: float = 0.5             # sigmoid threshold for binary masks
    boundary_margin: float = 0.5      # candidates touching the window border (m) are marked
    tta_rot: Tuple[float, ...] = (0.0,)   # z rotations in degrees; (0, 90, 180, 270) = 4-rotation TTA
    sem_vote: str = "prob"            # semantic votes: summed softmax probabilities
    amp: str = "fp32"                 # fp32 recommended (spconv eval mode cannot mix half features with fp32 weights)
    # hypothesis fusion
    rank_thr: float = 0.1             # minimum score x consensus of a candidate
    tau: float = 0.5                  # IoU for clustering candidates of the same tree
    conf_thr: float = 0.05
    global_overlap: float = 0.1473    # a cluster is rejected if more than this share of its voxels is taken
    min_points: int = 20              # minimum points per tree
    min_tree_height: float = 1.4825   # trees whose top is less than this above the local ground are removed
    ground_filter: bool = True        # crown fragments floating above the ground are removed
    boundary_filter: bool = False


def _stored(store: CandidateStore, wc):
    """SATv2-lean: the window's candidates go to the candidate store (disk) as soon as they are extracted."""
    wc = wc.run() if hasattr(wc, "run") else wc
    wc.idx = store.put(wc.idx)
    return wc


def rotate_xy(c: np.ndarray, deg: float) -> np.ndarray:
    if deg == 0:
        return c
    a = np.deg2rad(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    out = c.copy()
    out[:, :2] = c[:, :2] @ R.T
    return out


def window_candidates(model, vs: VoxelScene, s: InferenceSettings, amp_dtype=torch.bfloat16
                      ) -> Tuple[List[WindowCandidates], np.ndarray, int]:
    """Run the network on all windows of a voxelized plot.

    Returns the window candidates, the summed semantic probabilities per voxel (V, 3) and the number of windows.
    """
    if _BATCH_VOXELS > 0:
        return _window_candidates_batched(model, vs, s, amp_dtype)
    V = vs.coord.shape[0]
    amp = s.amp != "fp32"
    centers = window_centers(vs.coord[:, :2], s.step)
    members = window_members(vs.coord[:, :2], centers, s.radius)
    sem_acc = np.zeros((V, 3), dtype=np.float32)
    store = CandidateStore(vs.coord)
    cands: List[WindowCandidates] = []
    n_win = 0
    rng = np.random.default_rng(0)
    for wi, (c, m) in enumerate(zip(centers, members)):
        if m.size == 0:
            continue
        if m.size > s.max_voxels:
            m = np.sort(rng.choice(m, s.max_voxels, replace=False))
        local = vs.coord[m].copy()
        # CenterShift(apply_z=True) on the window: xy bounding-box midpoint at the origin, lowest point at z = 0
        mn = local.min(0)
        mx = local.max(0)
        shift = np.array([(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mn[2]], dtype=np.float32)
        local -= shift
        center_local = (c - shift[:2]).astype(np.float32)
        for rot in s.tta_rot:
            inp = rotate_xy(local, rot)
            pred = predict_window(model, inp, s.grid, amp_dtype=amp_dtype, amp=amp)
            seg_logits = pred["seg_logits"]
            if s.sem_vote == "prob":
                sem_acc[m] += torch.softmax(seg_logits, -1).cpu().numpy()
            else:
                lab = seg_logits.argmax(-1).cpu().numpy()
                sem_acc[m, lab] += 1
            seg_pred = seg_logits.argmax(-1).cpu().numpy()
            wc = extract_window_candidates(
                wi * 100 + int(rot // 1) % 100, m, local, center_local, s.radius, pred["mask_logits"],
                pred["scores"], seg_pred, vs.counts[m], score_min=s.score_min, nms_iou=s.nms_iou,
                mask_thr=s.mask_thr, boundary_margin=s.boundary_margin, tree_idx=pred.get("tree_idx"))
            if _OVERLAP and hasattr(wc, "run"):
                wc = _pool().submit(_stored, store, wc)   # SATv2-opt: CPU half overlaps the next window's GPU work
            else:
                wc = _stored(store, wc)
            cands.append(wc)
            n_win += 1
            del pred, seg_logits
            if _EMPTY_CACHE_GIB > 0 and torch.cuda.is_available() and \
                    torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > _EMPTY_CACHE_GIB * 2 ** 30:
                torch.cuda.empty_cache()   # SATv2-opt: return cached blocks between windows
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cands = [c.result() if hasattr(c, "result") else c for c in cands]   # window order is kept
    return cands, sem_acc, n_win


def _prepared_windows(vs: VoxelScene, s: InferenceSettings, centers, members):
    """Yield (window id, member voxels, local coords, local centre, rotation, network input) in window order,
    exactly as the single-window loop prepares them (same voxel cap draw sequence)."""
    rng = np.random.default_rng(0)
    for wi, (c, m) in enumerate(zip(centers, members)):
        if m.size == 0:
            continue
        if m.size > s.max_voxels:
            m = np.sort(rng.choice(m, s.max_voxels, replace=False))
        local = vs.coord[m].copy()
        mn = local.min(0)
        mx = local.max(0)
        shift = np.array([(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mn[2]], dtype=np.float32)
        local -= shift
        center_local = (c - shift[:2]).astype(np.float32)
        for rot in s.tta_rot:
            yield wi, m, local, center_local, rot, rotate_xy(local, rot)


def _batches(items, budget: int, max_windows: int):
    """Pack consecutive prepared windows into batches of at most `budget` voxels (a larger window runs alone)."""
    batch, n = [], 0
    for it in items:
        k = it[5].shape[0]
        if batch and (n + k > budget or len(batch) >= max_windows):
            yield batch
            batch, n = [], 0
        batch.append(it)
        n += k
    if batch:
        yield batch


def _window_candidates_batched(model, vs: VoxelScene, s: InferenceSettings, amp_dtype=torch.bfloat16):
    """SATv2-opt (SATV2_OPT_BATCH_VOXELS > 0): window_candidates with several windows per forward pass.
    The prepared windows, their order, the per-window post-processing and the outputs are those of the
    single-window loop; only the network sees a batch. CPU preparation of the next batch runs in a thread."""
    from concurrent.futures import ThreadPoolExecutor
    from segmentanytreev2.model import predict_windows
    V = vs.coord.shape[0]
    amp = s.amp != "fp32"
    centers = window_centers(vs.coord[:, :2], s.step)
    members = iter_window_members(vs.coord[:, :2], centers, s.radius)   # computed lazily in the prep thread
    sem_acc = np.zeros((V, 3), dtype=np.float32)
    store = CandidateStore(vs.coord)
    cands: List[WindowCandidates] = []
    n_win = 0
    batches = _batches(_prepared_windows(vs, s, centers, members), _BATCH_VOXELS, _BATCH_MAX)
    with ThreadPoolExecutor(1) as prep, ThreadPoolExecutor(_POST_THREADS) as post:
        nxt = prep.submit(next, batches, None)
        while True:
            batch = nxt.result()
            if batch is None:
                break
            nxt = prep.submit(next, batches, None)
            preds = predict_windows(model, [it[5] for it in batch], s.grid, amp_dtype=amp_dtype, amp=amp)
            for (wi, m, local, center_local, rot, _), pred in zip(batch, preds):
                seg_logits = pred["seg_logits"]
                if s.sem_vote == "prob":
                    sem_acc[m] += torch.softmax(seg_logits, -1).cpu().numpy()
                else:
                    lab = seg_logits.argmax(-1).cpu().numpy()
                    sem_acc[m, lab] += 1
                seg_pred = seg_logits.argmax(-1).cpu().numpy()
                wc = extract_window_candidates(
                    wi * 100 + int(rot // 1) % 100, m, local, center_local, s.radius, pred["mask_logits"],
                    pred["scores"], seg_pred, vs.counts[m], score_min=s.score_min, nms_iou=s.nms_iou,
                    mask_thr=s.mask_thr, boundary_margin=s.boundary_margin, tree_idx=pred.get("tree_idx"))
                if _OVERLAP and hasattr(wc, "run"):
                    wc = post.submit(_stored, store, wc)   # SATv2-opt: CPU half overlaps the next batch's GPU work
                else:
                    wc = _stored(store, wc)
                cands.append(wc)
                n_win += 1
            del preds
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cands = [c.result() if hasattr(c, "result") else c for c in cands]
    return cands, sem_acc, n_win


def semantic_from_votes(sem_acc: np.ndarray) -> np.ndarray:
    """Final semantic class per voxel (0 ground, 1 wood, 2 leaf).

    The votes pass through float16, as in the stored candidates from which the paper's numbers were computed;
    voxels never covered by a window are ground.
    """
    sem = sem_acc.astype(np.float16).astype(np.float32)
    out = sem.argmax(1).astype(np.int32)
    out[sem.sum(1) == 0] = 0
    return out


def fuse(cands: List[WindowCandidates], vs: VoxelScene, sem_final: np.ndarray, s: InferenceSettings):
    """Hypothesis fusion of the window candidates. Returns the instance id per voxel (-1 none, 1..K trees) and
    the selection score of every instance (index = instance id)."""
    V = vs.coord.shape[0]
    if not cands:
        return np.full(V, -1, np.int32), np.zeros(1, np.float32)
    centers = window_centers(vs.coord[:, :2], s.step)
    cons, _, score = consensus(cands, V, vs.coord, centers, s.radius)
    rank = cons * score
    fp = FusionParams(tau=s.tau, score_mode="cons", score_thr=s.rank_thr, conf_thr=s.conf_thr,
                      boundary_filter=s.boundary_filter, ground_filter=s.ground_filter,
                      global_overlap=s.global_overlap, min_points=s.min_points, min_tree_height=s.min_tree_height)
    info: dict = {}
    label_vox = fuse_and_merge(cands, V, vs.counts, sem_final, vs.coord, rank, s.step, s.radius, fp, cache={}, info=info)
    return label_vox.astype(np.int32), info["rank"]
