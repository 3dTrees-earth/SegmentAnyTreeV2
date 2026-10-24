"""ForestFormer3D evaluation protocol (tools/final_eval.py of ForestFormer3D), vectorized, at point level.

Instance protocol (compute_instance_metrics_canvas): evaluate the points where GT or predicted semantic is a
thing class (wood/leaf). Each instance (pred or GT) gets the binary class (ground/thing) that is the mode of its
points' semantic labels; only thing-class instances count. A prediction is TP if its best point-IoU with a GT tree
is >= 0.5, else FP; FN = GT trees - TP. Coverage: MWCov (GT-point weighted best IoU) per scene.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np


@dataclass
class SceneMetrics:
    name: str
    n_points: int
    n_gt: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mu_cov: float
    mw_cov: float
    sem_iou: list            # [ground, wood, leaf]
    sem_miou: float
    sem_inter: list
    sem_union: list

    def to_dict(self):
        return asdict(self)


def _mode_class(ids: np.ndarray, is_thing: np.ndarray, valid: np.ndarray):
    """Return dict id -> binary class (1 ground, 2 thing) by majority of points."""
    ids_v = ids[valid]
    th = is_thing[valid].astype(np.int64)
    if ids_v.size == 0:
        return {}
    uniq, inv = np.unique(ids_v, return_inverse=True)
    n_th = np.bincount(inv, weights=th, minlength=uniq.size)
    n_all = np.bincount(inv, minlength=uniq.size)
    cls = np.where(n_th * 2 > n_all, 2, 1)  # mode of a binary variable; ties -> ground (np.bincount argmax -> first)
    # replicate argmax tie behaviour: counts[ground] >= counts[thing] -> ground
    cls = np.where(n_th > n_all - n_th, 2, 1)
    return dict(zip(uniq.tolist(), cls.tolist()))


def evaluate_scene(name: str, seg_gt: np.ndarray, inst_gt: np.ndarray, seg_pred: np.ndarray,
                   inst_pred: np.ndarray, iou_thr: float = 0.5, per_gt: bool = False):
    """Labels: seg_* in {0 ground,1 wood,2 leaf,-1 unknown}; inst_gt > 0 tree ids; inst_pred > 0 ids."""
    seg_gt = seg_gt.astype(np.int64)
    seg_pred = seg_pred.astype(np.int64)
    gt_thing = (seg_gt == 1) | (seg_gt == 2)
    pr_thing = (seg_pred == 1) | (seg_pred == 2)
    idxc = gt_thing | pr_thing
    g = np.where(inst_gt > 0, inst_gt, -1).astype(np.int64)[idxc]
    pp = np.where(inst_pred > 0, inst_pred, -1).astype(np.int64)[idxc]
    gth = gt_thing[idxc]
    pth = pr_thing[idxc]
    gt_cls = _mode_class(g, gth, g >= 0)
    pr_cls = _mode_class(pp, pth, pp >= 0)
    gt_ids = np.array([i for i, c in gt_cls.items() if c == 2], dtype=np.int64)
    pr_ids = np.array([i for i, c in pr_cls.items() if c == 2], dtype=np.int64)
    gt_sizes = dict(zip(*np.unique(g[g >= 0], return_counts=True))) if (g >= 0).any() else {}
    pr_sizes = dict(zip(*np.unique(pp[pp >= 0], return_counts=True))) if (pp >= 0).any() else {}
    # intersections
    both = (g >= 0) & (pp >= 0)
    inter = {}
    if both.any():
        key = pp[both] * (g.max() + 2) + g[both]
        uk, cnt = np.unique(key, return_counts=True)
        pk = uk // (g.max() + 2)
        gk = uk % (g.max() + 2)
        inter = {(int(a), int(b)): int(c) for a, b, c in zip(pk, gk, cnt)}
    gt_set = set(gt_ids.tolist())
    pr_set = set(pr_ids.tolist())
    # coverage per GT thing instance
    best_gt = {gid: (0.0, -1) for gid in gt_set}
    best_pr = {pid: (0.0, -1) for pid in pr_set}
    for (pid, gid), it in inter.items():
        if pid not in pr_set or gid not in gt_set:
            continue
        union = pr_sizes[pid] + gt_sizes[gid] - it
        iou = it / union if union > 0 else 0.0
        if iou > best_gt[gid][0]:
            best_gt[gid] = (iou, pid)
        if iou > best_pr[pid][0]:
            best_pr[pid] = (iou, gid)
    tp = sum(1 for pid in pr_set if best_pr[pid][0] >= iou_thr)
    fp = len(pr_set) - tp
    fn = len(gt_set) - tp
    n_gt = len(gt_set)
    if gt_set:
        covs = np.array([best_gt[gid][0] for gid in gt_ids])
        w = np.array([gt_sizes[gid] for gid in gt_ids], dtype=np.float64)
        mu_cov = float(covs.mean())
        mw_cov = float((covs * w).sum() / w.sum())
    else:
        mu_cov = mw_cov = 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / n_gt if n_gt > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    # semantic IoU (points with GT label)
    valid = seg_gt >= 0
    inter_s, union_s = [], []
    for c in range(3):
        a = seg_gt[valid] == c
        b = seg_pred[valid] == c
        inter_s.append(int((a & b).sum()))
        union_s.append(int((a | b).sum()))
    iou_s = [i / u if u > 0 else float("nan") for i, u in zip(inter_s, union_s)]
    sm = SceneMetrics(name, int(seg_gt.shape[0]), n_gt, tp, fp, fn, prec, rec, f1, mu_cov, mw_cov,
                      iou_s, float(np.nanmean(iou_s)), inter_s, union_s)
    extra = None
    if per_gt:
        extra = {int(gid): {"size": int(gt_sizes[gid]), "best_iou": float(best_gt[gid][0]),
                            "best_pred": int(best_gt[gid][1]),
                            "best_pred_size": int(pr_sizes.get(best_gt[gid][1], 0))} for gid in gt_ids}
        extra_pr = {int(pid): {"size": int(pr_sizes[pid]), "best_iou": float(best_pr[pid][0]),
                               "best_gt": int(best_pr[pid][1])} for pid in pr_ids}
        return sm, extra, extra_pr
    return sm


def aggregate(scene_metrics: list) -> Dict:
    tp = sum(m.tp for m in scene_metrics)
    fp = sum(m.fp for m in scene_metrics)
    fn = sum(m.fn for m in scene_metrics)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    inter = np.sum([m.sem_inter for m in scene_metrics], axis=0)
    union = np.sum([m.sem_union for m in scene_metrics], axis=0)
    iou = inter / np.maximum(union, 1)
    return {
        "n_scenes": len(scene_metrics), "tp": tp, "fp": fp, "fn": fn, "n_gt": tp + fn,
        "precision": prec, "recall": rec, "f1": f1,
        "cov_plot_mean_mwcov": float(np.mean([m.mw_cov for m in scene_metrics])),
        "mucov_plot_mean": float(np.mean([m.mu_cov for m in scene_metrics])),
        "sem_iou": iou.tolist(), "sem_miou": float(iou.mean()),
    }
