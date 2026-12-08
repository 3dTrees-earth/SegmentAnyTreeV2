"""Evaluate SegmentAnyTreeV2 on a labelled split (default: the 29 FOR-instanceV2 test scenes of the paper).

    python -m segmentanytreev2.evaluate --split test --out runs/eval/test
    python -m segmentanytreev2.evaluate --split test --scenes CULS,SCION     # a subset (name prefixes)
    python -m segmentanytreev2.evaluate --split val --subset all --data-root data/my_dataset

Metrics (ForestFormer3D evaluation protocol, IoU 0.5, pooled over scenes): precision, recall and F1 from summed
TP/FP/FN; MWCov / MUCov (plot means of the GT-point-weighted and unweighted best IoU); semantic IoU per class.
Writes <out>/scenes.csv (one row per scene) and <out>/summary.json; with --save-labels also
<out>/labels/<scene>.npz (pred_instance, pred_semantic per point).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from segmentanytreev2.metrics import aggregate, evaluate_scene
from segmentanytreev2.model import flash_supported, load_model
from segmentanytreev2.pipeline import InferenceSettings, fuse, semantic_from_votes, window_candidates
from segmentanytreev2.predict import DEFAULT_CONFIG, DEFAULT_WEIGHTS
from segmentanytreev2.scenes import list_scenes
from segmentanytreev2.voxel import voxelize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--subset", default="v2", choices=["v2", "all"],
                    help="v2: the FOR-instanceV2 scenes of the split (paper benchmark); all: every scene directory")
    ap.add_argument("--data-root", default="", help="dataset root (default: $SATV2_DATA or data/FOR-instanceV2)")
    ap.add_argument("--scenes", default="", help="comma-separated scene names or name prefixes")
    ap.add_argument("--out", default="runs/eval/latest")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--grid", type=float, default=0.1, help="voxel size of the model (0.1 m reported, 0.2 m base)")
    ap.add_argument("--tta", action="store_true", help="4 rotations about z")
    ap.add_argument("--no-flash", action="store_true")
    ap.add_argument("--save-labels", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("SegmentAnyTreeV2 inference needs a CUDA GPU")
    s = InferenceSettings(grid=args.grid, tta_rot=(0.0, 90.0, 180.0, 270.0) if args.tta else (0.0,))
    scenes = list_scenes(args.split, args.subset, data_root=args.data_root or None,
                         names=[x for x in args.scenes.split(",") if x])
    out = Path(args.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    flash = not args.no_flash and flash_supported()
    if not args.no_flash and not flash:
        print("flash-attn not available on this GPU: running without it (same model, fp32 attention)", flush=True)
    model, _ = load_model(args.config, args.weights, flash=flash)
    print(f"{len(scenes)} scenes ({args.split}, {args.subset})", flush=True)
    results, rows = [], []
    for sc in scenes:
        t0 = time.time()
        coord, segment, instance = sc.load()
        vs = voxelize(coord, s.grid, rep="mean")
        cands, sem_acc, n_win = window_candidates(model, vs, s)
        sem_vox = semantic_from_votes(sem_acc)
        label_vox, _ = fuse(cands, vs, sem_vox, s)
        inst_pred = label_vox[vs.inverse]
        seg_pred = sem_vox[vs.inverse]
        seg_gt = segment.astype(np.int32) - 1
        seg_gt[segment <= 0] = -1
        m = evaluate_scene(sc.name, seg_gt, instance, seg_pred, inst_pred)
        results.append(m)
        rows.append({"scene": sc.name, "region": sc.region, "n_points": m.n_points, "n_gt": m.n_gt, "tp": m.tp,
                     "fp": m.fp, "fn": m.fn, "precision": round(m.precision, 4), "recall": round(m.recall, 4),
                     "f1": round(m.f1, 4), "mw_cov": round(m.mw_cov, 4), "mu_cov": round(m.mu_cov, 4),
                     "miou": round(m.sem_miou, 4), "seconds": round(time.time() - t0, 1)})
        if args.save_labels:
            np.savez_compressed(out / "labels" / f"{sc.name}.npz", pred_instance=np.maximum(inst_pred, 0).astype(np.int32),
                                pred_semantic=seg_pred.astype(np.uint8))
        print(f"[{sc.name}] TP/FP/FN {m.tp}/{m.fp}/{m.fn}  P/R/F1 {m.precision:.3f}/{m.recall:.3f}/{m.f1:.3f}  "
              f"MWCov {m.mw_cov:.3f}  mIoU {m.sem_miou:.3f}  ({rows[-1]['seconds']:.0f} s, {n_win} windows)", flush=True)
        with open(out / "scenes.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    agg = aggregate(results)
    (out / "summary.json").write_text(json.dumps({"settings": vars(args), "aggregate": agg}, indent=1))
    print(f"\nPOOLED over {agg['n_scenes']} scenes: TP/FP/FN {agg['tp']}/{agg['fp']}/{agg['fn']}  "
          f"precision {100 * agg['precision']:.2f}  recall {100 * agg['recall']:.2f}  F1 {100 * agg['f1']:.2f}  "
          f"MWCov {100 * agg['cov_plot_mean_mwcov']:.2f}  MUCov {100 * agg['mucov_plot_mean']:.2f}  "
          f"mIoU {100 * agg['sem_miou']:.2f}")


if __name__ == "__main__":
    main()
