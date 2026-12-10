#!/usr/bin/env python3
"""3Dtrees command line for SegmentAnyTreeV2 (installed as /src/run.py in the 3Dtrees image).

    python /src/run.py --dataset-path input.laz --output-dir output_dir [--weights v3|v2] [--tta]

Reads one LAS/LAZ file (COPC too; its output is plain LAZ), segments individual trees with SegmentAnyTreeV2 and
writes, into --output-dir,
  <stem>_segmentanytreev2.laz   every input point and attribute, plus the instance dimension (tree id, 0 = no tree),
                                the semantic dimension (0 ground, 1 wood, 2 leaf) and the score dimension (the
                                tree's selection score from the trees table, -1 for points without a tree)
  <stem>_trees.csv              one row per tree: id, points, top position, base height, height, score
Exit codes: 0 done (also for a tile with no points or no trees), 2 input refused (unreadable, not LAS/LAZ), 3 no CUDA GPU.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
REPO = Path(os.environ.get("SATV2_REPO", "/opt/segmentanytreev2"))
sys.path.insert(0, str(REPO))

VERSION = "2.0.0"
UPSTREAM = "SmartForest-no/SegmentAnyTreeV2@40f82a8"
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}\Z")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"SegmentAnyTreeV2 {VERSION} (3Dtrees, {UPSTREAM})")
    ap.add_argument("--dataset-path", required=True, help="input LAS or LAZ file")
    ap.add_argument("--output-dir", required=True, help="output directory (created if missing)")
    ap.add_argument("--weights", choices=["v3", "v2"], default="v3",
                    help="v3: trained on FOR-instance v3 (default); v2: trained on the FOR-instanceV2 training split only")
    ap.add_argument("--tta", action="store_true", help="4 rotations about the vertical axis: about 4x slower")
    ap.add_argument("--instance-dim", default="PredInstance_SATv2", help="name of the tree id dimension")
    ap.add_argument("--semantic-dim", default="PredSemantic_SATv2", help="name of the semantic class dimension")
    ap.add_argument("--score-dim", default="PredScore_SATv2",
                    help="name of the per-point tree score dimension (-1 for points without a tree)")
    ap.add_argument("--no-flash", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def point_scores(inst, scores):
    """Per-point tree score: the score of the point's tree as written to the trees table (rounded to 4 decimals,
    as tree_table does), -1 for points without a tree (id 0). scores[k] is the score of tree k, scores[0] unused."""
    import numpy as np
    table = np.array([round(float(v), 4) for v in scores], dtype=np.float32)
    table[0] = -1.0
    return table[np.asarray(inst, dtype=np.int64)]


def refuse(code: int, msg: str) -> int:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    return code


def output_stem(src: Path) -> str:
    """File stem for the outputs: 'plot.copc.laz' gives 'plot', as 'plot.laz' does."""
    stem = src.stem
    return stem[:-5] if stem.lower().endswith(".copc") else stem


def drop_copc(las) -> bool:
    """COPC input (a LAZ 1.4 file with an octree index): the output is written as plain LAZ with the same points in
    the same order, so the COPC info VLR and hierarchy EVLR, which laspy cannot write, are dropped. True if any was."""
    before = len(las.header.vlrs) + len(las.evlrs or [])
    las.header.vlrs = type(las.header.vlrs)([v for v in las.header.vlrs if v.user_id != "copc"])
    if las.evlrs:
        las.evlrs = type(las.evlrs)([v for v in las.evlrs if v.user_id != "copc"])
    return len(las.header.vlrs) + len(las.evlrs or []) < before


def write_outputs(las, xyz, inst, sem, scores, a, src: Path):
    """Add the three dimensions to the input points and write <stem>_segmentanytreev2.laz and <stem>_trees.csv.
    An input dimension of the same name is replaced when its type differs (instance uint32, 0 = no tree;
    semantic uint8; score float32, -1 = no tree)."""
    import laspy
    import numpy as np
    from segmentanytreev2.predict import tree_table
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = {d.name: d for d in las.point_format.extra_dimensions}
    for name, typ in ((a.instance_dim, np.uint32), (a.semantic_dim, np.uint8), (a.score_dim, np.float32)):
        if name in extra and extra[name].dtype != np.dtype(typ):
            print(f"input dimension {name} ({extra[name].dtype}) is replaced by {np.dtype(typ)}", flush=True)
            las.remove_extra_dims([name])
            extra.pop(name)
        if name not in extra:
            las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=typ))
    las[a.instance_dim] = inst.astype(np.uint32)
    las[a.semantic_dim] = sem.astype(np.uint8)
    las[a.score_dim] = point_scores(inst, scores)
    stem = output_stem(src)
    dst = out_dir / f"{stem}_segmentanytreev2.laz"
    if drop_copc(las):
        print("COPC input: the output is written as plain LAZ (same points, same order)", flush=True)
    las.write(dst)
    rows = tree_table(xyz, inst, scores)
    with open(out_dir / f"{stem}_trees.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["tree_id", "n_points", "top_x", "top_y", "top_z", "base_z", "height_m", "score"])
        w.writeheader()
        w.writerows(rows)
    return dst, rows


def main(argv=None) -> int:
    a = parse_args(argv)
    src = Path(a.dataset_path)
    if src.suffix.lower() not in (".las", ".laz"):
        return refuse(2, f"input must be a .las or .laz file: {src.name}")
    for n in (a.instance_dim, a.semantic_dim, a.score_dim):
        if not NAME.match(n):
            return refuse(2, f"invalid dimension name '{n}' (letters, digits, underscore; max 32 characters)")
    if len({a.instance_dim, a.semantic_dim, a.score_dim}) < 3:
        return refuse(2, "instance, semantic and score dimension names must differ")

    import laspy
    import numpy as np
    import torch

    try:
        las = laspy.read(src)
    except Exception as e:  # noqa: BLE001 - any reader failure is a refusal of the input
        return refuse(2, f"cannot read {src.name}: {type(e).__name__}: {e}")
    n = len(las.points)
    standard = set(las.point_format.standard_dimension_names)
    for name in (a.instance_dim, a.semantic_dim, a.score_dim):
        if name in standard:
            return refuse(2, f"dimension name '{name}' is a standard LAS dimension; choose another name")
    if n == 0:   # an empty tile is valid input: write the empty output with the three dimensions, no GPU needed
        print(f"SegmentAnyTreeV2 {VERSION}: {src.name} contains no points; writing an empty output", flush=True)
        write_outputs(las, np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.uint8), np.zeros(1), a, src)
        return 0
    if not torch.cuda.is_available():
        return refuse(3, "SegmentAnyTreeV2 needs a CUDA GPU")

    from segmentanytreev2.model import flash_supported, load_model
    from segmentanytreev2.pipeline import InferenceSettings
    from segmentanytreev2.predict import segment_points

    t0 = time.time()
    flash = flash_supported() and not a.no_flash
    cc = torch.cuda.get_device_capability(0)
    gpu = f"{torch.cuda.get_device_name(0)} (compute capability {cc[0]}.{cc[1]})"
    print(f"SegmentAnyTreeV2 {VERSION}: {src.name}, {n:,} points, weights {a.weights}, "
          f"{'4-rotation TTA' if a.tta else 'single pass'}, {gpu}, flash-attn {'on' if flash else 'off'}", flush=True)
    model, _ = load_model(str(REPO / "configs" / "segmentanytreev2_forinstance_v3.py"),
                          str(REPO / "weights" / f"segmentanytreev2_forinstance_{a.weights}.pth"), flash=flash)
    s = InferenceSettings(tta_rot=(0.0, 90.0, 180.0, 270.0) if a.tta else (0.0,))
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).astype(np.float64)
    inst, sem, scores = segment_points(model, xyz, s)

    dst, rows = write_outputs(las, xyz, inst, sem, scores, a, src)
    print(f"{len(rows)} trees, {time.time() - t0:.0f} s, peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB -> {dst.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
