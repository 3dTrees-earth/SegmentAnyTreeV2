#!/usr/bin/env python3
"""3Dtrees command line for SegmentAnyTreeV2 (installed as /src/run.py in the 3Dtrees image).

    python /src/run.py --dataset-path input.laz --output-dir output_dir [--weights v3|v2] [--tta]

Reads one LAS/LAZ file (COPC too; its output is plain LAZ), segments individual trees with SegmentAnyTreeV2 and
writes, into --output-dir,
  <stem>_segmentanytreev2.laz   every input point and attribute, plus the instance dimension (tree id, 0 = no tree),
                                the semantic dimension (0 ground, 1 wood, 2 leaf) and the score dimension (the
                                tree's selection score from the trees table, -1 for points without a tree)
  <stem>_trees.csv              one row per tree: id, points, top position, base height, height, score
Memory: the points are read and written in chunks; the window candidates go to a temporary file in $SATV2_SPILL_DIR
(default $TMPDIR), about 6 bytes per candidate voxel id (16 GB for a 78 M point tile).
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

VERSION = "1.0.0"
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


CHUNK = int(os.environ.get("SATV2_CHUNK_POINTS", "2000000"))   # points per read/write chunk


def output_header(header, a):
    """The output header: the input's, with the three dimensions added. An input dimension of the same name is
    replaced when its type differs (instance uint32, 0 = no tree; semantic uint8; score float32, -1 = no tree).
    COPC input (a LAZ 1.4 file with an octree index) is written as plain LAZ with the same points in the same order:
    the COPC info VLR and hierarchy EVLR, which laspy cannot write, are dropped."""
    import copy
    import laspy
    import numpy as np
    h = copy.deepcopy(header)
    extra = {d.name: d for d in h.point_format.extra_dimensions}
    for name, typ in ((a.instance_dim, np.uint32), (a.semantic_dim, np.uint8), (a.score_dim, np.float32)):
        if name in extra and extra[name].dtype != np.dtype(typ):
            print(f"input dimension {name} ({extra[name].dtype}) is replaced by {np.dtype(typ)}", flush=True)
            h.remove_extra_dims([name])
            extra.pop(name)
        if name not in extra:
            h.add_extra_dims([laspy.ExtraBytesParams(name=name, type=typ)])
    before = len(h.vlrs) + len(h.evlrs or [])
    h.vlrs = type(h.vlrs)([v for v in h.vlrs if v.user_id != "copc"])
    if h.evlrs:
        h.evlrs = type(h.evlrs)([v for v in h.evlrs if v.user_id != "copc"])
    if len(h.vlrs) + len(h.evlrs or []) < before:
        print("COPC input: the output is written as plain LAZ (same points, same order)", flush=True)
    return h


def read_coords(src: Path):
    """Stream the input once and return its header and the local float32 coordinates (x, y, z minus their minimum),
    the same values as (xyz - xyz.min(0)).astype(float32) on the whole file, without holding the points."""
    import laspy
    import numpy as np
    with laspy.open(src) as r:
        header = r.header
        raw = np.empty((header.point_count, 3), np.int32)
        o = 0
        for pts in r.chunk_iterator(CHUNK):
            k = len(pts)
            if o + k > raw.shape[0]:
                raw = np.concatenate([raw, np.empty((o + k - raw.shape[0], 3), np.int32)])
            for d, f in enumerate(("X", "Y", "Z")):
                raw[o:o + k, d] = pts.array[f]
            o += k
    raw = raw[:o]
    coord = np.empty((o, 3), np.float32)
    for d in range(3):
        v = raw[:, d] * header.scales[d] + header.offsets[d]     # float64, as laspy's scaled x, y, z
        if o:
            coord[:, d] = v - v.min()
        del v
    return header, coord


def write_outputs(src: Path, header, inst, sem, scores, a):
    """Stream the input a second time and write <stem>_segmentanytreev2.laz (every input point and attribute plus
    the three dimensions) and <stem>_trees.csv; only one chunk of points is in memory at a time."""
    import laspy
    import numpy as np
    from segmentanytreev2.predict import TreeStats
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(src)
    dst = out_dir / f"{stem}_segmentanytreev2.laz"
    h = output_header(header, a)
    table = point_scores(np.arange(len(scores)), scores)
    stats = TreeStats(len(scores) - 1)
    with laspy.open(src) as r, open(dst, "wb") as fh:
        with laspy.LasWriter(fh, h, do_compress=True, closefd=False) as w:
            o = 0
            for pts in r.chunk_iterator(CHUNK):
                k = len(pts)
                rec = laspy.ScaleAwarePointRecord.zeros(k, header=h)
                names = set(rec.array.dtype.names)
                for f in pts.array.dtype.names:
                    if f in names:
                        rec.array[f] = pts.array[f]
                ins = np.asarray(inst[o:o + k])
                rec[a.instance_dim] = ins.astype(np.uint32)
                rec[a.semantic_dim] = np.asarray(sem[o:o + k]).astype(np.uint8)
                rec[a.score_dim] = table[ins.astype(np.int64)]
                stats.update(np.column_stack([np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)]), ins)
                w.write_points(rec)
                o += k
            if h.version.minor >= 4 and h.evlrs is not None:
                w.write_evlrs(h.evlrs)
    rows = stats.rows(scores)
    with open(out_dir / f"{stem}_trees.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["tree_id", "n_points", "top_x", "top_y", "top_z", "base_z", "height_m", "score"])
        wr.writeheader()
        wr.writerows(rows)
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

    import numpy as np
    import torch

    try:
        header, coord = read_coords(src)
    except Exception as e:  # noqa: BLE001 - any reader failure is a refusal of the input
        return refuse(2, f"cannot read {src.name}: {type(e).__name__}: {e}")
    n = coord.shape[0]
    standard = set(header.point_format.standard_dimension_names)
    for name in (a.instance_dim, a.semantic_dim, a.score_dim):
        if name in standard:
            return refuse(2, f"dimension name '{name}' is a standard LAS dimension; choose another name")
    if n == 0:   # an empty tile is valid input: write the empty output with the three dimensions, no GPU needed
        print(f"SegmentAnyTreeV2 {VERSION}: {src.name} contains no points; writing an empty output", flush=True)
        write_outputs(src, header, np.zeros(0, np.int64), np.zeros(0, np.uint8), np.zeros(1), a)
        return 0
    if not torch.cuda.is_available():
        return refuse(3, "SegmentAnyTreeV2 needs a CUDA GPU")

    from segmentanytreev2.model import flash_supported, load_model
    from segmentanytreev2.pipeline import InferenceSettings
    from segmentanytreev2.predict import segment_coord

    t0 = time.time()
    flash = flash_supported() and not a.no_flash
    cc = torch.cuda.get_device_capability(0)
    gpu = f"{torch.cuda.get_device_name(0)} (compute capability {cc[0]}.{cc[1]})"
    print(f"SegmentAnyTreeV2 {VERSION}: {src.name}, {n:,} points, weights {a.weights}, "
          f"{'4-rotation TTA' if a.tta else 'single pass'}, {gpu}, flash-attn {'on' if flash else 'off'}", flush=True)
    model, _ = load_model(str(REPO / "configs" / "segmentanytreev2_forinstance_v3.py"),
                          str(REPO / "weights" / f"segmentanytreev2_forinstance_{a.weights}.pth"), flash=flash)
    s = InferenceSettings(tta_rot=(0.0, 90.0, 180.0, 270.0) if a.tta else (0.0,))
    hold = [coord]
    del coord    # segment_coord holds the only reference and frees the points after voxelizing
    inst, sem, scores = segment_coord(model, hold.pop(), s)

    dst, rows = write_outputs(src, header, inst, sem, scores, a)
    print(f"{len(rows)} trees, {time.time() - t0:.0f} s, peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB -> {dst.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
