"""Convert labelled point clouds (LAS/LAZ/PLY) into the scene layout used for training and evaluation.

    python -m segmentanytreev2.prepare plots/*.laz --out data/my_dataset --split train
    python -m segmentanytreev2.prepare plots/ --out data/my_dataset --split val \\
        --semantic-field classification --semantic-map 2:1,4:3,5:3,20:2 --instance-field treeID

Each input file becomes <out>/<split>/<file stem>/ with
    coord.npy     (N, 3) float32, coordinates minus the file's minimum (the model only sees local coordinates)
    segment.npy   (N,)   int32,   1 ground, 2 wood, 3 leaf, 0 unlabelled
    instance.npy  (N,)   int32,   tree id (> 0), 0 for points that belong to no tree
    offset.npy    (3,)   float64, the subtracted minimum (to restore original coordinates)

Semantic labels: by default the field 'semantic_seg' (FOR-instance) is used as is (1 ground, 2 wood, 3 leaf).
Use --semantic-map to translate other codes, e.g. ASPRS classes '2:1,3:3,4:3,5:3' (ground, vegetation as leaf);
codes not in the map become 0 (unlabelled, ignored by the losses). Points of a tree that carry no wood/leaf
class are still part of the tree instance.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from segmentanytreev2.io import read_point_cloud

SEMANTIC_FIELDS = ("semantic_seg", "segment", "semantic", "classification")
INSTANCE_FIELDS = ("treeID", "treeid", "tree_id", "instance", "instance_id", "PredInstance")


def pick(fields: dict, wanted: str | None, candidates, what: str):
    if wanted:
        if wanted not in fields:
            raise KeyError(f"field '{wanted}' not found; available: {sorted(fields)}")
        return fields[wanted]
    for c in candidates:
        if c in fields:
            return fields[c]
    raise KeyError(f"no {what} field found (tried {candidates}); available: {sorted(fields)}; set --{what}-field")


def convert(path: Path, out_dir: Path, semantic_field=None, instance_field=None, semantic_map=None):
    pc = read_point_cloud(path)
    offset = pc.xyz.min(0)
    coord = (pc.xyz - offset).astype(np.float32)
    sem = np.asarray(pick(pc.fields, semantic_field, SEMANTIC_FIELDS, "semantic")).astype(np.int64).reshape(-1)
    if semantic_map:
        lut = np.zeros(max(int(sem.max(initial=0)), max(k for k, _ in semantic_map)) + 1, np.int64)
        for src, dst in semantic_map:
            lut[src] = dst
        sem = np.where(sem >= 0, lut[np.clip(sem, 0, lut.size - 1)], 0)
    sem = np.where((sem >= 1) & (sem <= 3), sem, 0).astype(np.int32)
    inst = np.asarray(pick(pc.fields, instance_field, INSTANCE_FIELDS, "instance")).astype(np.int64).reshape(-1)
    inst = np.where(inst > 0, inst, 0).astype(np.int32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "coord.npy", coord)
    np.save(out_dir / "segment.npy", sem)
    np.save(out_dir / "instance.npy", inst)
    np.save(out_dir / "offset.npy", offset)
    return coord.shape[0], int(np.unique(inst[inst > 0]).size)


def parse_map(s: str):
    if not s:
        return None
    return [tuple(int(v) for v in kv.split(":")) for kv in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="LAS/LAZ/PLY files or directories")
    ap.add_argument("--out", required=True, help="dataset root")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--semantic-field", default=None)
    ap.add_argument("--instance-field", default=None)
    ap.add_argument("--semantic-map", default="", help="comma list src:dst with dst 1 ground, 2 wood, 3 leaf")
    args = ap.parse_args()
    files = []
    for x in args.inputs:
        p = Path(x)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in (".las", ".laz", ".ply")) if p.is_dir() else [p]
    smap = parse_map(args.semantic_map)
    for f in files:
        n, t = convert(f, Path(args.out) / args.split / f.stem, args.semantic_field, args.instance_field, smap)
        print(f"{args.split}/{f.stem}: {n / 1e6:.2f} M points, {t} trees", flush=True)


if __name__ == "__main__":
    main()
