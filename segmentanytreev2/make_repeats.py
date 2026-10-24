"""Build a scene_repeats JSON for weighted crop sampling from configs/scene_stats.json.

  python -m segmentanytreev2.make_repeats --mode trees --power 0.5 --max 16 --out configs/repeats_trees_p05.json

repeat_i = clip(round(K * w_i / mean(w)), 1, max) with w_i = n_trees_i**power (or area / points), K = 1 keeps the
total number of crops per epoch roughly unchanged for power 0; larger power shifts crops toward tree-rich scenes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from segmentanytreev2.scenes import REPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default=str(REPO / "configs" / "scene_stats.json"))
    ap.add_argument("--mode", default="trees", choices=["trees", "area", "points"])
    ap.add_argument("--power", type=float, default=0.5)
    ap.add_argument("--max", type=int, default=16)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all repeats (changes epoch length)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [r for r in json.loads(Path(args.stats).read_text()) if r["split"] == args.split]
    key = {"trees": "n_trees", "area": "area_m2_occupied", "points": "n_points"}[args.mode]
    w = np.array([max(r[key], 1) for r in rows], dtype=np.float64) ** args.power
    rep = np.clip(np.round(args.scale * w / w.mean()), 1, args.max).astype(int)
    out = {r["name"]: int(k) for r, k in zip(rows, rep)}
    Path(args.out).write_text(json.dumps(out, indent=1))
    tot = rep.sum()
    print(f"{len(rows)} scenes -> {tot} entries per loop; top: " +
          ", ".join(f"{r['name']}={k}" for r, k in sorted(zip(rows, rep), key=lambda t: -t[1])[:8]))
    trees = np.array([r["n_trees"] for r in rows])
    print(f"share of crops from scenes with >1000 trees: {rep[trees > 1000].sum() / tot:.2%} "
          f"(they hold {trees[trees > 1000].sum() / trees.sum():.2%} of trees)")


if __name__ == "__main__":
    main()
