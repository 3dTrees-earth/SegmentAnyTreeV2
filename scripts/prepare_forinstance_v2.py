#!/usr/bin/env python3
"""Build the FOR-instanceV2 benchmark (48 train / 17 val / 29 test scenes) from its public release.

The data are published with ForestFormer3D on Zenodo (record 16742708, https://zenodo.org/records/16742708):
download and unzip `train_val_data.zip` and `test_data.zip`, then

    python scripts/prepare_forinstance_v2.py --zenodo <dir with train_val_data/ and test_data/> --out data/FOR-instanceV2

The split of every PLY file is given by its name suffix (_train, _val, _test). The resulting scenes are
point-for-point identical to the ones used in the paper (coordinates are stored relative to each file's minimum).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segmentanytreev2.prepare import convert  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zenodo", required=True, help="directory containing train_val_data/ and test_data/")
    ap.add_argument("--out", default=str(REPO / "data" / "FOR-instanceV2"))
    args = ap.parse_args()
    expected = json.loads((REPO / "configs" / "forinstance_v2_scenes.json").read_text())
    plys = sorted(Path(args.zenodo).glob("*/*.ply"))
    if not plys:
        raise SystemExit(f"no PLY files under {args.zenodo}/*/ (unzip train_val_data.zip and test_data.zip there)")
    done = {"train": [], "val": [], "test": []}
    for f in plys:
        split = f.stem.rsplit("_", 1)[-1]
        if split not in done:
            print(f"skipping {f.name}: no _train/_val/_test suffix")
            continue
        n, t = convert(f, Path(args.out) / split / f.stem)
        done[split].append(f.stem)
        print(f"{split}/{f.stem}: {n / 1e6:.2f} M points, {t} trees", flush=True)
    for split, names in expected.items():
        missing = sorted(set(names) - set(done[split]))
        print(f"{split}: {len(done[split])} scenes" + (f", MISSING {missing}" if missing else ""))


if __name__ == "__main__":
    main()
