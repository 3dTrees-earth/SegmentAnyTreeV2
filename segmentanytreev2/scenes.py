"""Scene discovery and loading for the FOR-instance NumPy layout.

A dataset root holds one directory per split, and one directory per scene:

    <data root>/<split>/<scene>/coord.npy      (N, 3) float   x, y, z in metres
                               segment.npy    (N,)   int     1 ground, 2 wood, 3 leaf, 0 or -1 unlabelled (optional)
                               instance.npy   (N,)   int     > 0 tree id, <= 0 no tree (optional)

`scripts/prepare_forinstance_v2.py` builds this layout from the public FOR-instanceV2 release, and
`python -m segmentanytreev2.prepare` from any LAS/LAZ/PLY files. Scenes without labels can be used for inference.

The data root is taken, in this order, from the `data_root` argument, the environment variable SATV2_DATA, or
`<repository>/data/FOR-instanceV2`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO / "data" / "FOR-instanceV2"
V2_SCENES = REPO / "configs" / "forinstance_v2_scenes.json"   # the 48 / 17 / 29 FOR-instanceV2 scenes


def resolve_data_root(path: Optional[str | Path] = None) -> Path:
    return Path(path or os.environ.get("SATV2_DATA") or DEFAULT_DATA)


@dataclass
class Scene:
    name: str
    path: Path
    split: str

    @property
    def region(self) -> str:
        return self.name.split("_")[0]

    @property
    def labelled(self) -> bool:
        return (self.path / "instance.npy").exists()

    def load(self):
        """coord (N,3) float32, segment (N,) int32, instance (N,) int32; missing labels are returned as 0."""
        coord = np.load(self.path / "coord.npy").astype(np.float32)
        n = coord.shape[0]
        seg_f, ins_f = self.path / "segment.npy", self.path / "instance.npy"
        segment = np.load(seg_f).reshape(-1).astype(np.int32) if seg_f.exists() else np.zeros(n, np.int32)
        instance = np.load(ins_f).reshape(-1).astype(np.int32) if ins_f.exists() else np.zeros(n, np.int32)
        return coord, segment, instance


def list_scenes(split: str, subset: str = "v2", data_root: Optional[str | Path] = None,
                names: Optional[List[str]] = None) -> List[Scene]:
    """List the scenes of a split.

    subset='v2' restricts the list to the FOR-instanceV2 scene names (29 test / 17 val / 48 train), the benchmark
    used in the paper; subset='all' uses every scene directory under <data root>/<split>.
    names: optional scene names or name prefixes to keep.
    """
    root = resolve_data_root(data_root)
    if subset == "v2":
        wanted = json.loads(V2_SCENES.read_text())[split]
    else:
        wanted = sorted(d for d in os.listdir(root / split) if (root / split / d).is_dir())
    if names:
        keep = set(names)
        wanted = [w for w in wanted if w in keep or any(w.startswith(k) for k in keep)]
    scenes = []
    for n in wanted:
        p = root / split / n
        if not (p / "coord.npy").exists():
            raise FileNotFoundError(f"{p / 'coord.npy'} not found (data root {root}; see README, section 'Data')")
        scenes.append(Scene(n, p, split))
    return scenes
