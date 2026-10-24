"""Reading and writing point clouds (LAS/LAZ, PLY, NumPy, text).

Coordinates are kept in float64 until a local offset has been subtracted, so georeferenced clouds (e.g. UTM
coordinates in the millions of metres) keep millimetre precision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

POINT_CLOUD_SUFFIXES = (".las", ".laz", ".ply", ".npy", ".npz", ".txt", ".xyz", ".csv", ".pts")
SEMANTIC_NAMES = ("ground", "wood", "leaf")   # predicted classes 0, 1, 2


@dataclass
class PointCloud:
    xyz: np.ndarray                               # (N, 3) float64
    fields: Dict[str, np.ndarray] = field(default_factory=dict)   # other per-point attributes
    las: Optional[object] = None                  # laspy.LasData when read from LAS/LAZ (kept for writing)
    path: Optional[Path] = None


def _need_laspy():
    try:
        import laspy  # noqa: F401
        return laspy
    except ImportError as e:
        raise ImportError("LAS/LAZ support needs laspy: pip install 'laspy[lazrs]'") from e


def read_point_cloud(path: str | Path) -> PointCloud:
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".las", ".laz"):
        laspy = _need_laspy()
        las = laspy.read(path)
        xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], 1).astype(np.float64)
        fields = {d: np.asarray(las[d]) for d in las.point_format.dimension_names if d not in ("X", "Y", "Z")}
        return PointCloud(xyz, fields, las, path)
    if suf == ".ply":
        from plyfile import PlyData
        v = PlyData.read(str(path))["vertex"].data
        names = v.dtype.names
        xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
        fields = {n: np.asarray(v[n]) for n in names if n not in ("x", "y", "z")}
        return PointCloud(xyz, fields, None, path)
    if suf == ".npy":
        a = np.load(path)
        return PointCloud(np.asarray(a[:, :3], np.float64), {}, None, path)
    if suf == ".npz":
        z = np.load(path)
        key = "xyz" if "xyz" in z else "coord" if "coord" in z else z.files[0]
        return PointCloud(np.asarray(z[key][:, :3], np.float64), {}, None, path)
    if suf in (".txt", ".xyz", ".csv", ".pts"):
        delim = "," if suf == ".csv" else None
        with open(path) as f:
            first = f.readline()
        skip = 0 if _is_numeric_row(first, delim) else 1
        a = np.loadtxt(path, delimiter=delim, skiprows=skip, usecols=(0, 1, 2), dtype=np.float64)
        return PointCloud(a.reshape(-1, 3), {}, None, path)
    raise ValueError(f"unsupported point cloud format: {path.name} (supported: {', '.join(POINT_CLOUD_SUFFIXES)})")


def _is_numeric_row(line: str, delim: Optional[str]) -> bool:
    try:
        [float(x) for x in (line.split(delim) if delim else line.split())[:3]]
        return True
    except ValueError:
        return False


def write_point_cloud(path: str | Path, pc: PointCloud, instance: np.ndarray, semantic: np.ndarray):
    """Write the input points with two new per-point attributes:
    PredInstance (0 = no tree, 1..K tree id) and PredSemantic (0 ground, 1 wood, 2 leaf).
    LAS/LAZ input written as LAS/LAZ keeps all original attributes and the header."""
    path = Path(path)
    suf = path.suffix.lower()
    instance = instance.astype(np.int32)
    semantic = semantic.astype(np.uint8)
    if suf in (".las", ".laz"):
        laspy = _need_laspy()
        if pc.las is not None:
            las = pc.las
        else:
            header = laspy.LasHeader(point_format=3, version="1.2")
            header.offsets = np.floor(pc.xyz.min(0))
            header.scales = np.array([0.001, 0.001, 0.001])
            las = laspy.LasData(header)
            las.x, las.y, las.z = pc.xyz[:, 0], pc.xyz[:, 1], pc.xyz[:, 2]
        for name, arr, typ in (("PredInstance", instance, np.int32), ("PredSemantic", semantic, np.uint8)):
            if name not in las.point_format.dimension_names:
                las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=typ))
            las[name] = arr
        las.write(path)
    elif suf == ".ply":
        from plyfile import PlyData, PlyElement
        dt = [("x", "f8"), ("y", "f8"), ("z", "f8"), ("pred_instance", "i4"), ("pred_semantic", "u1")]
        v = np.empty(pc.xyz.shape[0], dtype=dt)
        v["x"], v["y"], v["z"] = pc.xyz[:, 0], pc.xyz[:, 1], pc.xyz[:, 2]
        v["pred_instance"], v["pred_semantic"] = instance, semantic
        PlyData([PlyElement.describe(v, "vertex")]).write(str(path))
    elif suf == ".npz":
        np.savez_compressed(path, xyz=pc.xyz, pred_instance=instance, pred_semantic=semantic)
    elif suf in (".txt", ".csv"):
        a = np.column_stack([pc.xyz, instance, semantic])
        np.savetxt(path, a, fmt=["%.4f", "%.4f", "%.4f", "%d", "%d"], delimiter="," if suf == ".csv" else " ",
                   header="x y z pred_instance pred_semantic" if suf == ".txt" else "x,y,z,pred_instance,pred_semantic",
                   comments="")
    else:
        raise ValueError(f"unsupported output format: {path.name} (use .laz, .las, .ply, .npz, .txt or .csv)")
