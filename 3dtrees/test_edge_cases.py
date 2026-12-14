"""Edge cases of the 3Dtrees command line, on CPU (python -m pytest 3dtrees/test_edge_cases.py).

The network is replaced by a stand-in (no GPU): voxels more than 0.5 m above the window's lowest point are leaf,
the rest ground, and each group of leaf voxels that touch in plan view (1 m cells) is one mask with score 0.9.
Everything else is the real tool: reading, voxels, windows, candidate extraction, fusion, output dimensions and
files. Cases come from SegmentAnyTree 1.2.3 failures: no tree found (3DT-715), single-point and sparse tiles
(3DT-2046), negative or overflowing instance ids (3DT-2047), plus CRS/VLRs, extra bytes, point formats, huge
coordinates, existing output dimensions and COPC input.
"""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

laspy = pytest.importorskip("laspy")
_spec = importlib.util.spec_from_file_location("satv2_cli_edge", Path(__file__).with_name("run.py"))
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)

WKT = ('PROJCS["ETRS89 / UTM zone 32N",GEOGCS["ETRS89",DATUM["European_Terrestrial_Reference_System_1989",'
       'SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
       'PROJECTION["Transverse_Mercator"],PARAMETER["central_meridian",9],PARAMETER["scale_factor",0.9996],'
       'PARAMETER["false_easting",500000],UNIT["metre",1],AUTHORITY["EPSG","25832"]]')


def fake_predict_windows(model, coords, grid_size, **kw):
    from scipy import ndimage
    out = []
    for c in coords:
        c = np.asarray(c)
        n = c.shape[0]
        tree = c[:, 2] > 0.5
        seg = np.zeros((n, 3), np.float32)
        seg[:, 0] = np.where(tree, 0.0, 5.0)
        seg[:, 2] = np.where(tree, 5.0, 0.0)
        tidx = np.flatnonzero(tree)
        if tidx.size:
            ij = np.floor((c[tidx, :2] - c[tidx, :2].min(0)) / 1.0).astype(int)
            grid = np.zeros(ij.max(0) + 1, bool)
            grid[ij[:, 0], ij[:, 1]] = True
            lab, k = ndimage.label(grid, structure=np.ones((3, 3)))
            comp = lab[ij[:, 0], ij[:, 1]] - 1
            masks = np.full((k, tidx.size), -10.0, np.float32)
            masks[comp, np.arange(tidx.size)] = 10.0
            scores = np.full(k, 0.9, np.float32)
        else:
            masks, scores = np.zeros((0, 0), np.float32), np.zeros(0, np.float32)
        out.append({"seg_logits": torch.from_numpy(seg), "mask_logits": torch.from_numpy(masks),
                    "scores": torch.from_numpy(scores), "tree_idx": torch.from_numpy(tidx).long()})
    return out


@pytest.fixture
def fake_gpu(monkeypatch):
    import segmentanytreev2.model as M
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "CPU stand-in")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(M, "load_model", lambda *a, **k: (object(), None))
    monkeypatch.setattr(M, "flash_supported", lambda: False)
    monkeypatch.setattr(M, "predict_windows", fake_predict_windows)


def forest(n_trees=4, spacing=6.0, pts_per_tree=400, ground=3000, seed=0):
    """Columns of points (trees, 12 m high) on a grid, plus flat ground."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_trees)))
    xyz = []
    for t in range(n_trees):
        cx, cy = (t % side) * spacing, (t // side) * spacing
        z = rng.uniform(0, 12, pts_per_tree)
        r = np.where(z > 6, 1.2, 0.15) * np.sqrt(rng.uniform(0, 1, pts_per_tree))
        a = rng.uniform(0, 2 * np.pi, pts_per_tree)
        xyz.append(np.c_[cx + r * np.cos(a), cy + r * np.sin(a), z])
    ext = max(side * spacing, 5.0)
    xyz.append(np.c_[rng.uniform(-2, ext, ground), rng.uniform(-2, ext, ground), rng.uniform(0, 0.05, ground)])
    return np.vstack(xyz)


def write(path, xyz, pdrf=6, offset=(0.0, 0.0, 0.0), scale=0.001, crs=False, extras=None, copc_from=None):
    h = laspy.LasHeader(point_format=pdrf, version="1.4" if pdrf >= 6 else "1.2")
    h.offsets = np.asarray(offset, float)
    h.scales = [scale] * 3
    if crs:
        h.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(WKT))
    for name, typ in (extras or {}).items():
        h.add_extra_dim(laspy.ExtraBytesParams(name=name, type=typ))
    las = laspy.LasData(h)
    las.x, las.y, las.z = xyz[:, 0] + offset[0], xyz[:, 1] + offset[1], xyz[:, 2] + offset[2]
    if len(xyz):
        las.intensity = np.arange(len(xyz)) % 65535
    for name, typ in (extras or {}).items():
        las[name] = (np.arange(len(xyz)) % 250).astype(typ)
    las.write(path)
    return path


def run(tmp_path, src, *extra):
    out = tmp_path / "out"
    rc = cli.main(["--dataset-path", str(src), "--output-dir", str(out), *extra])
    stem = cli.output_stem(Path(src))
    laz, table = out / f"{stem}_segmentanytreev2.laz", out / f"{stem}_trees.csv"
    return rc, (laspy.read(laz) if laz.exists() else None), (list(csv.DictReader(open(table))) if table.exists() else None)


def check_contract(src_path, las, rows):
    """Same points, coordinates and attributes as the input; the three dimensions with their types and rules."""
    src = laspy.read(src_path)
    assert len(las.points) == len(src.points)
    np.testing.assert_array_equal(np.c_[las.X, las.Y, las.Z], np.c_[src.X, src.Y, src.Z])
    np.testing.assert_array_equal(las.header.offsets, src.header.offsets)
    np.testing.assert_array_equal(las.header.scales, src.header.scales)
    assert las.point_format.id == src.point_format.id
    for d in src.point_format.dimension_names:
        if d not in ("PredInstance_SATv2", "PredSemantic_SATv2", "PredScore_SATv2"):
            np.testing.assert_array_equal(np.asarray(las[d]), np.asarray(src[d]), err_msg=d)
    dims = {d.name: d.dtype for d in las.point_format.extra_dimensions}
    assert dims["PredInstance_SATv2"] == np.uint32 and dims["PredSemantic_SATv2"] == np.uint8
    assert dims["PredScore_SATv2"] == np.float32
    inst = np.asarray(las.PredInstance_SATv2).astype(np.int64)
    score = np.asarray(las.PredScore_SATv2)
    assert np.all(score[inst == 0] == -1)
    ids = np.unique(inst[inst > 0])
    np.testing.assert_array_equal(ids, np.arange(1, ids.size + 1))       # consecutive 1..K, 0 = no tree
    assert len(rows) == ids.size
    for r in rows:
        sel = inst == int(r["tree_id"])
        assert sel.sum() == int(r["n_points"]) and np.all(score[sel] == np.float32(float(r["score"])))
    assert set(np.unique(np.asarray(las.PredSemantic_SATv2))) <= {0, 1, 2}
    return ids.size


def test_forest_finds_trees(tmp_path, fake_gpu):
    src = write(tmp_path / "forest.laz", forest(n_trees=9))
    rc, las, rows = run(tmp_path, src)
    assert rc == 0
    assert check_contract(src, las, rows) == 9


@pytest.mark.parametrize("n", [1, 2, 19, 20, 49, 60])
def test_sparse_tiles_give_valid_result(tmp_path, fake_gpu, n):   # 3DT-2046
    """Below 50 voxels no window runs (no tree, nothing reaches the network); 60 points in a 3 m cube make one
    window, which the stand-in network may call one tree. Either way a valid output and exit 0."""
    xyz = np.random.default_rng(n).uniform(0, 3, (n, 3))
    src = write(tmp_path / f"p{n}.laz", xyz)
    rc, las, rows = run(tmp_path, src)
    trees = check_contract(src, las, rows)
    assert rc == 0 and (trees == 0 if n < 50 else trees <= 1)


def test_empty_file_gives_empty_output_without_gpu(tmp_path):       # 3DT-2046, no GPU needed
    src = write(tmp_path / "empty.laz", np.zeros((0, 3)), crs=True)
    rc, las, rows = run(tmp_path, src)
    assert rc == 0 and len(las.points) == 0 and rows == []
    assert "PredInstance_SATv2" in las.point_format.extra_dimension_names


def test_no_tree_found(tmp_path, fake_gpu):                         # 3DT-715
    src = write(tmp_path / "ground.laz", forest(n_trees=0, ground=5000), crs=True)
    rc, las, rows = run(tmp_path, src)
    assert rc == 0 and check_contract(src, las, rows) == 0 and rows == []
    assert np.all(np.asarray(las.PredSemantic_SATv2) == 0)


def test_tile_smaller_than_one_window(tmp_path, fake_gpu):          # 3 x 3 m, one tree
    src = write(tmp_path / "tiny.laz", forest(n_trees=1, ground=300))
    rc, las, rows = run(tmp_path, src)
    assert rc == 0 and check_contract(src, las, rows) == 1


@pytest.mark.parametrize("pdrf", [0, 1, 3, 6, 7, 8])
def test_point_formats_huge_coordinates_crs_and_extra_bytes(tmp_path, fake_gpu, pdrf):
    extras = {"Ring": np.uint16, "Range": np.float64, "PredInstance_SAT": np.uint32}
    src = write(tmp_path / f"utm{pdrf}.laz", forest(n_trees=4), pdrf=pdrf, offset=(512345.0, 5321987.0, 2450.0),
                scale=0.01, crs=True, extras=extras)
    rc, las, rows = run(tmp_path, src)
    assert rc == 0 and check_contract(src, las, rows) == 4
    wkt = [v for v in las.header.vlrs if isinstance(v, laspy.vlrs.known.WktCoordinateSystemVlr)]
    assert wkt and "25832" in wkt[0].string


def test_duplicate_points(tmp_path, fake_gpu):
    xyz = forest(n_trees=4)
    src = write(tmp_path / "dup.laz", np.vstack([xyz, xyz]))
    rc, las, rows = run(tmp_path, src)
    assert rc == 0 and check_contract(src, las, rows) == 4
    inst = np.asarray(las.PredInstance_SATv2)
    np.testing.assert_array_equal(inst[: len(xyz)], inst[len(xyz):])     # a duplicate gets its twin's label


@pytest.mark.parametrize("typ", [np.uint16, np.int32, np.uint32, np.float32])
def test_existing_output_dimension_is_replaced(tmp_path, fake_gpu, typ):     # 3DT-2047 (types)
    src = write(tmp_path / "prev.laz", forest(n_trees=4), extras={"PredInstance_SATv2": typ})
    rc, las, rows = run(tmp_path, src)
    assert rc == 0
    assert {d.name: d.dtype for d in las.point_format.extra_dimensions}["PredInstance_SATv2"] == np.uint32
    assert np.unique(np.asarray(las.PredInstance_SATv2)[np.asarray(las.PredInstance_SATv2) > 0]).size == 4


def test_standard_dimension_name_is_refused(tmp_path):
    src = write(tmp_path / "x.laz", forest(n_trees=1))
    rc, las, rows = run(tmp_path, src, "--score-dim", "intensity")
    assert rc == 2 and las is None


def test_large_ids_do_not_overflow(tmp_path):                        # 3DT-2047: ids above 65535
    xyz = np.random.default_rng(0).uniform(0, 100, (70_000, 3))
    src = write(tmp_path / "many.laz", xyz)
    header, _ = cli.read_coords(src)
    inst = np.arange(1, 70_001)
    a = cli.parse_args(["--dataset-path", str(src), "--output-dir", str(tmp_path / "out")])
    scores = np.r_[0.0, np.linspace(0.1, 1.0, 70_000)]
    cli.write_outputs(src, header, inst, np.zeros(70_000, np.uint8), scores, a)
    out = laspy.read(tmp_path / "out" / "many_segmentanytreev2.laz")
    np.testing.assert_array_equal(np.asarray(out.PredInstance_SATv2), inst)
    assert np.asarray(out.PredInstance_SATv2).min() >= 0


def test_copc_input_with_trees(tmp_path, fake_gpu):
    src = Path(__file__).with_name("testdata") / "tiny.copc.laz"
    rc, las, rows = run(tmp_path, src)
    assert rc == 0 and not any(v.user_id == "copc" for v in las.header.vlrs)
    assert len(las.points) == 3000


def test_no_gpu_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    src = write(tmp_path / "f.laz", forest(n_trees=1))
    rc, las, rows = run(tmp_path, src)
    assert rc == 3 and las is None


# --- streaming read/write (1.0.1): same values as the whole-file path of 1.0.0 -------------------------------------

def _released_write(src, inst, sem, scores, a, dst):
    """The 1.0.0 write path: whole file in memory, LasData.write."""
    las = laspy.read(src)
    for name, typ in ((a.instance_dim, np.uint32), (a.semantic_dim, np.uint8), (a.score_dim, np.float32)):
        extra = {d.name: d for d in las.point_format.extra_dimensions}
        if name in extra and extra[name].dtype != np.dtype(typ):
            las.remove_extra_dims([name]); extra.pop(name)
        if name not in extra:
            las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=typ))
    las[a.instance_dim] = inst.astype(np.uint32)
    las[a.semantic_dim] = sem.astype(np.uint8)
    las[a.score_dim] = cli.point_scores(inst, scores)
    las.header.vlrs = type(las.header.vlrs)([v for v in las.header.vlrs if v.user_id != "copc"])
    if las.evlrs:
        las.evlrs = type(las.evlrs)([v for v in las.evlrs if v.user_id != "copc"])
    las.write(dst)
    from segmentanytreev2.predict import tree_table
    return tree_table(np.c_[las.x, las.y, las.z], inst, scores)


@pytest.mark.parametrize("case", ["plain", "crs_extras_replace", "pdrf1", "copc"])
def test_streamed_output_equals_whole_file(tmp_path, monkeypatch, case):
    monkeypatch.setattr(cli, "CHUNK", 777)     # many chunks, uneven last chunk
    rng = np.random.default_rng(1)
    if case == "copc":
        src = Path(__file__).with_name("testdata") / "tiny.copc.laz"
        n = 3000
    else:
        n = 5000
        xyz = forest(n_trees=6, pts_per_tree=500, ground=2000)[:n]
        n = len(xyz)
        kw = dict(plain={}, crs_extras_replace=dict(crs=True, offset=(500000.0, 5300000.0, 300.0),
                                                     extras={"PredSemantic_SATv2": np.uint16, "keep_me": np.int16}),
                  pdrf1=dict(pdrf=1))[case]
        src = write(tmp_path / f"{case}.laz", xyz, **kw)
    inst = rng.integers(0, 9, n)
    sem = rng.integers(0, 3, n).astype(np.uint8)
    scores = np.r_[0.0, rng.uniform(0, 1, 8)]
    a = cli.parse_args(["--dataset-path", str(src), "--output-dir", str(tmp_path / "out")])
    header, coord = cli.read_coords(src)
    ref = laspy.read(src)
    xyz_ref = np.column_stack([np.asarray(ref.x), np.asarray(ref.y), np.asarray(ref.z)]).astype(np.float64)
    np.testing.assert_array_equal(coord, (xyz_ref - xyz_ref.min(0)).astype(np.float32))
    dst, rows = cli.write_outputs(src, header, inst, sem, scores, a)
    rows_ref = _released_write(src, inst, sem, scores, a, tmp_path / "ref.laz")
    assert [{k: str(v) for k, v in r.items()} for r in rows_ref] == \
        list(csv.DictReader(open(tmp_path / "out" / f"{cli.output_stem(src)}_trees.csv")))
    assert rows == rows_ref
    got, exp = laspy.read(dst), laspy.read(tmp_path / "ref.laz")
    assert list(got.point_format.dimension_names) == list(exp.point_format.dimension_names)
    for d in exp.point_format.dimension_names:
        np.testing.assert_array_equal(np.asarray(got[d]), np.asarray(exp[d]), err_msg=d)
    assert [(v.user_id, v.record_id) for v in got.header.vlrs] == [(v.user_id, v.record_id) for v in exp.header.vlrs]
    assert got.header.mins.tolist() == exp.header.mins.tolist() and got.header.maxs.tolist() == exp.header.maxs.tolist()
    assert got.header.point_count == exp.header.point_count
    # the compressed point data are byte-identical; so is the header except the Extra Bytes VLR min/max fields, which
    # laspy 2.7 fills from the first point of each write call (metadata only, also wrong in 1.0.0's whole-file write)
    A, B = (tmp_path / "ref.laz").read_bytes(), dst.read_bytes()
    off = exp.header.offset_to_point_data
    assert got.header.offset_to_point_data == off and len(A) == len(B) and A[off:] == B[off:] and A[:227] == B[:227]   # public header block (LAS 1.2 size)


def test_tree_stats_equal_tree_table():
    from segmentanytreev2.predict import TreeStats, tree_table
    rng = np.random.default_rng(3)
    n = 20000
    xyz = np.c_[rng.uniform(0, 50, n), rng.uniform(0, 50, n), np.round(rng.uniform(0, 20, n), 1)]  # many z ties
    inst = rng.integers(0, 40, n)
    scores = np.r_[0.0, rng.uniform(0, 1, 39)]
    st = TreeStats(39)
    for o in range(0, n, 1234):
        st.update(xyz[o:o + 1234], inst[o:o + 1234])
    assert st.rows(scores) == tree_table(xyz, inst, scores)


@pytest.mark.parametrize("mode", ["spill", "memory", "released_fusion", "small_cells"])
def test_lean_paths_give_the_same_output(tmp_path, fake_gpu, monkeypatch, mode):
    """Candidates on disk, in memory, or the 1.0.0 consensus (full overlap matrix): identical outputs."""
    import segmentanytreev2.candstore as CS
    import segmentanytreev2.rank as RK
    xyz = forest(n_trees=9, spacing=5.0, pts_per_tree=600, ground=4000, seed=4)
    src = write(tmp_path / "f.laz", xyz)
    rc, ref, rows_ref = run(tmp_path / "a", src)
    if mode == "memory":
        monkeypatch.setattr(CS, "SPILL", False)
    if mode == "released_fusion":
        monkeypatch.setattr(RK, "_LEAN", False)
    if mode == "small_cells":      # one window per consensus block: every partner crosses a block boundary
        monkeypatch.setattr(RK, "CELL", 3.0)
    rc2, got, rows = run(tmp_path / "b", src)
    assert rc == rc2 == 0 and rows == rows_ref and len(rows) >= 5
    for d in ("PredInstance_SATv2", "PredSemantic_SATv2", "PredScore_SATv2"):
        np.testing.assert_array_equal(np.asarray(got[d]), np.asarray(ref[d]))
