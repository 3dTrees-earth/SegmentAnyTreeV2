"""Tests of the 3Dtrees command line (python -m pytest 3dtrees/test_run.py).

test_point_scores needs no GPU. test_output_matches_table checks a real run: set SATV2_TEST_OUTPUT to the
--output-dir of a run (one *_segmentanytreev2.laz and its *_trees.csv); it is skipped otherwise.
"""
import csv
import glob
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("satv2_cli", Path(__file__).with_name("run.py"))
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def test_point_scores():
    inst = np.array([0, 1, 1, 2, 0, 3])
    scores = np.array([0.0, 0.91234567, 0.5, 0.123449])
    out = cli.point_scores(inst, scores)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.float32([-1, 0.9123, 0.9123, 0.5, -1, 0.1234]))


def test_rejects_equal_dimension_names(tmp_path):
    f = tmp_path / "x.laz"
    f.write_bytes(b"")
    assert cli.main(["--dataset-path", str(f), "--output-dir", str(tmp_path), "--score-dim", "PredInstance_SATv2"]) == 2


@pytest.mark.skipif(not os.environ.get("SATV2_TEST_OUTPUT"), reason="set SATV2_TEST_OUTPUT to a run's output dir")
def test_output_matches_table():
    import laspy
    d = os.environ["SATV2_TEST_OUTPUT"]
    las = laspy.read(glob.glob(f"{d}/*_segmentanytreev2.laz")[0])
    rows = list(csv.DictReader(open(glob.glob(f"{d}/*_trees.csv")[0])))
    inst = np.asarray(las.PredInstance_SATv2).astype(np.int64)
    score = np.asarray(las.PredScore_SATv2)
    assert np.all(score[inst == 0] == -1)
    assert len(rows) == len(np.unique(inst[inst > 0]))
    for r in rows:
        sel = inst == int(r["tree_id"])
        assert sel.sum() == int(r["n_points"])
        assert np.all(score[sel] == np.float32(float(r["score"]))), r["tree_id"]
