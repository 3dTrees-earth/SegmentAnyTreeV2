"""SATv2-lean: window candidates kept on disk instead of in memory.

Every voxel of a tile lies in ~50 windows and so in ~30 candidates; for a 60 M voxel tile the candidate voxel indices
are ~2 billion entries (8 GiB as uint32), more than everything else together. The window loop appends each window's
candidates to an unlinked temporary file as soon as they are extracted; consensus and fusion read them back one band
or one cluster at a time. The page cache keeps the file in memory when there is room, so small tiles never touch the
disk; large ones are not limited by RAM.

CandidateIdx is the list of candidates' voxel index arrays seen by rank.py and fusion.py: len(), [k] (reads one
array), slicing and integer-array indexing (no reads). Per candidate it also holds what consensus needs from every
candidate (its voxels at the consensus stride, their number, the centroid), written once when the candidate is stored.
"""
from __future__ import annotations

import os
import tempfile
import threading
from typing import List, Sequence

import numpy as np

SPILL = os.environ.get("SATV2_SPILL", "1") == "1"          # 0: keep the candidates in memory (same results)
SPILL_DIR = os.environ.get("SATV2_SPILL_DIR") or None       # default: tempfile's directory ($TMPDIR, else /tmp)
STRIDE = 2                                                  # voxel stride of the consensus overlaps (rank.consensus)


class _MemoryBackend:
    def __init__(self):
        self.arrays: List[np.ndarray] = []
        self.lock = threading.Lock()

    def put(self, a: np.ndarray) -> int:
        with self.lock:
            self.arrays.append(a)
            return len(self.arrays) - 1

    def get(self, key: int, size: int) -> np.ndarray:
        return self.arrays[key]

    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.arrays)


class _FileBackend:
    """Append-only uint32 records in an unlinked temporary file; key = element offset."""

    def __init__(self, directory=None):
        self.fh = tempfile.TemporaryFile(prefix="satv2_candidates_", dir=directory)
        self.fd = self.fh.fileno()
        self.lock = threading.Lock()
        self.end = 0

    def put(self, a: np.ndarray) -> int:
        buf = np.ascontiguousarray(a, dtype=np.uint32).tobytes()
        with self.lock:
            key = self.end
            self.end += len(buf) // 4
            off = key * 4
        view = memoryview(buf)
        while view:   # pwrite at a reserved offset: writers in several threads never overlap
            n = os.pwrite(self.fd, view, off)
            view, off = view[n:], off + n
        return key

    def get(self, key: int, size: int) -> np.ndarray:
        if size == 0:
            return np.zeros(0, np.uint32)
        out = np.empty(size, np.uint32)
        mv, off = memoryview(out).cast("B"), key * 4
        while mv:
            n = os.preadv(self.fd, [mv], off)
            if n <= 0:
                raise IOError("short read from the candidate spill file")
            mv, off = mv[n:], off + n
        return out

    def nbytes(self) -> int:
        return self.end * 4


class CandidateStore:
    """Where one plot's window candidates live. put() stores the arrays of one window and returns their CandidateIdx."""

    def __init__(self, vox_xyz: np.ndarray, spill=None, directory=None):
        self.vox_xyz = vox_xyz
        spill = SPILL if spill is None else spill
        self.backend = _FileBackend(directory or SPILL_DIR) if spill else _MemoryBackend()

    def put(self, arrays: Sequence[np.ndarray]) -> "CandidateIdx":
        n = len(arrays)
        skeys = np.empty(n, np.int64)
        keys = np.empty(n, np.int64)
        sizes = np.empty(n, np.int64)
        ssize = np.empty(n, np.float32)
        cen = np.zeros((n, 2), np.float32)
        for k, a in enumerate(arrays):
            keys[k] = self.backend.put(a)
            sizes[k] = a.size
            sa = a[(a % STRIDE) == 0]
            skeys[k] = self.backend.put(sa)      # the stride-STRIDE subset read by consensus
            ssize[k] = sa.size
            if a.size:
                cen[k] = self.vox_xyz[a, :2].mean(0)   # the expression of rank.consensus
        return CandidateIdx(self.backend, keys, sizes, ssize, cen, skeys)

    def nbytes(self) -> int:
        return self.backend.nbytes()


class CandidateIdx:
    """Sequence of candidate voxel index arrays (uint32) held by a CandidateStore backend."""

    def __init__(self, backend, keys, sizes, strided_size, centroid, strided_keys):
        self.backend, self.keys, self.sizes = backend, keys, sizes
        self.strided_size, self.centroid, self.strided_keys = strided_size, centroid, strided_keys

    def __len__(self):
        return int(self.keys.size)

    def __getitem__(self, k):
        if isinstance(k, (slice, np.ndarray, list)):
            return CandidateIdx(self.backend, self.keys[k], self.sizes[k], self.strided_size[k], self.centroid[k],
                                self.strided_keys[k])
        return self.backend.get(int(self.keys[k]), int(self.sizes[k]))

    def strided(self, k: int) -> np.ndarray:
        """Candidate k's voxels at stride STRIDE (a[a % STRIDE == 0]), stored separately."""
        return self.backend.get(int(self.strided_keys[k]), int(self.strided_size[k]))

    def __iter__(self):
        for k in range(len(self)):
            yield self[k]

    @staticmethod
    def concat(parts: Sequence["CandidateIdx"]) -> "CandidateIdx":
        backend = parts[0].backend
        if any(p.backend is not backend for p in parts):
            raise ValueError("candidates of different stores")
        return CandidateIdx(backend, np.concatenate([p.keys for p in parts]), np.concatenate([p.sizes for p in parts]),
                            np.concatenate([p.strided_size for p in parts]),
                            np.concatenate([p.centroid for p in parts]).reshape(-1, 2),
                            np.concatenate([p.strided_keys for p in parts]))


def as_candidate_idx(cands) -> "CandidateIdx | None":
    """The CandidateIdx of all candidates in window order, if they were stored by one CandidateStore, else None."""
    parts = [wc.idx for wc in cands]
    if not parts or not all(isinstance(p, CandidateIdx) for p in parts):
        return None
    return CandidateIdx.concat(parts)
