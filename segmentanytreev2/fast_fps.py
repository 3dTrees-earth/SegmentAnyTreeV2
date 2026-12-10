"""SATv2-opt: torch_cluster.fps with the same picks, on all SMs (kernel from ForestMamba 1.0.3).

On by default; SATV2_OPT_FPS=0 uses torch_cluster. The random start is drawn exactly like torch_cluster 1.6.3 (one torch.rand on the
source device), so seeded runs pick the same points. Falls back to torch_cluster for batches, non-float32 input or
more than 2^24 points. SATV2_OPT_FPS_VERIFY=1 also runs torch_cluster and raises on any difference.
"""
import os
from pathlib import Path

import torch
from torch_cluster import fps as cluster_fps

ENABLED = os.environ.get("SATV2_OPT_FPS", "1") == "1"
VERIFY = os.environ.get("SATV2_OPT_FPS_VERIFY", "0") == "1"
_ext = None


def _load():
    """The prebuilt extension (segmentanytreev2/csrc/setup.py, built in the Docker image), else a JIT build,
    else None (torch_cluster is used and a warning is printed once)."""
    global _ext, ENABLED
    if _ext is None:
        try:
            import satv2_fps_cuda as ext
        except ImportError:
            try:
                from torch.utils.cpp_extension import load
                ext = load(name="satv2_fps_cuda", sources=[str(Path(__file__).parent / "csrc" / "fps_kernel.cu")],
                           verbose=False)
            except Exception as e:  # noqa: BLE001 - no compiler or CUDA toolkit: keep torch_cluster
                print(f"[fast_fps] kernel unavailable ({type(e).__name__}); using torch_cluster.fps", flush=True)
                ENABLED = False
                return None
        _ext = ext
    return _ext


def fps(src, batch=None, ratio=0.5):
    n = src.size(0)
    if ENABLED and _ext is None:
        _load()
    if not (ENABLED and src.is_cuda and src.dtype == torch.float32 and 0 < n <= 2 ** 24
            and (batch is None or not bool(batch.any()))):
        return cluster_fps(src, batch, ratio=ratio)
    r = torch.tensor(float(ratio), dtype=src.dtype, device=src.device)
    deg = torch.tensor([n], dtype=torch.long, device=src.device)
    k = int((deg.to(r.dtype) * r).ceil().long().item())
    if VERIFY:
        state = torch.cuda.get_rng_state(src.device)
    start = torch.rand(1, dtype=src.dtype, device=src.device)
    start = int((start * deg.to(r.dtype)).long().item())
    out = _load().fm_fps(src.reshape(n, -1).contiguous(), start, k)
    if VERIFY:
        after = torch.cuda.get_rng_state(src.device)
        torch.cuda.set_rng_state(state, src.device)
        ref = cluster_fps(src, batch, ratio=ratio)
        torch.cuda.set_rng_state(after, src.device)
        if not torch.equal(ref, out):
            raise RuntimeError(f"fast fps differs from torch_cluster on {n} points")
    return out


def fps_batched(srcs, ratios):
    """SATv2-opt: fps() for several single clouds in one kernel launch per step. srcs: list of (N_i, D) float32
    CUDA tensors, ratios: list of floats. k_i = ceil(N_i * ratio_i) as torch_cluster computes it; starts drawn
    with one torch.rand call. Returns a list of index tensors (local to each cloud). Falls back to fps() per cloud
    when the batched kernel is unavailable."""
    ext = _load() if ENABLED else None
    if ext is None or not hasattr(ext, "fm_fps_batched") or not srcs:
        return [fps(x, None, ratio=r) for x, r in zip(srcs, ratios)]
    import numpy as np
    dev = srcs[0].device
    n = np.array([x.shape[0] for x in srcs], dtype=np.int64)
    k = np.ceil(n.astype(np.float32) * np.asarray(ratios, dtype=np.float32)).astype(np.int64)
    starts = (torch.rand(len(srcs), dtype=torch.float32, device=dev) * torch.tensor(n, dtype=torch.float32, device=dev)).long()
    offsets = torch.tensor(np.concatenate([[0], np.cumsum(n)]), device=dev)
    out = ext.fm_fps_batched(torch.cat([x.reshape(x.shape[0], -1) for x in srcs]).contiguous(), offsets, starts,
                             torch.tensor(k, device=dev), int(k.max()), int(n.max()))
    return [out[i, :k[i]] for i in range(len(srcs))]
