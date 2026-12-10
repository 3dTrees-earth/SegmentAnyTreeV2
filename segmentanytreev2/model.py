"""Model construction and single-window prediction for the Pointcept-based SegmentAnyTreeV2 network."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
# use an already importable pointcept if there is one; else the repository's own copy
if importlib.util.find_spec("pointcept") is None and str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def flash_supported() -> bool:
    """flash-attn 2 is installed and has kernels for the GPU: compute capability 8.0 to 9.x (Ampere, Ada, Hopper).
    Volta (7.0), Turing (7.5, Tesla T4) and Blackwell (10.0, 12.0) run the chunked fp32 attention instead."""
    if importlib.util.find_spec("flash_attn") is None or not torch.cuda.is_available():
        return False
    return (8, 0) <= torch.cuda.get_device_capability(0) < (10, 0)


def _patch_fps_float():
    """torch_cluster.fps needs float32 input; the ISA embedding may be half precision under autocast."""
    try:
        import torch_cluster
        if not getattr(torch_cluster, "_satv2_patched", False):
            _fps = torch_cluster.fps
            torch_cluster.fps = lambda src, *a, **k: _fps(src.float(), *a, **k)
            torch_cluster._satv2_patched = True
    except ImportError:
        pass


def build_from_config(config_path: str, overrides: Dict | None = None, flash: bool = True):
    """Build the network from a training config. flash=False disables flash attention in the backbone
    (needed when flash-attn is not installed; results then differ slightly from the paper)."""
    from pointcept.models import build_model
    from pointcept.utils.config import Config
    _patch_fps_float()
    cfg = Config.fromfile(config_path)
    if overrides:
        for k, v in overrides.items():
            # dotted keys into cfg.model
            node = cfg.model
            parts = k.split(".")
            for p in parts[:-1]:
                node = node[p]
            node[parts[-1]] = v
    if not flash:
        cfg.model.backbone.enable_flash = False
    return build_model(cfg.model), cfg


def load_model(config_path: str, checkpoint: str, device: str = "cuda", overrides: Dict | None = None,
               flash: bool = True, strict: bool = True):
    """Build the network and load weights. The checkpoint may be a plain state dict (released weights) or a
    training checkpoint with a 'state_dict' entry."""
    model, cfg = build_from_config(config_path, overrides, flash=flash)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        msg = f"weights do not match the config: {len(missing)} missing, {len(unexpected)} unexpected keys " \
              f"(e.g. {(missing or unexpected)[:3]})"
        if strict:
            raise RuntimeError(msg)
        print("[load_model] " + msg)
    model = model.to(device).eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return model, cfg


@torch.no_grad()
def predict_window(model, coord: np.ndarray, grid_size: float, device="cuda", amp_dtype=torch.bfloat16,
                   amp: bool = True):
    """Run the model on one cylinder window.

    coord: (N,3) float32, already shifted (xy centred, z min 0).
    Returns dict with seg_logits (N,3) float32, mask_logits (Q,N) float32, scores (Q,) float32 (sigmoid).
    """
    c = torch.from_numpy(coord).to(device, non_blocking=True)
    g = torch.div(c - c.min(0)[0], grid_size, rounding_mode="floor").int()
    inp = {"coord": c, "grid_coord": g, "feat": c, "offset": torch.tensor([c.shape[0]], device=device)}
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
        out = model.predict(inp)
    res = {
        "seg_logits": out["seg_logits"].float(),
        "mask_logits": out["mask_logits"].float(),
        "scores": torch.sigmoid(out["score_logits"].float()),
    }
    if out.get("tree_idx") is not None:
        res["tree_idx"] = out["tree_idx"]
    return res


@torch.no_grad()
def predict_windows(model, coords, grid_size: float, device="cuda", amp_dtype=torch.bfloat16, amp: bool = True):
    """SATv2-opt: predict_window for several windows in one forward pass. coords: list of (N_i, 3) float32 arrays,
    each prepared as for predict_window. Returns one result dict per window (same keys as predict_window)."""
    sizes = [c.shape[0] for c in coords]
    c = torch.from_numpy(np.concatenate(coords, 0)).pin_memory().to(device, non_blocking=True)
    offset = torch.tensor(np.cumsum(sizes), device=device)
    import torch_scatter   # per-window minimum in one call instead of a loop over windows (same values)
    mins = torch_scatter.segment_csr(c, torch.nn.functional.pad(offset, (1, 0)), reduce="min")
    lens = torch.tensor(sizes, device=device)
    g = torch.div(c - torch.repeat_interleave(mins, lens, dim=0), grid_size, rounding_mode="floor").int()
    inp = {"coord": c, "grid_coord": g, "feat": c, "offset": offset}
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
        outs = model.predict_batch(inp)
    res = []
    for out in outs:
        r = {"seg_logits": out["seg_logits"].float(), "mask_logits": out["mask_logits"].float(),
             "scores": torch.sigmoid(out["score_logits"].float())}
        if out.get("tree_idx") is not None:
            r["tree_idx"] = out["tree_idx"]
        res.append(r)
    return res
