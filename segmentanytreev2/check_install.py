"""Check a SegmentAnyTreeV2 installation:  python -m segmentanytreev2.check_install

Imports every compiled dependency, builds the network from the reported configuration, and, when the weights are
present and a GPU is available, runs one random window through the model.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "segmentanytreev2_forinstance_v3.py"
WEIGHTS = REPO / "weights" / "segmentanytreev2_forinstance_v3.pth"


def status(name: str, ok: bool, detail: str = ""):
    print(f"  [{'ok' if ok else '!!'}] {name:<14} {detail}")
    return ok


def _flash() -> bool:
    from segmentanytreev2.model import flash_supported
    return flash_supported()


def main() -> int:
    print("SegmentAnyTreeV2 installation check")
    good = True
    try:
        import torch
        good &= status("torch", True, f"{torch.__version__}, CUDA {torch.version.cuda}, "
                       f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available'}")
    except ImportError as e:
        status("torch", False, str(e))
        return 1
    for mod, required in (("spconv", True), ("torch_scatter", True), ("torch_cluster", True), ("pointops", True),
                          ("flash_attn", False), ("laspy", False), ("plyfile", True)):
        try:
            m = importlib.import_module(mod)
            status(mod, True, getattr(m, "__version__", ""))
        except Exception as e:  # noqa: BLE001 - report any import failure
            ok = status(mod, False, f"{type(e).__name__}: {e}" + ("" if required else "  (optional)"))
            good &= ok or not required
    if "pointcept" not in sys.modules:
        sys.path.insert(0, str(REPO))
    try:
        from segmentanytreev2.model import build_from_config
        model, _ = build_from_config(str(CONFIG), flash=_flash())
        n = sum(p.numel() for p in model.parameters())
        good &= status("model", True, f"{n / 1e6:.1f} M parameters ({CONFIG.name})")
    except Exception as e:  # noqa: BLE001
        good &= status("model", False, f"{type(e).__name__}: {e}")
        return 1
    if not WEIGHTS.exists() or WEIGHTS.stat().st_size < 1_000_000:
        status("weights", False, f"{WEIGHTS.relative_to(REPO)} missing (run: git lfs pull)")
        good = False
    elif torch.cuda.is_available():
        try:
            import numpy as np
            from segmentanytreev2.model import load_model, predict_window
            model, _ = load_model(str(CONFIG), str(WEIGHTS), flash=_flash())
            xyz = np.random.default_rng(0).uniform([-12, -12, 0], [12, 12, 20], (20000, 3)).astype(np.float32)
            out = predict_window(model, xyz, 0.1, amp=False)
            status("forward pass", True, f"{out['mask_logits'].shape[0]} queries on a random window")
        except Exception as e:  # noqa: BLE001
            good &= status("forward pass", False, f"{type(e).__name__}: {e}")
    else:
        status("forward pass", False, "skipped: no GPU visible (inference needs a CUDA GPU)")
    print("All required components work." if good else "Some required components are missing (see above).")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
