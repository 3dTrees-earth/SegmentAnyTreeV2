#!/usr/bin/env python3
"""Build gate: every compiled CUDA extension must run on the GPUs 3Dtrees jobs can get.

    python cuda_arch_check.py --require 7.0,7.5,8.0,8.6,8.9,9.0,10.0,12.0 --out cuda_archs.json

A GPU of compute capability X.Y can run SASS built for sm_X.y with y <= Y (same major) or PTX for any
compute_ab <= X.Y (JIT-compiled by the driver). Lists SASS and PTX of each extension with cuobjdump and fails
when a required capability is not covered. flash-attn is only reported: it is used on 8.0 to 9.x only.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import torch

SITE = os.path.dirname(os.path.dirname(torch.__file__))
CHECKED = {
    "pointops": "pointops/*.so",
    "satv2_fps_cuda": "satv2_fps_cuda*.so",
    "torch_scatter": "torch_scatter/_*_cuda.so",
    "torch_cluster": "torch_cluster/_*_cuda.so",
    "cumm (spconv)": "cumm/core_cc*.so",
    "spconv": "spconv/core_cc*.so",
}
REPORTED = {"flash_attn": "flash_attn_2_cuda*.so"}


def archs(path):
    out = subprocess.run(["cuobjdump", "--list-elf", "--list-ptx", path], capture_output=True, text=True).stdout
    sass = {int(m) for m in re.findall(r"\.sm_(\d+)\.cubin", out)}
    ptx = {int(m) for m in re.findall(r"\.sm_(\d+)\.ptx", out)}
    return sass, ptx


def covers(cc, sass, ptx):
    major, minor = cc // 10, cc % 10
    return any(s // 10 == major and s % 10 <= minor for s in sass) or any(p <= cc for p in ptx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    need = [int(round(float(x) * 10)) for x in a.require.split(",")]
    report, bad = {}, []
    for name, pattern in {**CHECKED, **REPORTED}.items():
        files = glob.glob(os.path.join(SITE, pattern))
        if not files:
            if name in CHECKED:
                bad.append(f"{name}: no library found ({pattern})")
            continue
        sass, ptx = set(), set()
        for f in files:
            s, p = archs(f)
            sass |= s
            ptx |= p
        if not sass and not ptx:
            report[name] = {"host_only": True}   # no GPU code in this library (e.g. cumm's core_cc)
            continue
        missing = [c for c in need if not covers(c, sass, ptx)]
        report[name] = {"sass": sorted(sass), "ptx": sorted(ptx), "missing": [c / 10 for c in missing]}
        if missing and name in CHECKED:
            bad.append(f"{name}: no kernels for compute capability {', '.join(str(c / 10) for c in missing)}")
    report["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                       "arch_flags": torch._C._cuda_getArchFlags()}
    json.dump(report, open(a.out, "w"), indent=1)
    for k, v in report.items():
        print(k, v)
    if bad:
        print("CUDA arch check FAILED:\n  " + "\n  ".join(bad), file=sys.stderr)
        sys.exit(1)
    print("CUDA arch check passed for", a.require)


if __name__ == "__main__":
    main()
