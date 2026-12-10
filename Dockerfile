# 3Dtrees image of SegmentAnyTreeV2: GPU inference only, weights included.
# Build: docker build -t segmentanytreev2 .   Run: python /src/run.py --dataset-path in.laz --output-dir out
#
# Runs on every NVIDIA GPU that Galaxy EU or NEMO 2 can give a job: V100 (7.0), T4 (7.5), A100 (8.0),
# A40/A6000 (8.6), L40S (8.9), H100/H200 (9.0), B200 (10.0) and RTX PRO 6000 Blackwell (12.0).
# PyTorch 2.8 for CUDA 12.8 is the first release whose wheels hold kernels for all of them.
ARG CUDA=12.8.1
FROM nvidia/cuda:${CUDA}-devel-ubuntu22.04 AS build
# parallel nvcc jobs; 4 fits a GitHub runner (16 GB RAM), raise it on bigger hosts with --build-arg MAX_JOBS=8
ARG MAX_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MAX_JOBS=${MAX_JOBS} FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python3.10-dev python3-pip \
        python-is-python3 git build-essential ninja-build \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN python -m pip install --upgrade pip wheel setuptools \
 && python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
# scatter/cluster from source, so their kernels follow TORCH_CUDA_ARCH_LIST
RUN python -m pip install --no-build-isolation torch-scatter==2.1.2 torch-cluster==1.6.3 \
 && python -m pip install spconv-cu126==2.3.8
COPY requirements.txt ./
RUN python -m pip install -r requirements.txt
# flash-attn 2 (used on compute capability 8.0 to 9.x only; elsewhere the fp32 attention runs)
RUN abi=$(python -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") \
 && python -m pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abi${abi}-cp310-cp310-linux_x86_64.whl"
COPY libs ./libs
COPY segmentanytreev2/csrc ./fps
RUN python -m pip install --no-build-isolation ./libs/pointops ./fps
COPY 3dtrees/cuda_arch_check.py ./
RUN python cuda_arch_check.py --require 7.0,7.5,8.0,8.6,8.9,9.0,10.0,12.0 --out /build/cuda_archs.json
# the 3Dtrees kernels must load (an unresolved symbol would otherwise fall back to torch_cluster silently)
RUN python -c "import torch, satv2_fps_cuda as e; missing = [f for f in ('fm_fps', 'fm_fps_batched', 'fm_hilbert_encode') if not hasattr(e, f)]; assert not missing, missing"

FROM nvidia/cuda:${CUDA}-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 \
    SATV2_REPO=/opt/segmentanytreev2 PYTHONPATH=/opt/segmentanytreev2 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python-is-python3 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
# The host always provides libcuda and nvidia-smi (Docker --gpus, Apptainer --nv). A driver library left in the
# image is found first under Apptainer on NEMO 2 and fails with error 803, so remove the CUDA forward-
# compatibility copy and make sure no libcuda/libnvidia-ml remains outside the stubs.
RUN rm -rf /usr/local/cuda/compat /usr/local/cuda-*/compat && ldconfig \
 && ! ldconfig -p | grep -E 'lib(cuda|nvidia-ml)\.so' \
 && test -z "$(find / -xdev \( -name 'libcuda.so*' -o -name 'libnvidia-ml.so*' \) -not -path '*/stubs/*' 2>/dev/null)"
COPY --from=build /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=build /usr/local/bin /usr/local/bin
COPY --from=build /build/cuda_archs.json /opt/segmentanytreev2/cuda_archs.json
COPY LICENSE README.md /opt/segmentanytreev2/
COPY configs /opt/segmentanytreev2/configs
COPY pointcept /opt/segmentanytreev2/pointcept
COPY segmentanytreev2 /opt/segmentanytreev2/segmentanytreev2
COPY weights /opt/segmentanytreev2/weights
COPY 3dtrees/run.py /src/run.py
RUN python /src/run.py --version \
 && test "$(stat -c %s /opt/segmentanytreev2/weights/segmentanytreev2_forinstance_v3.pth)" -gt 100000000
LABEL org.opencontainers.image.source="https://github.com/3dTrees-earth/SegmentAnyTreeV2" \
      org.opencontainers.image.description="SegmentAnyTreeV2 for 3Dtrees: individual tree and semantic segmentation" \
      org.opencontainers.image.licenses="MIT"
