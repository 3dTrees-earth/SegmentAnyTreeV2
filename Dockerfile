# 3Dtrees image of SegmentAnyTreeV2: GPU inference only, weights included.
# Build: docker build -t segmentanytreev2 .   Run: python /src/run.py --dataset-path in.laz --output-dir out
ARG CUDA=12.1.1
FROM nvidia/cuda:${CUDA}-devel-ubuntu22.04 AS build
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MAX_JOBS=8 FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0"
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python3.10-dev python3-pip \
        python-is-python3 git build-essential ninja-build \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY requirements.txt ./
COPY libs ./libs
COPY scripts/install.sh ./scripts/install.sh
COPY segmentanytreev2/csrc ./fps
RUN sed -i '/check_install/d' scripts/install.sh && bash scripts/install.sh \
 && python -m pip install ./fps --no-build-isolation \
 && python -c "import flash_attn, pointops, satv2_fps_cuda, spconv, torch_cluster, torch_scatter"

FROM nvidia/cuda:${CUDA}-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 \
    SATV2_REPO=/opt/segmentanytreev2 PYTHONPATH=/opt/segmentanytreev2 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN apt-get update && apt-get install -y --no-install-recommends python3.10 python-is-python3 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=build /usr/local/bin /usr/local/bin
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
