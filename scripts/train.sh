#!/usr/bin/env bash
# Train SegmentAnyTreeV2 on all GPUs of one node.
#
# Usage:  bash scripts/train.sh <run name> <config.py> [key=value config overrides ...]
#   e.g.  bash scripts/train.sh v2_run configs/segmentanytreev2_forinstance_v2.py
#         bash scripts/train.sh smoke configs/segmentanytreev2_forinstance_v2.py epoch=1 data.train.loop=1
#
# Environment variables (all optional):
#   SATV2_DATA     dataset root with train/ val/ test/ (default: the data_root of the config)
#   SATV2_RUNS     output root (default: runs); the run is written to $SATV2_RUNS/train/<run name>
#   SATV2_GPUS     number of GPUs (default: all visible GPUs)
#   SATV2_STAGE=1  copy train/ and val/ to /dev/shm before training (faster loading on network file systems)
#   SATV2_INDEX    crop index root built by `python -m segmentanytreev2.build_index` (faster crops of large scenes)
#   SATV2_RESUME   path to a model_last.pth to resume from
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -ge 2 ]] || { sed -n 2,16p "$0"; exit 1; }
run_name=$1; config=$2; shift 2
runs=${SATV2_RUNS:-runs}
run_dir="$runs/train/$run_name"
mkdir -p "$run_dir"
ngpu=${SATV2_GPUS:-$(nvidia-smi -L | wc -l)}
echo "run_dir=$run_dir gpus=$ngpu config=$config overrides=$*" | tee -a "$run_dir/launch.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$run_dir/gpu.csv"
cp "$config" "$run_dir/config_launched.py"
git rev-parse HEAD > "$run_dir/git_commit.txt" 2>/dev/null || true

data_opt=()
if [[ -n "${SATV2_DATA:-}" ]]; then
  data_root=$SATV2_DATA
  if [[ "${SATV2_STAGE:-0}" == 1 ]]; then
    stage="/dev/shm/satv2_$$"
    trap 'rm -rf "$stage"' EXIT
    for split in train val; do
      mkdir -p "$stage/$split"
      cp -rL "$data_root/$split/." "$stage/$split/"
    done
    echo "staged $data_root/{train,val} to $stage" | tee -a "$run_dir/launch.txt"
    data_opt=(data_root="$stage" data.train.data_root="$stage" data.val.data_root="$stage" data.test.data_root="$SATV2_DATA")
  else
    data_opt=(data_root="$data_root" data.train.data_root="$data_root" data.val.data_root="$data_root" data.test.data_root="$data_root")
  fi
fi
idx_opt=()
if [[ -n "${SATV2_INDEX:-}" ]]; then idx_opt=(data.train.index_root="$SATV2_INDEX"); fi
resume=(weight=None resume=False)
if [[ -n "${SATV2_RESUME:-}" ]]; then resume=(weight="$SATV2_RESUME" resume=True); fi

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python tools/train.py --config-file "$config" --num-gpus "$ngpu" --options \
  save_path="$run_dir" "${resume[@]}" "${data_opt[@]}" "${idx_opt[@]}" "$@"
